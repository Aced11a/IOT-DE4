"""Dashboard: local web page + the live pipeline. Standard library HTTP server, 127.0.0.1 only.

The collected dataset (--db) is only read. Live collection goes to a separate database
(--live-db, default data\\live\\live.sqlite3): start the collector with --db pointing at it.

Run from the project root (the collector runs in another terminal):
    .venv\\Scripts\\python.exe -m src.collect.collector --phase formal --db data\\live\\live.sqlite3
    .venv\\Scripts\\python.exe -m src.dashboard.server [--db PATH] [--live-db PATH] [--port 8000]
then open http://127.0.0.1:8000.
"""

import argparse
from contextlib import closing, contextmanager
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlparse

import pandas.errors

from src.collect import config
from src.model import dataset as ds
from src.model.predict import AWAY_MINUTES, OTHER_THRESHOLD
from src.model.train import MODEL_DIR
from . import store
from . import simulate
from .live import LivePipeline, trailing_play
from .inputs import InputPreview
from .preview import Preview

STATIC = Path(__file__).with_name("static")
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8"}


def feature_table(db_path, ckpt):
    """Every candidate 1-minute feature: modality, whether the model uses it, Cohen's d
    on the training minutes (the same computation as in training)."""
    try:
        minutes = ds.load_minutes(db_path)
        names = ds.base_features(minutes, "all")
        d = ds.effect_sizes(minutes, names).to_dict()
    except (sqlite3.Error, pandas.errors.DatabaseError) as error:  # no features yet: only the model's list
        print(f"[Dashboard] 无法计算特征的 d 值: {error}", flush=True)
        names, d = list(ckpt["features"]), dict(ckpt["result"].get("effect_sizes", {}))
    used = set(ckpt["features"])
    table = []
    for name in names:
        modality = next((m for m in ("keyboard", "mouse", "camera") if ds.MODALITIES[m](name)), "both")
        value = d.get(name)
        table.append({"name": name, "modality": modality, "used": name in used,
                      "d": None if value is None or value != value else round(float(value), 2)})
    return sorted(table, key=lambda item: (not item["used"], -abs(item["d"] or 0)))


class CollectorProcess:
    """Starts and stops the collector for the Sense page: the same command as in a terminal
    (`python -m src.collect.collector --phase formal --db <live database>`), as a child process."""

    def __init__(self, live_db):
        self.live_db = live_db
        self.log = Path(live_db).parent / "collector.log"
        self.process = None
        self.lock = threading.Lock()

    def running(self):
        return self.process is not None and self.process.poll() is None

    def start(self):
        with self.lock:
            if self.running():
                return
            with open(self.log, "ab") as log:
                self.process = subprocess.Popen(
                    [sys.executable, "-m", "src.collect.collector", "--phase", "formal",
                     "--db", self.live_db],
                    cwd=str(config.PROJECT_ROOT), stdin=subprocess.PIPE, stdout=log,
                    stderr=subprocess.STDOUT)

    def stop(self):
        """Ask the collector to finish the session (`q`), as a person would in its terminal."""
        with self.lock:
            if not self.running():
                return
            try:
                self.process.stdin.write(b"q\n")
                self.process.stdin.flush()
                self.process.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()


class Dashboard:
    """Everything the request handlers need. Two databases: `data_db` is the collected
    dataset (read-only here); `live_db` is written by the collector and the live pipeline."""

    def __init__(self, data_db, live_db, model_file, live_pipeline=False):
        self.mode = "live" if live_pipeline else "demo"   # which data the four later pages show
        self.pipeline_started = False
        self.data_db = str(Path(data_db).resolve())
        self.live_db = str(Path(live_db).resolve())
        store.ensure_tables(self.live_db)
        self.pipeline = LivePipeline(self.live_db, model_file)
        self.preview = Preview(self.live_db)
        self.inputs = InputPreview(self.live_db)
        self.collector = CollectorProcess(self.live_db)
        self.features = feature_table(self.data_db, self.pipeline.ckpt)
        self.cache = {}
        self.dataset_info = None  # the dataset is read-only here, so its counts are read once
        self.summary = None
        with self.open() as (data, live):
            self.summary = store.dataset_summary(data)
            simulated = live.execute("SELECT COUNT(*) FROM sim_predictions").fetchone()[0]
        if self.summary and not simulated:   # fill the gaps of the dataset's last week
            rows, _ = simulate.generate(self.data_db, self.live_db)
            print(f"已自动生成模拟数据 {len(rows)} 分钟（补齐数据集最后一周里没有采集的日子）。", flush=True)

    def db_bytes(self):
        return sum(os.path.getsize(self.live_db + suffix) for suffix in ("", "-wal")
                   if os.path.exists(self.live_db + suffix))

    @contextmanager
    def open(self):
        """(dataset connection or None, live connection), both read-only."""
        data = store.connect_ro(self.data_db) if os.path.exists(self.data_db) else None
        live = store.connect_ro(self.live_db)
        try:
            yield data, live
        finally:
            live.close()
            if data is not None:
                data.close()

    # ------------------------------------------------------------------ API
    def live(self, query):
        since = {name: int(query[name][0]) if name in query else None
                 for name in ("keys", "mouse", "events")}
        with self.open() as (_, conn):
            session = store.latest_session(conn)
            if session is None:
                return {"session": None}
            out = store.live_data(conn, session, since) if session["collecting"] else {"ids": {}}
            out["session"] = session
            out["camera"] = store.latest_camera(conn, session["id"])
            return out

    def status(self, _query):
        with self.open() as (_, conn):
            session = store.latest_session(conn)
            settings = store.get_settings(conn)
            out = {"session": session, "settings": settings, "pipeline": self.pipeline.status,
                   "next_update_s": round(self.pipeline.seconds_to_next_run()),
                   "window_minutes": self.pipeline.window, "other_threshold": OTHER_THRESHOLD,
                   "away_minutes": AWAY_MINUTES, "db_bytes": self.db_bytes(),
                   "features_used": len(self.pipeline.features), "features_total": len(self.features),
                   "reminders": store.recent_reminders(conn),
                   "reminders_today": conn.execute(
                       "SELECT COUNT(*) FROM reminders WHERE substr(created_at, 1, 10) = ?",
                       (date.today().isoformat(),)).fetchone()[0],
                   "today": date.today().isoformat(), "recent": [], "windows": [], "banner": None,
                   "play_run": 0, "live_pipeline": self.pipeline_started, "dataset": self.summary,
                   "mode": self.mode, "collector_managed": self.collector.running()}
            if session is None:
                return out
            out["counts"] = store.last_minute_counts(conn, session) if session["collecting"] else None
            recent = store.session_predictions(conn, session["id"], last=30) if self.pipeline_started else []
            out["recent"] = recent
            out["whole_minutes"] = max(0, int((session["wall0"] + (session["last_elapsed"] or 0)) // 60
                                              - -(-session["wall0"] // 60)))
            out["windows"] = self.pipeline.windows.get(session["id"], [])
            run = trailing_play([r["state"] for r in recent]) if session["collecting"] else 0
            if run:
                run = trailing_play([r["state"] for r in store.session_predictions(conn, session["id"])])
            out["play_run"] = run
            if settings["reminder_enabled"] and run >= settings["reminder_minutes"]:
                last = conn.execute("SELECT MAX(id) FROM reminders WHERE session_id = ?",
                                    (session["id"],)).fetchone()[0]
                if last:
                    out["banner"] = {"reminder_id": last, "play_minutes": run}
            return out

    def source(self, query):
        return query.get("source", [self.mode])[0]

    def set_mode(self, mode):
        if mode not in ("demo", "live"):
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        if mode == "live" and not self.pipeline_started:   # the live pipeline starts on first use
            self.pipeline_started = True
            self.pipeline.start()
        return {"mode": self.mode}

    def control_collector(self, action):
        if action == "start":
            with self.open() as (_, conn):
                session = store.latest_session(conn)
            if session is not None and session["collecting"] and not self.collector.running():
                raise ValueError("a collector started elsewhere is already running")
            self.collector.start()
        elif action == "stop":
            self.collector.stop()
        else:
            raise ValueError(f"unknown action: {action}")
        return {"running": self.collector.running()}

    def dates(self, query):
        with self.open() as (data, live):
            return {"dates": store.available_dates(data, live, self.source(query)),
                    "today": date.today().isoformat()}

    def day(self, query):
        day = date.fromisoformat(query.get("date", [date.today().isoformat()])[0]).isoformat()
        with self.open() as (data, live):
            return store.day_summary(data, live, day, self.source(query))

    def week(self, query):
        default = self.summary["last"] if self.summary else date.today().isoformat()
        end = date.fromisoformat(query.get("end", [default])[0]).isoformat()
        with self.open() as (data, live):
            return store.week_summary(data, live, end)

    def analysis(self, query):
        """Live scope: the live database. A date: the dataset if it has that day, else live."""
        scope = query.get("scope", ["live"])[0]
        day = date.fromisoformat(query["date"][0]).isoformat() if scope != "live" else None
        with self.open() as (data, live):
            conn, origin = live, "live"
            if day and data is not None and store.has_table(data, "features_1min") and data.execute(
                    "SELECT 1 FROM features_1min WHERE substr(minute_start, 1, 10) = ? LIMIT 1",
                    (day,)).fetchone():
                conn, origin = data, "dataset"
            session = store.latest_session(live)
            n = conn.execute("SELECT COUNT(*) FROM features_1min").fetchone()[0] \
                if store.has_table(conn, "features_1min") else 0
            key = (scope, day, origin, session["id"] if session else None, n)
            if key not in self.cache:
                self.cache = {key: store.analysis(conn, scope, day, session, self.features)}
            return dict(self.cache[key], scope=scope, date=day, origin=origin)

    def preview_state(self, _query):
        return self.preview.snapshot()

    def storage(self, query):
        with self.open() as (data, live):
            if self.source(query) == "live":
                return {"dataset": store.database_info(live, self.live_db, sessions=True),
                        "tables": store.ROW_TABLES}
            if self.dataset_info is None:
                self.dataset_info = (store.database_info(data, self.data_db, sessions=True) if data is not None
                                     else {"missing": True})
            return {"dataset": self.dataset_info, "tables": store.ROW_TABLES}

    def rows(self, query):
        with self.open() as (data, live):
            conn = live if self.source(query) == "live" else data
            if conn is None:
                return {"table": "", "columns": [], "rows": []}
            return store.latest_rows(conn, query.get("table", ["mouse_samples"])[0])

    def replay(self, query):
        with self.open() as (data, live):
            minutes = int(query.get("minutes", [store.get_settings(live)["reminder_minutes"]])[0])
            minutes = max(1, min(240, minutes))
            return {"threshold": minutes, "reminders": store.replay_reminders(data, minutes)}

    ROUTES = {"/api/replay": replay, "/api/preview": preview_state, "/api/store": storage, "/api/rows": rows, "/api/live": live, "/api/status": status, "/api/dates": dates, "/api/day": day,
              "/api/week": week, "/api/analysis": analysis}


class Handler(BaseHTTPRequestHandler):
    dashboard = None

    def log_message(self, *_args):  # keep the terminal quiet
        pass

    def send(self, status, body, mime, cache=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, status=200):
        self.send(status, json.dumps(data, default=str).encode("utf-8"), "application/json")

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path in Dashboard.ROUTES:
                return self.send_json(Dashboard.ROUTES[url.path](self.dashboard, query))
            if url.path == "/api/input":
                return self.stream_input()
            if url.path == "/preview.jpg":
                image = self.dashboard.preview.image()
                if image is None:
                    return self.send(404, b"no preview", "text/plain")
                return self.send(200, image, "image/jpeg")
            if url.path == "/frame":
                with closing(store.connect_ro(self.dashboard.live_db)) as conn:
                    path = store.frame_file(conn, self.dashboard.live_db, int(query["id"][0]))
                if path is None:
                    return self.send(404, b"no frame", "text/plain")
                return self.send(200, path.read_bytes(), "image/jpeg", cache=True)
            name = "index.html" if url.path == "/" else url.path.lstrip("/")
            path = STATIC / name
            if path.suffix in MIME and path.parent == STATIC and path.is_file():
                return self.send(200, path.read_bytes(), MIME[path.suffix])
            self.send(404, b"not found", "text/plain")
        except (ValueError, KeyError) as error:
            self.send_json({"error": f"bad request: {error}"}, 400)
        except sqlite3.Error as error:
            self.send_json({"error": f"database: {error}"}, 503)
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as error:  # noqa: BLE001 - answer instead of dropping the connection
            print(f"[Dashboard] {url.path} 出错: {type(error).__name__}: {error}", flush=True)
            try:
                self.send_json({"error": f"{type(error).__name__}: {error}"}, 500)
            except OSError:
                pass

    def stream_input(self):
        """Server-sent events: keyboard and mouse as the dashboard sees them (display only)."""
        inputs = self.dashboard.inputs
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = inputs.seq   # only what happens from now on
        while not inputs.halted.is_set():
            message = inputs.wait(seq)
            seq = message.pop("seq")
            self.wfile.write(b"data: " + json.dumps(message).encode("utf-8") + b"\n\n")
            self.wfile.flush()

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/settings", "/api/mode", "/api/collector"):
            return self.send(404, b"not found", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if path == "/api/mode":
                return self.send_json(self.dashboard.set_mode(body.get("mode")))
            if path == "/api/collector":
                return self.send_json(self.dashboard.control_collector(body.get("action")))
            self.send_json(store.save_settings(self.dashboard.live_db, body))
        except (ValueError, TypeError) as error:
            self.send_json({"error": f"bad settings: {error}"}, 400)
        except sqlite3.Error as error:
            self.send_json({"error": f"database: {error}"}, 503)


class Server(ThreadingHTTPServer):
    # Windows lets a second process bind a port that is in use when address reuse is on;
    # two dashboards would then both answer and both run the live pipeline.
    allow_reuse_address = False


def main():
    parser = argparse.ArgumentParser(description="Dashboard：本机网页 + 每分钟的实时流程")
    parser.add_argument("--db", default=str(config.DEFAULT_DB), help="已采集的数据集（只读，不写入）")
    parser.add_argument("--live-db", default=str(store.DEFAULT_LIVE_DB),
                        help="实时库：采集器用 --db 指向它；Dashboard 的实时流程和自己的表也写在这里")
    parser.add_argument("--model-file", default=str(MODEL_DIR / "mlp_all.pt"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--live-pipeline", action="store_true",
                        help="启动时就处于 Live 模式（实时流程运行）；默认是 Demo 模式，可在页面右上角切换")
    args = parser.parse_args()
    if not Path(args.db).exists():
        print(f"注意：找不到数据集 {args.db}，历史日期将没有内容。", flush=True)
    dashboard = Dashboard(args.db, args.live_db, args.model_file, args.live_pipeline)
    if args.live_pipeline:
        dashboard.set_mode("live")
    dashboard.preview.start()
    dashboard.inputs.start()
    Handler.dashboard = dashboard
    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except OSError as error:
        raise SystemExit(f"端口 {args.port} 无法使用（{error}）。可能已有一个 Dashboard 在运行；"
                         f"先关掉它，或用 --port 换一个端口。") from None
    print(f"Dashboard: http://127.0.0.1:{args.port}  （模型 {dashboard.pipeline.model_name}，"
          f"窗口 {dashboard.pipeline.window} 分钟）", flush=True)
    print(f"数据集（只读）: {dashboard.data_db}", flush=True)
    print(f"实时库: {dashboard.live_db}", flush=True)
    print(f"采集器请这样启动: python -m src.collect.collector --phase formal --db \"{dashboard.live_db}\"",
          flush=True)
    print("页面右上角切换 Demo（四页展示数据集）和 Live（四页展示正在采集的会话）；"
          "Sense 页的 Start collecting 按钮启动采集器。", flush=True)
    print("当前模式：" + ("Live，实时流程每分钟第 5 秒运行一次。" if args.live_pipeline else "Demo。")
          + f" 启动时间 {datetime.now():%H:%M:%S}。按 Ctrl+C 结束。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        dashboard.collector.stop()
        dashboard.pipeline.stop()
        dashboard.preview.stop()
        dashboard.inputs.stop()
        server.server_close()


if __name__ == "__main__":
    main()
