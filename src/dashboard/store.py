"""Dashboard storage: its own three tables, connections, and the queries behind the page.

Two databases: the collected dataset, opened read-only and never
written by the dashboard, and the live database, which the collector writes to while the
dashboard is in use and which also holds the dashboard's own tables.
"""

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from src.collect import config

STATES = ("study", "play", "other", "away")
# The collector writes here while the dashboard is in use; delete the folder to start afresh.
DEFAULT_LIVE_DB = config.PROJECT_ROOT / "data" / "live" / "live.sqlite3"

DASH_SCHEMA = """
CREATE TABLE IF NOT EXISTS sim_predictions (
    day TEXT NOT NULL,
    minute INTEGER NOT NULL,
    minute_start TEXT NOT NULL,
    sim_session INTEGER NOT NULL,
    state TEXT NOT NULL,
    confidence REAL,
    seed INTEGER,
    generated_at TEXT
);
CREATE INDEX IF NOT EXISTS sim_predictions_day ON sim_predictions(day, minute);
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL,
    minute INTEGER NOT NULL,
    minute_start TEXT NOT NULL,
    play_minutes INTEGER NOT NULL,
    threshold_minutes INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (session_id, minute)
);
CREATE TABLE IF NOT EXISTS dashboard_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

DEFAULT_SETTINGS = {"reminder_enabled": True, "reminder_minutes": 15,
                    "study_start": "00:00", "study_end": "23:59"}


def connect_rw(db_path):
    conn = sqlite3.connect(db_path, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def connect_ro(db_path):
    conn = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_tables(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = connect_rw(db_path)
    try:
        conn.executescript(DASH_SCHEMA)
        conn.commit()
    finally:
        conn.close()


def has_table(conn, name):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                        (name,)).fetchone() is not None


def rows(conn, sql, params=()):
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


# Columns of features_1min / predictions that hold text; every other column is a number.
TEXT_COLUMNS = {"minute_start", "manual_label", "process_label", "final_label", "train_label",
                "model_label", "vote_label", "state", "model"}


def numeric(frame):
    """Make every non-text column numeric. A column with no value yet (for example the face
    area before the first face) has no type in pandas; SQLite would then declare it TEXT and
    hand later numbers back as strings."""
    frame = frame.copy()
    for column in frame.columns:
        if column not in TEXT_COLUMNS and not pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def clean(frame):
    """DataFrame -> list of dicts with NaN as None and numpy scalars as Python numbers."""
    return json.loads(frame.to_json(orient="records", double_precision=5))


# ---------------------------------------------------------------- settings and reminders

def get_settings(conn):
    settings = dict(DEFAULT_SETTINGS)
    for key, value in conn.execute("SELECT key, value FROM dashboard_settings"):
        if key in settings:
            settings[key] = json.loads(value)
    return settings


def save_settings(db_path, changes):
    """Validate and store the settings sent by the page; returns the stored settings."""
    valid = {}
    if "reminder_enabled" in changes:
        valid["reminder_enabled"] = bool(changes["reminder_enabled"])
    if "reminder_minutes" in changes:
        valid["reminder_minutes"] = max(1, min(240, int(changes["reminder_minutes"])))
    for key in ("study_start", "study_end"):
        if key in changes:
            datetime.strptime(changes[key], "%H:%M")
            valid[key] = changes[key]
    conn = connect_rw(db_path)
    try:
        with conn:
            for key, value in valid.items():
                conn.execute("INSERT INTO dashboard_settings (key, value) VALUES (?, ?)"
                             " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                             (key, json.dumps(value)))
        return get_settings(conn)
    finally:
        conn.close()


def recent_reminders(conn, limit=10):
    return rows(conn, "SELECT id, session_id, minute, minute_start, play_minutes, threshold_minutes,"
                      " created_at FROM reminders ORDER BY id DESC LIMIT ?", (limit,))


# ---------------------------------------------------------------- sessions and live data

def session_wall0(started_at):
    return datetime.fromisoformat(started_at).timestamp()


def latest_session(conn):
    """The newest session and whether the collector is writing to it right now."""
    if not has_table(conn, "sessions"):
        return None
    row = conn.execute("SELECT id, phase, started_at, ended_at, screen_left, screen_top, screen_w,"
                       " screen_h, camera_period_s, mouse_period_s FROM sessions"
                       " ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    session = dict(row)
    session["wall0"] = session_wall0(session["started_at"])
    last = conn.execute("SELECT elapsed_s FROM mouse_samples WHERE session_id = ?"
                        " ORDER BY elapsed_s DESC LIMIT 1", (session["id"],)).fetchone()
    session["last_elapsed"] = last[0] if last else None
    now_elapsed = datetime.now().timestamp() - session["wall0"]
    session["now_elapsed"] = now_elapsed
    session["collecting"] = (session["ended_at"] is None and last is not None
                             and now_elapsed - last[0] < 10)
    return session


def live_data(conn, session, since):
    """New raw rows since the ids the page already has (None = first call: ids only)."""
    sid = session["id"]
    out = {"keys": [], "mouse": [], "events": []}
    tables = {"keys": ("key_events", "id, key_id, pressed_elapsed_s AS t, duration_s AS d", 400),
              "mouse": ("mouse_samples", "id, elapsed_s AS t, x, y, speed_px_s AS v", 400),
              "events": ("mouse_events", "id, kind, elapsed_s AS t, button", 200)}
    ids = {}
    for name, (table, columns, limit) in tables.items():
        top = conn.execute(f"SELECT MAX(id) FROM {table}").fetchone()[0] or 0
        if since.get(name) is not None and since[name] <= top:
            # the newest rows, so a page that fell behind skips ahead instead of lagging
            newest = rows(conn, f"SELECT {columns} FROM {table} WHERE session_id = ? AND id > ?"
                                f" ORDER BY id DESC LIMIT ?", (sid, since[name], limit))
            out[name] = newest[::-1]
        ids[name] = top
    out["ids"] = ids
    return out


def latest_camera(conn, session_id):
    row = conn.execute("SELECT id, observed_at, elapsed_s, face_present, dominant_emotion, angry,"
                       " disgust, fear, happy, sad, surprise, neutral, contempt, face_x, face_y,"
                       " face_w, face_h, frame_w, frame_h, brightness, process_ms, error,"
                       " frame_path IS NOT NULL AS has_frame"
                       " FROM camera_obs WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                       (session_id,)).fetchone()
    return dict(row) if row else None


def last_minute_counts(conn, session):
    """Rows written to each raw table in the last 60 s of the session."""
    end = session["last_elapsed"] or 0
    start = end - 60
    sid = session["id"]
    counts = {}
    for name, table, column in (("keys", "key_events", "pressed_elapsed_s"),
                                ("mouse", "mouse_samples", "elapsed_s"),
                                ("events", "mouse_events", "elapsed_s"),
                                ("camera", "camera_obs", "elapsed_s"),
                                ("process", "process_obs", "elapsed_s")):
        counts[name] = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE session_id = ?"
                                    f" AND {column} > ?", (sid, start)).fetchone()[0]
    return counts


def frame_file(conn, db_path, obs_id):
    """Path of a saved camera frame, only if it lies inside the data folder's faces/."""
    row = conn.execute("SELECT frame_path FROM camera_obs WHERE id = ?", (obs_id,)).fetchone()
    if not row or not row[0]:
        return None
    root = (Path(db_path).resolve().parent / "faces").resolve()
    path = (Path(db_path).resolve().parent / row[0]).resolve()
    return path if root in path.parents and path.is_file() else None


# ---------------------------------------------------------------- storage page

ROW_TABLES = ["mouse_samples", "key_events", "mouse_events", "camera_obs", "process_obs",
              "features_1min", "predictions"]
INFO_TABLES = ["sessions"] + ROW_TABLES + ["labels", "sim_predictions"]


def database_info(conn, db_path, sessions=False):
    """Row counts per table, file size and (for the live database) the sessions."""
    path = Path(db_path)
    info = {"path": str(path), "tables": [],
            "bytes": sum(f.stat().st_size for f in (path, Path(str(path) + "-wal")) if f.exists())}
    for table in INFO_TABLES:
        if has_table(conn, table):
            info["tables"].append({"name": table,
                                   "rows": conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]})
    if not has_table(conn, "sessions"):
        info["sessions"] = []
        return info
    info["n_sessions"] = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    info["range"] = list(conn.execute("SELECT MIN(started_at), MAX(started_at) FROM sessions").fetchone())
    if sessions:
        latest = latest_session(conn)
        info["sessions"] = rows(conn, "SELECT id, phase, started_at, ended_at, ended_elapsed_s"
                                      " FROM sessions ORDER BY id LIMIT 50")
        counts = {t: dict(conn.execute(f"SELECT session_id, COUNT(*) FROM {t} GROUP BY 1"))
                  for t in ("key_events", "mouse_samples", "camera_obs") if has_table(conn, t)}
        for row in info["sessions"]:
            row.update({t: c.get(row["id"], 0) for t, c in counts.items()})
        for row in info["sessions"]:
            current = latest is not None and latest["id"] == row["id"]
            row["collecting"] = bool(current and latest["collecting"])
            if row["ended_elapsed_s"] is None and current:
                row["ended_elapsed_s"] = latest["last_elapsed"]
        if latest is not None and latest["collecting"]:
            minute = last_minute_counts(conn, latest)
            names = {"key_events": "keys", "mouse_samples": "mouse", "mouse_events": "events",
                     "camera_obs": "camera", "process_obs": "process"}
            for table in info["tables"]:
                table["last_minute"] = minute.get(names.get(table["name"]))
    return info


def latest_rows(conn, table, limit=12):
    """The newest rows of one table of the live database, newest first."""
    if table not in ROW_TABLES:
        raise ValueError(f"unknown table: {table}")
    if not has_table(conn, table):
        return {"table": table, "columns": [], "rows": []}
    cursor = conn.execute(f"SELECT * FROM {table} ORDER BY rowid DESC LIMIT ?", (limit,))
    columns = [c[0] for c in cursor.description]
    return {"table": table, "columns": columns, "rows": [list(r) for r in cursor.fetchall()]}


def replay_reminders(data, threshold):
    """The reminder rule applied to the dataset's per-minute states: the moments at which a
    reminder would have fired (after N minutes of play in a row, then every N minutes)."""
    out, run, previous = [], 0, None
    if data is None or not has_table(data, "predictions"):
        return out
    for sid, minute, minute_start, state in data.execute(
            "SELECT session_id, minute, minute_start, state FROM predictions ORDER BY session_id, minute"):
        if previous is None or previous[0] != sid or minute - previous[1] != 60:
            run = 0
        run = run + 1 if state == "play" else 0
        previous = (sid, minute)
        if run and run % threshold == 0:
            out.append({"session_id": sid, "date": minute_start[:10], "minute": minute,
                        "time": datetime.fromtimestamp(minute + 60).strftime("%H:%M"),
                        "play_minutes": run})
    return out


def dataset_summary(data):
    """Numbers for the flow bar: what the recorded dataset holds."""
    if data is None or not has_table(data, "predictions"):
        return None
    minutes, first, last = data.execute(
        "SELECT COUNT(*), MIN(substr(minute_start, 1, 10)), MAX(substr(minute_start, 1, 10))"
        " FROM predictions WHERE state IS NOT NULL").fetchone()
    raw = sum(data.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("key_events", "mouse_samples", "mouse_events", "camera_obs", "process_obs"))
    return {"minutes": minutes, "first": first, "last": last, "raw_rows": raw,
            "sessions": data.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
            "days": data.execute("SELECT COUNT(DISTINCT substr(minute_start, 1, 10)) FROM predictions"
                                 " WHERE state IS NOT NULL").fetchone()[0]}


# ---------------------------------------------------------------- predictions: days and weeks

def session_predictions(conn, session_id, last=None):
    if not has_table(conn, "predictions"):
        return []
    sql = ("SELECT minute, minute_start, p_study, p_play, n_windows, confidence, state"
           " FROM predictions WHERE session_id = ? ORDER BY minute")
    out = rows(conn, sql, (session_id,))
    return out[-last:] if last else out


def available_dates(data, live, source="dataset"):
    """Every date with per-minute states: real ones (dataset or live database) first;
    simulated only where there is no real data. `data` may be None."""
    dates = {}
    # demo: the dataset plus the simulated days; live: only what the live pipeline has written
    for conn, origin in (((live, "live"),) if source == "live" else ((data, "dataset"),)):
        if conn is None or not has_table(conn, "predictions"):
            continue
        for day, n in conn.execute("SELECT substr(minute_start, 1, 10), COUNT(*) FROM predictions"
                                   " WHERE state IS NOT NULL GROUP BY 1"):
            entry = dates.setdefault(day, {"date": day, "source": "real", "minutes": 0, "origin": origin})
            entry["minutes"] += n
    for day, n in (live.execute("SELECT day, COUNT(*) FROM sim_predictions GROUP BY 1")
                   if source != "live" else ()):
        dates.setdefault(day, {"date": day, "source": "simulated", "minutes": n, "origin": "live"})
    return [dates[day] for day in sorted(dates)]


def day_minutes(data, live, day, source="dataset"):
    """(source, rows) for one date; rows have minute, minute_start, state, confidence, ..."""
    real = []
    for conn, prefix in (((live, "live-"),) if source == "live" else ((data, "dataset-"),)):
        if conn is None or not has_table(conn, "predictions"):
            continue
        real += rows(conn, "SELECT ? || session_id AS session_id, minute, minute_start, p_study,"
                           " p_play, confidence, state FROM predictions"
                           " WHERE substr(minute_start, 1, 10) = ? AND state IS NOT NULL", (prefix, day))
    if real or source == "live":
        return ("real" if real else None), sorted(real, key=lambda r: r["minute"])
    sim = rows(live, "SELECT 'sim-' || sim_session AS session_id, minute, minute_start, confidence, state"
                     " FROM sim_predictions WHERE day = ? ORDER BY minute", (day,))
    return ("simulated", sim) if sim else (None, [])


def blocks_of(minutes):
    """Merge consecutive minutes with the same state (same session, no gap) into blocks."""
    blocks = []
    for row in minutes:
        last = blocks[-1] if blocks else None
        if (last and last["state"] == row["state"] and last["session_id"] == row["session_id"]
                and row["minute"] - last["_end"] == 60):
            last["_end"] = row["minute"]
            last["minutes"] += 1
            last["_conf"].append(row["confidence"])
        else:
            blocks.append({"state": row["state"], "session_id": row["session_id"],
                           "start": row["minute_start"][11:16], "_end": row["minute"],
                           "minutes": 1, "_conf": [row["confidence"]]})
    for block in blocks:
        end = datetime.fromtimestamp(block.pop("_end") + 60)
        block["end"] = end.strftime("%H:%M")
        conf = [c for c in block.pop("_conf") if c is not None]
        block["confidence"] = round(sum(conf) / len(conf), 3) if conf else None
    return blocks


def day_summary(data, live, day, origin="dataset"):
    source, minutes = day_minutes(data, live, day, origin)
    blocks = blocks_of(minutes)
    totals = {state: sum(1 for m in minutes if m["state"] == state) for state in STATES}
    main = [b["state"] for b in blocks if b["state"] in ("study", "play")]
    return {"date": day, "source": source, "minutes": minutes, "blocks": blocks, "totals": totals,
            "longest_study": max((b["minutes"] for b in blocks if b["state"] == "study"), default=0),
            "switches": sum(1 for a, b in zip(main, main[1:]) if a != b)}


def week_summary(data, live, end_day):
    end = date.fromisoformat(end_day)
    days = []
    for offset in range(6, -1, -1):
        day = (end - timedelta(days=offset)).isoformat()
        source, minutes = day_minutes(data, live, day)
        days.append({"date": day, "source": source,
                     "totals": {s: sum(1 for m in minutes if m["state"] == s) for s in STATES}})
    return {"end": end_day, "days": days}


# ---------------------------------------------------------------- signal analysis

SPEED_EDGES = np.logspace(0, 4.5, 28)  # px/s, log-spaced bins for the speed distribution


def analysis(conn, scope, day, session, feature_table):
    """Per-minute features with the model's state, key shares, mouse speed distribution and
    camera observations for the live session (last 60 minutes) or one date."""
    if not has_table(conn, "features_1min"):
        return {"minutes": [], "empty": "No features yet."}
    if scope == "live":
        if session is None:
            return {"minutes": [], "empty": "No session yet."}
        feats = pd.read_sql("SELECT * FROM features_1min WHERE session_id = ? ORDER BY minute",
                            conn, params=(session["id"],)).tail(60)
    else:
        feats = pd.read_sql("SELECT * FROM features_1min WHERE substr(minute_start, 1, 10) = ?"
                            " ORDER BY minute", conn, params=(day,))
    feats = numeric(feats)
    if feats.empty:
        return {"minutes": [], "empty": "Simulated day: no sensor data." if scope != "live"
                else "Waiting for the first full minute."}
    sids = [int(s) for s in feats["session_id"].unique()]
    marks = ",".join("?" * len(sids))
    pred = (pd.read_sql(f"SELECT session_id, minute, state, p_play FROM predictions"
                        f" WHERE session_id IN ({marks})", conn, params=sids)
            if has_table(conn, "predictions") else
            pd.DataFrame(columns=["session_id", "minute", "state", "p_play"]))
    feats = feats.merge(pred, on=["session_id", "minute"], how="left")
    feats["t"] = feats["minute_start"].str[11:16]
    lo, hi = int(feats["minute"].min()), int(feats["minute"].max()) + 60
    wall0 = {sid: session_wall0(conn.execute("SELECT started_at FROM sessions WHERE id = ?",
                                             (sid,)).fetchone()[0]) for sid in sids}
    state_of = feats.set_index(["session_id", "minute"])["state"]

    def with_state(frame):
        """Add the epoch minute and the model's state to raw rows (columns: session_id, e)."""
        frame["minute"] = ((frame["session_id"].map(wall0) + frame["e"]) // 60 * 60).astype("int64")
        frame = frame[(frame["minute"] >= lo) & (frame["minute"] < hi)]
        keys = pd.MultiIndex.from_frame(frame[["session_id", "minute"]])
        return frame.assign(state=state_of.reindex(keys).to_numpy())

    keys = with_state(pd.read_sql(
        f"SELECT session_id, key_id, pressed_elapsed_s AS e FROM key_events"
        f" WHERE session_id IN ({marks})", conn, params=sids))
    key_counts = {"all": keys["key_id"].value_counts().to_dict()}
    for state in ("study", "play"):
        key_counts[state] = keys.loc[keys["state"] == state, "key_id"].value_counts().to_dict()

    speed = with_state(pd.read_sql(
        f"SELECT session_id, elapsed_s AS e, speed_px_s AS v FROM mouse_samples"
        f" WHERE session_id IN ({marks}) AND speed_px_s > 0", conn, params=sids))
    hist = {"edges": [round(float(e), 1) for e in SPEED_EDGES]}
    for name, part in (("all", speed), ("study", speed[speed["state"] == "study"]),
                       ("play", speed[speed["state"] == "play"])):
        counts = np.histogram(part["v"].clip(1, SPEED_EDGES[-1]), SPEED_EDGES)[0]
        hist[name] = (counts / counts.sum()).round(4).tolist() if counts.sum() else None
        hist[f"{name}_n"] = int(counts.sum())

    cam = with_state(pd.read_sql(
        f"SELECT session_id, id, elapsed_s AS e, observed_at, face_present, dominant_emotion,"
        f" angry, contempt, disgust, fear, happy, neutral, sad, surprise,"
        f" face_w * face_h AS face_px, process_ms FROM camera_obs"
        f" WHERE session_id IN ({marks})", conn, params=sids))
    cam["t"] = cam["observed_at"].str[11:19]
    emotions = ["angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
    cam_stats = []
    for state in ("study", "play"):
        part = feats[feats["state"] == state]
        if len(part):
            row = {"state": state, "minutes": int(len(part)),
                   "face_present": part["cam_face_present"].mean(),
                   "face_area": part["cam_face_area"].mean()}
            row.update({e: part[f"emo_{e}"].mean() for e in emotions})
            cam_stats.append(row)

    latest = feats.iloc[-1]
    table = [dict(item, now=None if pd.isna(latest.get(item["name"])) else
                  round(float(latest[item["name"]]), 4)) for item in feature_table]
    columns = ["t", "minute", "state", "p_play"] + [item["name"] for item in feature_table]
    return {"minutes": clean(feats[columns]), "keys": key_counts, "speed": hist,
            "camera": {"obs": clean(cam.drop(columns=["e", "minute", "session_id"]).tail(120)),
                       "stats": clean(pd.DataFrame(cam_stats)), "emotions": emotions},
            "features": table, "sessions": sids,
            "range": [feats["minute_start"].iloc[0], feats["minute_start"].iloc[-1]]}
