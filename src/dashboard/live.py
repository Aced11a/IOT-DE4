"""Live pipeline: once a minute, features and predictions for the session being collected,
then the play-time reminder. Runs as a thread inside the dashboard server.

It works on the live database only (the one the collector writes to while the dashboard is
in use); the collected dataset is never written. Only sessions whose row count in
features_1min differs from their number of whole minutes are recomputed, and only their
rows are replaced.
The feature and model code is reused unchanged.
"""

from datetime import datetime
import threading
import time

from src.features.build_features import session_minutes
from src.features.common import load_sessions
from src.model import dataset as ds
from src.model.evaluate import load_model
from src.model.predict import final_state, predict_session
from src.model.train import predict_proba
from . import store

RUN_AT_SECOND = 5  # seconds past each whole minute (the collector commits once per second)
STORED_OUT = ["train_label", "test_label", "test_confidence"]  # not stored, as in predict.py


def trailing_play(states):
    """Number of consecutive `play` minutes at the end of a list of states."""
    count = 0
    for state in reversed(states):
        if state != "play":
            break
        count += 1
    return count


def in_study_hours(when, start, end):
    now = when.strftime("%H:%M")
    return start <= now <= end if start <= end else (now >= start or now <= end)


class LivePipeline(threading.Thread):
    def __init__(self, db_path, model_file):
        super().__init__(name="live-pipeline", daemon=True)
        self.db_path = str(db_path)
        self.model, self.ckpt = load_model(model_file)
        self.scaler = ds.Standardizer(self.ckpt["mean"], self.ckpt["std"])
        self.features = self.ckpt["features"]
        self.window = self.ckpt["window_minutes"]
        self.model_name = f"{self.ckpt['kind']}_{self.ckpt['modality']}"
        self.windows = {}   # session id -> the newest windows and their probabilities
        self.failed = {}    # session id -> number of minutes it had when its update last failed
        self.status = {"last_run": None, "seconds": None, "updated": [], "error": None, "runs": 0}
        self._halt = threading.Event()

    # ------------------------------------------------------------------ one session
    def update_session(self, conn, session):
        """Recompute one session's minutes and replace only its rows."""
        minutes = session_minutes(conn, session)
        if minutes is None:
            return 0
        pred = predict_session(minutes, self.model, self.scaler, self.features, self.window, None)
        pred["state"] = final_state(pred, minutes).to_numpy()
        pred["model"] = self.model_name
        stored = pred.drop(columns=STORED_OUT)

        X = ds.window_matrix(minutes, self.features, self.window)
        if len(X):
            probs = predict_proba(self.model, self.scaler.transform(X))
            starts = minutes["minute_start"].tolist()
            self.windows[session.id] = [
                {"start": starts[i][11:16], "end": starts[i + self.window - 1][11:16],
                 "p_study": round(float(probs[i][0]), 4), "p_play": round(float(probs[i][1]), 4)}
                for i in range(max(0, len(X) - 3), len(X))]

        for table, frame in (("features_1min", minutes), ("predictions", stored)):
            if store.has_table(conn, table):
                conn.execute(f"DELETE FROM {table} WHERE session_id = ?", (session.id,))
            store.numeric(frame).to_sql(table, conn, if_exists="append", index=False)
        conn.commit()
        return len(minutes)

    # ------------------------------------------------------------------ reminder
    def check_reminder(self, conn, now=None):
        """Insert a reminder when the live session has been `play` for N whole minutes
        (and again every N minutes while it stays `play`). Returns the new row id or None."""
        settings = store.get_settings(conn)
        if not settings["reminder_enabled"] or not store.has_table(conn, "predictions"):
            return None
        row = conn.execute("SELECT id, ended_at FROM sessions ORDER BY id DESC LIMIT 1").fetchone()
        if row is None or row[1] is not None:
            return None
        sid, n = row[0], int(settings["reminder_minutes"])
        pred = conn.execute("SELECT minute, minute_start, state FROM predictions"
                            " WHERE session_id = ? ORDER BY minute", (sid,)).fetchall()
        run = trailing_play([p[2] for p in pred])
        if run < n:
            return None
        minute, minute_start = pred[-1][0], pred[-1][1]
        now = now or datetime.now()
        if now.timestamp() - minute > 180:  # stale session (collector not running)
            return None
        if not in_study_hours(now, settings["study_start"], settings["study_end"]):
            return None
        run_start = minute - (run - 1) * 60
        last = conn.execute("SELECT MAX(minute) FROM reminders WHERE session_id = ? AND minute >= ?",
                            (sid, run_start)).fetchone()[0]
        if last is not None and minute - last < n * 60:
            return None
        cursor = conn.execute(
            "INSERT OR IGNORE INTO reminders (session_id, minute, minute_start, play_minutes,"
            " threshold_minutes, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (sid, minute, minute_start, run, n, now.isoformat(timespec="seconds")))
        conn.commit()
        return cursor.lastrowid if cursor.rowcount else None

    # ------------------------------------------------------------------ loop
    def tick(self):
        started = time.perf_counter()
        updated, errors = [], []
        conn = None
        try:  # nothing here may end the thread: one bad minute must not stop the demo
            conn = store.connect_rw(self.db_path)
            if store.has_table(conn, "sessions"):  # else the collector has not run yet
                have = (dict(conn.execute("SELECT session_id, COUNT(*) FROM features_1min GROUP BY 1"))
                        if store.has_table(conn, "features_1min") else {})
                for session in load_sessions(conn):
                    expected = len(session.minutes)
                    if not expected or expected == have.get(session.id, 0):
                        continue
                    if session.id in self.failed and self.failed[session.id] == expected:
                        continue  # failed before and nothing new since: do not retry every minute
                    try:
                        updated.append((session.id, self.update_session(conn, session)))
                        self.failed.pop(session.id, None)
                    except Exception as error:  # noqa: BLE001 - one broken session must not block the others
                        conn.rollback()
                        self.failed[session.id] = expected
                        errors.append(f"session {session.id}: {type(error).__name__}: {error}")
                self.status.update(reminder=self.check_reminder(conn))
        except Exception as error:  # noqa: BLE001
            errors.append(f"{type(error).__name__}: {error}")
        finally:
            if conn is not None:
                conn.close()
        self.status.update(error="; ".join(errors) or None, updated=updated)
        for message in errors:
            print(f"[实时流程] 本次失败: {message}", flush=True)
        self.status.update(last_run=datetime.now().isoformat(timespec="seconds"),
                           seconds=round(time.perf_counter() - started, 3),
                           runs=self.status["runs"] + 1)
        return updated

    def seconds_to_next_run(self):
        now = time.time()
        return (60 - (now - RUN_AT_SECOND) % 60) or 60

    def run(self):
        self.tick()  # catch up with anything collected while the dashboard was not running
        while not self._halt.wait(self.seconds_to_next_run()):
            self.tick()

    def stop(self):
        self._halt.set()
