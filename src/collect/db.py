"""Single SQLite database: schema, session clock and the single writer thread."""

from collections import Counter
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    phase TEXT NOT NULL CHECK (phase IN ('train', 'formal')),
    started_at TEXT NOT NULL,
    ended_at TEXT,
    ended_elapsed_s REAL,
    mouse_period_s REAL NOT NULL,
    camera_period_s REAL,
    process_period_s REAL NOT NULL,
    screen_left INTEGER, screen_top INTEGER, screen_w INTEGER, screen_h INTEGER
);
CREATE TABLE IF NOT EXISTS key_events (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    key_id TEXT NOT NULL,
    pressed_at TEXT NOT NULL,
    pressed_elapsed_s REAL NOT NULL,
    released_at TEXT,
    duration_s REAL,
    interval_s REAL
);
CREATE TABLE IF NOT EXISTS mouse_samples (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    sampled_at TEXT NOT NULL,
    elapsed_s REAL NOT NULL,
    x INTEGER NOT NULL,
    y INTEGER NOT NULL,
    distance_px REAL,
    speed_px_s REAL,
    accel_x_px_s2 REAL,
    accel_y_px_s2 REAL
);
CREATE TABLE IF NOT EXISTS mouse_events (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    kind TEXT NOT NULL CHECK (kind IN ('press', 'release', 'scroll')),
    occurred_at TEXT NOT NULL,
    elapsed_s REAL NOT NULL,
    x INTEGER NOT NULL,
    y INTEGER NOT NULL,
    button TEXT,
    scroll_dx INTEGER,
    scroll_dy INTEGER,
    duration_s REAL
);
CREATE TABLE IF NOT EXISTS camera_obs (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    observed_at TEXT NOT NULL,
    elapsed_s REAL NOT NULL,
    face_present INTEGER,
    dominant_emotion TEXT,
    angry REAL, disgust REAL, fear REAL, happy REAL,
    sad REAL, surprise REAL, neutral REAL, contempt REAL,
    emotion_model TEXT,
    face_x INTEGER, face_y INTEGER, face_w INTEGER, face_h INTEGER,
    face_confidence REAL,
    frame_w INTEGER, frame_h INTEGER,
    brightness REAL,
    frame_path TEXT,
    process_ms REAL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS labels (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    source TEXT NOT NULL CHECK (source = 'manual'),
    label TEXT NOT NULL,
    started_at TEXT NOT NULL,
    start_elapsed_s REAL NOT NULL,
    ended_at TEXT NOT NULL,
    end_elapsed_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS process_obs (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    observed_at TEXT NOT NULL,
    elapsed_s REAL NOT NULL,
    process_name TEXT,
    process_label TEXT
);
CREATE INDEX IF NOT EXISTS key_events_time ON key_events(session_id, pressed_elapsed_s);
CREATE INDEX IF NOT EXISTS mouse_samples_time ON mouse_samples(session_id, elapsed_s);
CREATE INDEX IF NOT EXISTS mouse_events_time ON mouse_events(session_id, elapsed_s);
CREATE INDEX IF NOT EXISTS camera_obs_time ON camera_obs(session_id, elapsed_s);
CREATE INDEX IF NOT EXISTS process_obs_time ON process_obs(session_id, elapsed_s);
"""


def iso_time(wall):
    return datetime.fromtimestamp(wall).astimezone().isoformat(timespec="milliseconds")


class SessionClock:
    """One time base for every source: wall time derived from a high-resolution counter."""

    def __init__(self):
        self.wall0 = time.time()
        self.tick0 = time.perf_counter_ns()

    def now(self):
        elapsed = (time.perf_counter_ns() - self.tick0) / 1e9
        return iso_time(self.wall0 + elapsed), elapsed

    def wall(self, elapsed):
        return self.wall0 + elapsed


def connect(path):
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    return connection


def add_missing_columns(connection):
    """Bring an older database up to SCHEMA by adding columns that were introduced later.
    Only nullable columns are added; existing rows and columns are left untouched."""
    reference = sqlite3.connect(":memory:")
    try:
        reference.executescript(SCHEMA)
        tables = [row[0] for row in reference.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")]
        added = []
        for table in tables:
            existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
            for _, name, kind, notnull, _, _ in reference.execute(f"PRAGMA table_info({table})"):
                if name not in existing and not notnull:
                    connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
                    added.append(f"{table}.{name}")
        return added
    finally:
        reference.close()


def create_session(path, clock, phase, mouse_period_s, camera_period_s, process_period_s,
                   screen=(None, None, None, None)):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = connect(path)
    try:
        connection.executescript(SCHEMA)
        added = add_missing_columns(connection)
        if added:
            print(f"[数据库] 已为旧数据库补充列: {', '.join(added)}", flush=True)
        cursor = connection.execute(
            "INSERT INTO sessions (phase, started_at, mouse_period_s, camera_period_s, process_period_s,"
            " screen_left, screen_top, screen_w, screen_h) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (phase, iso_time(clock.wall0), mouse_period_s, camera_period_s, process_period_s,
             *screen),
        )
        connection.commit()
        return cursor.lastrowid
    finally:
        connection.close()


_STOP = object()


class Writer(threading.Thread):
    """The only thread that writes to SQLite; sources hand it rows through a queue."""

    def __init__(self, path, commit_interval_s=1.0):
        super().__init__(name="db-writer", daemon=True)
        self.path = path
        self.commit_interval_s = commit_interval_s
        self.queue = Queue()
        self.counts = Counter()
        self.error = None
        self._sql = {}

    def insert(self, table, **row):
        self.queue.put(("insert", table, row))

    def execute(self, sql, params=()):
        self.queue.put(("sql", sql, params))

    def close(self):
        self.queue.put(_STOP)
        self.join()

    def _apply(self, connection, item):
        kind, target, payload = item
        if kind == "insert":
            columns = tuple(payload)
            key = (target, columns)
            if key not in self._sql:
                self._sql[key] = (f"INSERT INTO {target} ({', '.join(columns)}) "
                                  f"VALUES ({', '.join('?' for _ in columns)})")
            connection.execute(self._sql[key], tuple(payload.values()))
            self.counts[target] += 1
        else:
            connection.execute(target, payload)

    def run(self):
        connection = connect(self.path)
        pending = 0
        last_commit = time.monotonic()
        try:
            while True:
                try:
                    item = self.queue.get(timeout=0.2)
                except Empty:
                    item = None
                if item is _STOP:
                    break
                if item is not None:
                    try:
                        self._apply(connection, item)
                        pending += 1
                    except sqlite3.Error as error:
                        self.error = error
                        print(f"[数据库] 写入失败: {error}", flush=True)
                if pending and time.monotonic() - last_commit >= self.commit_interval_s:
                    connection.commit()
                    pending = 0
                    last_commit = time.monotonic()
            while not self.queue.empty():
                item = self.queue.get_nowait()
                if item is not _STOP:
                    self._apply(connection, item)
            connection.commit()
        finally:
            connection.close()
