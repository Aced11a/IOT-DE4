"""Write the public copy of the collected dataset (data/iot_public.sqlite3).

The raw database stays on the author's computer. The public copy differs in three ways:

1. key_events: the press and release times are removed. Each row keeps only the
   wall-clock minute it belongs to (pressed_elapsed_s and pressed_at are set to the start
   of that minute, released_at and interval_s are empty), and the rows of every minute are
   put in a random order with new ids. What remains per minute is which keys were pressed,
   how often, and how long each was held (duration_s) - not the order they were typed in.
2. camera_obs.frame_path is emptied: the saved camera frames show the author's face and
   are not published.
3. screenshots is emptied: the two screenshots it points to are not published.

Every other table is copied unchanged, including features_1min and predictions, which were
computed from the raw data. Recomputing the features from this copy gives the same
keyboard counts and ratios, but not kb_idle_ratio, which needs the press times.

Usage:  python -m tools.export_public_dataset [--src data/iot.sqlite3] [--dst data/iot_public.sqlite3]
"""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import random
import sqlite3

ROOT = Path(__file__).resolve().parents[1]


def minute_rows(conn, rng):
    """key_events rows without times, shuffled inside each wall-clock minute."""
    rows = []
    for sid, started_at in conn.execute("SELECT id, started_at FROM sessions ORDER BY id"):
        wall0 = datetime.fromisoformat(started_at).timestamp()
        by_minute = {}
        for key_id, elapsed, duration in conn.execute(
                "SELECT key_id, pressed_elapsed_s, duration_s FROM key_events WHERE session_id = ?", (sid,)):
            by_minute.setdefault(int((wall0 + elapsed) // 60 * 60), []).append((key_id, duration))
        for minute in sorted(by_minute):
            events = by_minute[minute]
            rng.shuffle(events)
            start = max(minute, wall0)  # the first minute of a session starts with the session
            stamp = datetime.fromtimestamp(start, timezone.utc).isoformat(timespec="milliseconds")
            rows += [(sid, key_id, stamp, start - wall0, None, duration, None)
                     for key_id, duration in events]
    return rows


def export(src, dst):
    dst = Path(dst)
    for leftover in (dst, Path(str(dst) + "-wal"), Path(str(dst) + "-shm")):
        leftover.unlink(missing_ok=True)
    rng = random.SystemRandom()  # not reproducible on purpose: the order cannot be undone
    with closing(sqlite3.connect(f"file:{Path(src).as_posix()}?mode=ro", uri=True)) as old, \
            closing(sqlite3.connect(dst)) as new:
        schema = old.execute("SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL"
                             " ORDER BY type DESC").fetchall()  # tables before indexes
        for _, _, sql in schema:
            new.execute(sql)
        for kind, name, _ in schema:
            if kind != "table" or name in ("key_events", "screenshots"):
                continue
            rows = old.execute(f"SELECT * FROM [{name}]").fetchall()
            if rows:
                new.executemany(f"INSERT INTO [{name}] VALUES ({','.join('?' * len(rows[0]))})", rows)
        new.executemany("INSERT INTO key_events (session_id, key_id, pressed_at, pressed_elapsed_s,"
                        " released_at, duration_s, interval_s) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        minute_rows(old, rng))
        new.execute("UPDATE camera_obs SET frame_path = NULL")
        new.commit()
        new.execute("VACUUM")
        return {name: new.execute(f"SELECT COUNT(*) FROM [{name}]").fetchone()[0]
                for kind, name, _ in schema if kind == "table"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", default=str(ROOT / "data" / "iot.sqlite3"))
    parser.add_argument("--dst", default=str(ROOT / "data" / "iot_public.sqlite3"))
    args = parser.parse_args()
    for name, count in export(args.src, args.dst).items():
        print(f"{name:16s}{count:>9,d}")
    print(f"written: {args.dst}")


if __name__ == "__main__":
    main()
