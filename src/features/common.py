"""Session timing shared by the feature modules: wall-clock minute alignment."""

from dataclasses import dataclass
from datetime import datetime
import math

import pandas as pd


@dataclass
class Session:
    id: int
    phase: str
    wall0: float            # epoch seconds at elapsed_s = 0
    end_elapsed: float      # last moment covered by the session
    screen: tuple | None    # (left, top, width, height) of the virtual screen, or None

    @property
    def minutes(self):
        """Epoch starts of the whole wall-clock minutes that lie fully inside the session."""
        first = math.ceil(self.wall0 / 60) * 60
        last = math.floor((self.wall0 + self.end_elapsed) / 60) * 60  # exclusive
        return pd.Index(range(first, last, 60), name="minute")

    def minute_of(self, elapsed):
        """Epoch minute start for a Series of elapsed_s values."""
        return ((self.wall0 + elapsed) // 60 * 60).astype("int64")


def load_sessions(conn):
    rows = conn.execute(
        "SELECT id, phase, started_at, ended_elapsed_s, screen_left, screen_top, screen_w, screen_h"
        " FROM sessions ORDER BY id").fetchall()
    sessions = []
    for sid, phase, started_at, ended, left, top, width, height in rows:
        if ended is None:  # collector did not stop cleanly: use the last recorded moment
            ended = max((conn.execute(f"SELECT MAX({col}) FROM {table} WHERE session_id = ?",
                                      (sid,)).fetchone()[0] or 0.0)
                        for table, col in (("mouse_samples", "elapsed_s"),
                                           ("key_events", "pressed_elapsed_s"),
                                           ("process_obs", "elapsed_s"),
                                           ("camera_obs", "elapsed_s")))
        screen = (left, top, width, height) if width else None
        sessions.append(Session(sid, phase, datetime.fromisoformat(started_at).timestamp(),
                                float(ended), screen))
    return sessions


def per_minute(series_by_minute, minutes, fill=None):
    """Align a groupby result to the session's minutes."""
    out = series_by_minute.reindex(minutes)
    return out.fillna(fill) if fill is not None else out
