"""key_events -> 1-minute keyboard features."""

import pandas as pd

from .common import per_minute

WASD = {"vk:87", "vk:65", "vk:83", "vk:68"}  # W, A, S, D virtual-key codes
IDLE_GAP_S = 10.0


def idle_seconds(press_times, start, end, minutes):
    """Seconds of each minute that fall inside a gap of > IDLE_GAP_S between presses
    (session start and end count as boundaries)."""
    bounds = [start, *sorted(press_times), end]
    idle = pd.Series(0.0, index=minutes)
    wanted = set(minutes)
    for a, b in zip(bounds, bounds[1:]):
        if b - a <= IDLE_GAP_S:
            continue
        m = int(a // 60 * 60)
        while m < b:
            if m in wanted:
                idle[m] += max(0.0, min(b, m + 60) - max(a, m))
            m += 60
    return idle


def keyboard_features(conn, session):
    minutes = session.minutes
    df = pd.read_sql("SELECT key_id, pressed_elapsed_s AS e, duration_s AS d FROM key_events"
                     " WHERE session_id = ?", conn, params=(session.id,))
    df["minute"] = session.minute_of(df["e"])
    groups = df.groupby("minute")
    out = pd.DataFrame(index=minutes)
    out["key_presses"] = per_minute(groups.size(), minutes, 0).astype(int)
    presses = out["key_presses"].where(out["key_presses"] > 0)  # NaN: no ratio without presses

    def ratio(mask):
        return per_minute(df[mask].groupby("minute").size(), minutes, 0) / presses

    is_wasd = df["key_id"].isin(WASD)
    out["kb_wasd_ratio"] = ratio(is_wasd)
    out["kb_space_ratio"] = ratio(df["key_id"] == "space")
    out["kb_backspace_ratio"] = ratio(df["key_id"].isin({"backspace", "delete"}))
    out["kb_enter_ratio"] = ratio(df["key_id"] == "enter")
    out["kb_wasd_hold_median_s"] = per_minute(df[is_wasd].groupby("minute")["d"].median(), minutes)
    out["kb_distinct_keys"] = per_minute(groups["key_id"].nunique(), minutes, 0).astype(int)
    times = (session.wall0 + df["e"]).tolist()
    out["kb_idle_ratio"] = idle_seconds(times, session.wall0, session.wall0 + session.end_elapsed,
                                        minutes) / 60
    return out
