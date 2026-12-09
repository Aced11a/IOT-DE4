"""mouse_samples / mouse_events -> 1-minute mouse features."""

import pandas as pd

from .common import per_minute

EDGE_PX = 2
JUMP_PX = 800  # provisional threshold


def mouse_features(conn, session):
    minutes = session.minutes
    s = pd.read_sql("SELECT elapsed_s AS e, x, y, distance_px AS dist, speed_px_s AS speed"
                    " FROM mouse_samples WHERE session_id = ?", conn, params=(session.id,))
    s["minute"] = session.minute_of(s["e"])
    if session.screen:
        left, _, width, _ = session.screen
        x_min, x_max = left, left + width - 1
    else:  # older sessions: use the x range actually reached
        x_min, x_max = (s["x"].min(), s["x"].max()) if len(s) else (0, 0)
    s["edge"] = ((s["x"] <= x_min + EDGE_PX) | (s["x"] >= x_max - EDGE_PX)).astype(float)
    s["moved"] = (s["dist"] > 0).astype(float).where(s["dist"].notna())
    s["jump"] = ((s["dist"] > JUMP_PX) & s["speed"].notna()).astype(int)

    groups = s.groupby("minute")
    out = pd.DataFrame(index=minutes)
    out["ms_samples"] = per_minute(groups.size(), minutes, 0).astype(int)
    out["ms_move_ratio"] = per_minute(groups["moved"].mean(), minutes)
    out["ms_speed_median"] = per_minute(groups["speed"].median(), minutes)
    out["ms_speed_p90"] = per_minute(groups["speed"].quantile(0.9), minutes)

    ev = pd.read_sql("SELECT elapsed_s AS e, kind, button FROM mouse_events WHERE session_id = ?",
                     conn, params=(session.id,))
    ev["minute"] = session.minute_of(ev["e"])

    def count(mask):
        return per_minute(ev[mask].groupby("minute").size(), minutes, 0).astype(int)

    out["ms_scrolls"] = count(ev["kind"] == "scroll")
    out["ms_left_clicks"] = count((ev["kind"] == "press") & (ev["button"] == "left"))
    out["ms_right_clicks"] = count((ev["kind"] == "press") & (ev["button"] == "right"))
    out["ms_edge_ratio"] = per_minute(groups["edge"].mean(), minutes)
    out["ms_jumps"] = per_minute(groups["jump"].sum(), minutes, 0).astype(int)
    out["ms_x_std"] = per_minute(groups["x"].std(ddof=0), minutes)
    out["ms_y_std"] = per_minute(groups["y"].std(ddof=0), minutes)
    return out
