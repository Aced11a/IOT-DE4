"""Simulated week for the weekly overview: per-minute states resampled from the real ones.

Learns from the collected dataset (read-only) and writes only to `sim_predictions` in the
live database (never to `predictions`). Only states are simulated, not sensor data.

Run from the project root:
    .venv\\Scripts\\python.exe -m src.dashboard.simulate [--days 6] [--seed 0] [--end-date YYYY-MM-DD]
"""

import argparse
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src.collect import config
from . import store

MIN_SESSION_MINUTES = 15
# Of seeds 0-7 the one whose week is closest to the real data (139 min per day, 36% play).
DEFAULT_SEED = 7


def learn(conn):
    """Empirical patterns of the real per-minute predictions."""
    pred = pd.read_sql("SELECT session_id, minute, minute_start, state, confidence FROM predictions"
                       " WHERE state IN ('study', 'play') ORDER BY session_id, minute", conn)
    if pred.empty:
        raise SystemExit("predictions 表为空，无法学习模式。先运行 build_features 和 predict。")
    pred["day"] = pred["minute_start"].str[:10]
    block = (pred["state"] != pred["state"].shift()) | (pred["session_id"] != pred["session_id"].shift())
    blocks = pred.groupby(block.cumsum()).agg(state=("state", "first"), minutes=("state", "size"))
    sessions = pred.groupby("session_id").agg(start=("minute_start", "first"),
                                              minutes=("state", "size"), day=("day", "first"))
    sessions = sessions[sessions["minutes"] >= MIN_SESSION_MINUTES]
    start = pd.to_datetime(sessions["start"])
    return {
        "sessions_per_day": sessions.groupby("day").size().tolist(),
        "start_minute": (start.dt.hour * 60 + start.dt.minute).tolist(),  # minute of the day
        "session_minutes": sessions["minutes"].tolist(),
        "block_minutes": {s: blocks.loc[blocks["state"] == s, "minutes"].tolist() for s in ("study", "play")},
        "confidence": {s: pred.loc[pred["state"] == s, "confidence"].to_numpy() for s in ("study", "play")},
        "play_share": float((pred["state"] == "play").mean()),
    }


def simulate_day(day, patterns, rng, first_session):
    """Rows for one day: a few sessions, each a sequence of study/play blocks."""
    rows, busy_until = [], 0
    n_sessions = int(rng.choice(patterns["sessions_per_day"]))
    starts = sorted(int(rng.choice(patterns["start_minute"])) + int(rng.integers(-90, 91))
                    for _ in range(n_sessions))
    for index, start in enumerate(starts):
        start = max(start % (24 * 60), busy_until + 20)
        length = int(rng.choice(patterns["session_minutes"]) * rng.uniform(0.6, 1.2))
        length = max(MIN_SESSION_MINUTES, min(length, 24 * 60 - start))
        if length < MIN_SESSION_MINUTES:
            continue
        minute = 0
        while minute < length:
            # each block's state follows the real share of play minutes (not strict alternation)
            state = "play" if rng.random() < patterns["play_share"] else "study"
            block = int(rng.choice(patterns["block_minutes"][state]) * rng.uniform(0.5, 1.1))
            block = max(3, min(block, length - minute))
            for offset in range(block):
                when = datetime.combine(day, datetime.min.time()) + timedelta(minutes=start + minute + offset)
                rows.append({"day": day.isoformat(), "minute": int(when.timestamp()),
                             "minute_start": when.isoformat(timespec="minutes"),
                             "sim_session": first_session + index, "state": state,
                             "confidence": float(rng.choice(patterns["confidence"][state]))})
            minute += block
        busy_until = start + length
    return rows


def generate(db_path, live_db, days=7, seed=DEFAULT_SEED, end_date=None):
    """Simulate the `days` days before end_date; real days are skipped. By default end_date is
    the day after the dataset's last day, so the week that ends with the dataset is filled."""
    store.ensure_tables(live_db)
    data = store.connect_ro(db_path)
    conn = store.connect_rw(live_db)
    try:
        patterns = learn(data)
        real_days = {d["date"] for d in store.available_dates(data, conn) if d["source"] == "real"}
        end = date.fromisoformat(end_date) if end_date else date.fromisoformat(max(real_days)) + timedelta(days=1)
        rng = np.random.default_rng(seed)
        rows, session = [], 1
        for offset in range(days, 0, -1):
            day = end - timedelta(days=offset)
            day_rows = simulate_day(day, patterns, rng, session)
            if day.isoformat() not in real_days:
                rows += day_rows
            session += 10
        stamp = datetime.now().isoformat(timespec="seconds")
        with conn:
            conn.execute("DELETE FROM sim_predictions")
            conn.executemany(
                "INSERT INTO sim_predictions (day, minute, minute_start, sim_session, state,"
                " confidence, seed, generated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(r["day"], r["minute"], r["minute_start"], r["sim_session"], r["state"],
                  r["confidence"], seed, stamp) for r in rows])
        return pd.DataFrame(rows), patterns
    finally:
        conn.close()
        data.close()


def main():
    parser = argparse.ArgumentParser(description="模拟一周的每分钟状态，写入 sim_predictions")
    parser.add_argument("--db", default=str(config.DEFAULT_DB), help="已采集的数据集（只读）")
    parser.add_argument("--live-db", default=str(store.DEFAULT_LIVE_DB), help="实时库（写入 sim_predictions）")
    parser.add_argument("--days", type=int, default=7, help="模拟结束日期之前的几天")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--end-date", help="模拟这一天之前的几天（YYYY-MM-DD），默认是数据集最后一天的次日")
    args = parser.parse_args()
    rows, patterns = generate(args.db, args.live_db, args.days, args.seed, args.end_date)
    print(f"学到的模式：每天会话数 {patterns['sessions_per_day']}，"
          f"时间块（分钟）study {patterns['block_minutes']['study']}、play {patterns['block_minutes']['play']}")
    if rows.empty:
        print("没有生成任何分钟（这些日期都已有真实数据）。")
        return
    print(f"已写入 sim_predictions：{len(rows)} 分钟，随机种子 {args.seed}")
    print(rows.groupby(["day", "state"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
