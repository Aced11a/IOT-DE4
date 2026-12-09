"""Raw tables -> features_1min (features + labels per minute).

Recomputes every session and replaces the table, so changed definitions only need
a re-run.

Run from the project root:
    .venv\\Scripts\\python.exe -m src.features.build_features [--db PATH]
"""

import argparse
from datetime import datetime
import sqlite3

import pandas as pd

from src.collect import config
from src.collect.db import SCHEMA, add_missing_columns
from .camera_features import camera_features
from .common import load_sessions
from .keyboard_features import keyboard_features
from .mouse_features import mouse_features

TRAIN_CLASSES = ("study", "play")
CONFLICT_MIN_MINUTES = 5  # declared study/other while a game is in front this long -> dropped
LABEL_COLUMNS = ["manual_label", "process_label", "label_switch", "game_conflict",
                 "final_label", "train_label"]


def manual_labels(conn, session, minutes):
    """Declared label per minute; a minute not covered by a single interval is a switch."""
    intervals = conn.execute("SELECT label, start_elapsed_s, end_elapsed_s FROM labels"
                             " WHERE session_id = ?", (session.id,)).fetchall()
    label = pd.Series(None, index=minutes, dtype=object)
    switch = pd.Series(0, index=minutes)
    for m in minutes:
        start, end = m - session.wall0, m + 60 - session.wall0
        overlapping = [(lab, a, b) for lab, a, b in intervals if a < end and b > start]
        if len(overlapping) == 1 and overlapping[0][1] <= start and overlapping[0][2] >= end:
            label[m] = overlapping[0][0]
        elif overlapping:
            switch[m] = 1
    return label, switch


def process_labels(conn, session, minutes):
    df = pd.read_sql("SELECT elapsed_s AS e, process_label AS p FROM process_obs"
                     " WHERE session_id = ? AND process_label IS NOT NULL",
                     conn, params=(session.id,))
    df["minute"] = session.minute_of(df["e"])
    majority = df.groupby("minute")["p"].agg(lambda p: p.value_counts().idxmax())
    return majority.reindex(minutes).astype(object)


def game_conflicts(manual, process):
    """1 for runs of >= CONFLICT_MIN_MINUTES consecutive minutes declared study/other
    while the foreground process is a game."""
    conflict = (manual.isin(["study", "other"]) & (process == "play")).astype(int)
    out = pd.Series(0, index=manual.index)
    run = []
    for m, flag in conflict.items():
        if flag and (not run or m - run[-1] == 60):
            run.append(m)
            continue
        if len(run) >= CONFLICT_MIN_MINUTES:
            out[run] = 1
        run = [m] if flag else []
    if len(run) >= CONFLICT_MIN_MINUTES:
        out[run] = 1
    return out


def session_minutes(conn, session):
    minutes = session.minutes
    if len(minutes) == 0:
        return None
    df = pd.concat([keyboard_features(conn, session), mouse_features(conn, session),
                    camera_features(conn, session)], axis=1)
    df["any_input"] = ((df["key_presses"] > 0) | (df["ms_move_ratio"].fillna(0) > 0)
                       | (df["ms_scrolls"] + df["ms_left_clicks"] + df["ms_right_clicks"] > 0)
                       ).astype(int)
    df["manual_label"], df["label_switch"] = manual_labels(conn, session, minutes)
    df["process_label"] = process_labels(conn, session, minutes)
    df["game_conflict"] = game_conflicts(df["manual_label"], df["process_label"])
    usable = (df["label_switch"] == 0) & (df["game_conflict"] == 0)
    df["final_label"] = df["manual_label"].where(usable)
    df["train_label"] = df["final_label"].where(df["final_label"].isin(TRAIN_CLASSES))
    df.insert(0, "session_id", session.id)
    df.insert(1, "minute_start", [datetime.fromtimestamp(m).isoformat(timespec="minutes")
                                  for m in minutes])
    return df.reset_index()  # keeps the epoch minute as column "minute"


def build(db_path):
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)       # older databases: create any missing tables/columns
        add_missing_columns(conn)
        parts = []
        for session in load_sessions(conn):
            df = session_minutes(conn, session)
            if df is not None:
                parts.append(df)
        if not parts:
            print("没有完整的分钟可计算。")
            return None
        minutes_df = pd.concat(parts, ignore_index=True)
        minutes_df.to_sql("features_1min", conn, if_exists="replace", index=False)
        conn.execute("DROP TABLE IF EXISTS segments_5min")  # table of an earlier version
        conn.commit()
        return minutes_df
    finally:
        conn.close()


def report(minutes_df):
    for sid, df in minutes_df.groupby("session_id"):
        print(f"会话 {sid}: {len(df)} 分钟（{df['minute_start'].iloc[0]} 起）；"
              f"可训练分钟 {df['train_label'].value_counts().to_dict()}；"
              f"切换分钟 {int(df['label_switch'].sum())}，游戏冲突丢弃 {int(df['game_conflict'].sum())}")


def main():
    parser = argparse.ArgumentParser(description="计算 1 分钟特征和标签")
    parser.add_argument("--db", default=str(config.DEFAULT_DB), help="数据库路径")
    args = parser.parse_args()
    minutes_df = build(args.db)
    if minutes_df is not None:
        print(f"已写入 features_1min（{len(minutes_df)} 行，{minutes_df.shape[1]} 列）")
        report(minutes_df)


if __name__ == "__main__":
    main()
