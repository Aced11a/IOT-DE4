"""Agreement between the declared label and the foreground-process label, per minute.
Not part of the system.

Run from the project root:
    .venv\\Scripts\\python.exe -m validation.label_agreement [--db PATH]
"""

import argparse
from pathlib import Path
import sqlite3

import pandas as pd

from src.collect import config

RESULTS = Path(__file__).with_name("results")


def cohen_kappa(table):
    """table: square confusion matrix (same categories on both axes)."""
    total = table.to_numpy().sum()
    observed = table.to_numpy().diagonal().sum() / total
    expected = (table.sum(axis=0) * table.sum(axis=1)).sum() / total ** 2
    return observed, expected, (observed - expected) / (1 - expected)


def main():
    parser = argparse.ArgumentParser(description="人工声明与前台进程标签的一致率")
    parser.add_argument("--db", default=str(config.DEFAULT_DB))
    args = parser.parse_args()
    with sqlite3.connect(args.db) as conn:
        minutes = pd.read_sql("SELECT session_id, minute_start, manual_label, process_label, game_conflict"
                              " FROM features_1min", conn)
    both = minutes.dropna(subset=["manual_label", "process_label"])
    labels = sorted(set(both["manual_label"]) | set(both["process_label"]))
    table = pd.crosstab(both["manual_label"], both["process_label"]).reindex(
        index=labels, columns=labels, fill_value=0)
    observed, expected, kappa = cohen_kappa(table)
    lines = [f"有两方标签的分钟：{len(both)}（全部 {len(minutes)} 分钟）",
             "行 = 人工声明，列 = 前台进程（每分钟的多数）", table.to_string(),
             f"一致率 {observed:.1%}；按两方各自的类别比例，碰巧一致的期望值 {expected:.1%}；"
             f"Cohen's kappa = {kappa:.3f}",
             f"因“声明学习却连续 5 分钟以上是游戏”被丢弃的分钟：{int(minutes['game_conflict'].sum())}",
             "不一致的分钟："]
    wrong = both[both["manual_label"] != both["process_label"]]
    lines += [f"  会话 {r.session_id} {r.minute_start}：声明 {r.manual_label}，进程 {r.process_label}"
              for r in wrong.itertuples()]
    text = "\n".join(lines)
    print(text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "label_agreement.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
