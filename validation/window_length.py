"""Accuracy against window length, using the system's own training and prediction code.
Not part of the system; nothing is saved to data/models.

Run from the project root:
    .venv\\Scripts\\python.exe -m validation.window_length [--db PATH]
Writes validation/results/window_length.csv and window_length.txt (tables only; the
report uses a table, not a figure).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.collect import config
from src.model import dataset as ds
from src.model.predict import predict_all
from src.model.train import HPARAMS, train_one

RESULTS = Path(__file__).with_name("results")
WINDOWS = (1, 2, 3, 5, 10, 15)
SEEDS = (0, 1, 2)
RUNS = (("mlp", "all"), ("logreg", "all"), ("mlp", "keyboard"), ("mlp", "mouse"), ("mlp", "camera"))


def minute_accuracy(result, minutes, window, starts):
    model, scaler, features = result["fitted"]
    pred = predict_all(minutes, model, scaler, features, window, starts)
    test = pred["train_label"].notna() & pred["test_label"].notna()
    wrong = pred[test & (pred["test_label"] != pred["train_label"])]
    return int(test.sum()), int(len(wrong)), [f"{r.session_id}@{r.minute_start[11:]}" for r in wrong.itertuples()]


def main():
    parser = argparse.ArgumentParser(description="窗口长度对比")
    parser.add_argument("--db", default=str(config.DEFAULT_DB))
    args = parser.parse_args()
    minutes = ds.load_minutes(args.db)
    starts = ds.test_starts(minutes)
    rows = []
    for window in WINDOWS:
        for kind, modality in RUNS:
            window_acc, minute_acc, wrong_lists, sizes = [], [], [], None
            for seed in SEEDS:
                result = train_one(kind, modality, minutes, window, save=False, hp={**HPARAMS, "seed": seed})
                n_minutes, n_wrong, wrong = minute_accuracy(result, minutes, window, starts)
                window_acc.append(result["test_acc"])
                minute_acc.append(1 - n_wrong / n_minutes)
                wrong_lists.append(wrong)
                sizes = (result["windows"]["train"], result["windows"]["test"], n_minutes, result["n_inputs"])
            rows.append({"window_min": window, "model": kind, "input": modality, "n_inputs": sizes[3],
                         "train_windows": sizes[0], "test_windows": sizes[1], "test_minutes": sizes[2],
                         "window_acc": np.mean(window_acc), "minute_acc": np.mean(minute_acc),
                         "minute_acc_min": np.min(minute_acc), "minute_acc_max": np.max(minute_acc),
                         "wrong_minutes_seed0": " ".join(wrong_lists[0])})
            print(f"窗口 {window:>2} 分钟 {kind:<6} {modality:<8} 每分钟准确率 {np.mean(minute_acc):.1%}", flush=True)
    table = pd.DataFrame(rows)
    table["first_result_after_min"] = table["window_min"]
    table["mixed_minutes_per_switch"] = table["window_min"] - 1
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "window_length.csv", index=False)

    pivot = table.assign(run=table["model"] + "_" + table["input"]).pivot(
        index="window_min", columns="run", values="minute_acc")[[f"{k}_{m}" for k, m in RUNS]]
    main_rows = table[(table["model"] == "mlp") & (table["input"] == "all")].set_index("window_min")
    text = [f"窗口长度对比（每个数为随机种子 {SEEDS} 的平均；每个会话按时间前 70% 的分钟训练、后 30% 测试；",
            "窗口为 W 分钟内各特征的均值和标准差，步长 1 分钟；特征按训练分钟的 Cohen's d 筛选）", "",
            "每分钟准确率（测试部分）：", (pivot * 100).round(1).to_string(), "",
            "MLP、全部输入：",
            main_rows[["n_inputs", "train_windows", "test_windows", "test_minutes", "window_acc", "minute_acc",
                       "first_result_after_min", "mixed_minutes_per_switch", "wrong_minutes_seed0"]].to_string(
                float_format=lambda v: f"{v:.3f}")]
    (RESULTS / "window_length.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n" + "\n".join(text))

    print(f"\n已写入 {RESULTS / 'window_length.csv'} 和 window_length.txt")


if __name__ == "__main__":
    main()
