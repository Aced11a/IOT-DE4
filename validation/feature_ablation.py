"""Feature ablation inside each modality. Not part of the system;
nothing is saved to data/models.

The feature set is the one the system selects (14 features: keyboard 3, mouse 7, camera 4)
and is not re-selected during the ablation. For each modality: a baseline using all of its
selected features, leave-one-out (drop one feature) and only-one (keep one feature). For the
three modalities together: leave-one-out over the 14 features and leave-one-modality-out.
Same conditions as the system: 3-minute windows, 1-minute step, per-session 70/30 time split,
MLP, mean and standard deviation of every feature. Metric: per-minute accuracy on the test
part, averaged over the random seeds.

Run from the project root:
    .venv\\Scripts\\python.exe -m validation.feature_ablation [--db PATH]
Writes validation/results/feature_ablation.csv and feature_ablation.txt.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.collect import config
from src.model import dataset as ds
from src.model.predict import predict_all
from src.model.train import HPARAMS, accuracy, fit

RESULTS = Path(__file__).with_name("results")
SEEDS = (0, 1, 2)
WINDOW = ds.WINDOW_MINUTES
GROUPS = ("keyboard", "mouse", "camera")


def run(features, minutes, starts):
    """Train on the given 1-minute features and score the test part, once per seed."""
    info, X = ds.build_windows(minutes, features, WINDOW)
    train, test = ds.split(info)
    scaler = ds.Standardizer().fit(X[train])
    Xs = scaler.transform(X)
    y = np.full(len(info), -1, dtype=np.int64)
    y[info["label"].notna().to_numpy()] = ds.encode(info["label"].dropna())
    window_acc, minute_acc, wrong_counts, wrong_first = [], [], [], ""
    for seed in SEEDS:
        model, _ = fit("mlp", Xs[train], y[train], {**HPARAMS, "seed": seed})
        pred = predict_all(minutes, model, scaler, features, WINDOW, starts)
        scored = pred["train_label"].notna() & pred["test_label"].notna()
        wrong = pred[scored & (pred["test_label"] != pred["train_label"])]
        window_acc.append(accuracy(model, Xs[test], y[test]))
        minute_acc.append(1 - len(wrong) / int(scored.sum()))
        wrong_counts.append(len(wrong))
        if seed == SEEDS[0]:
            wrong_first = " ".join(f"{r.session_id}@{r.minute_start[11:]}" for r in wrong.itertuples())
            n_minutes = int(scored.sum())
    return {"n_features": len(features), "n_inputs": int(X.shape[1]), "test_minutes": n_minutes,
            "window_acc": float(np.mean(window_acc)), "minute_acc": float(np.mean(minute_acc)),
            "minute_acc_min": float(np.min(minute_acc)), "minute_acc_max": float(np.max(minute_acc)),
            "wrong_minutes_mean": float(np.mean(wrong_counts)), "wrong_minutes_seed0": wrong_first}


def main():
    parser = argparse.ArgumentParser(description="模块内特征消融")
    parser.add_argument("--db", default=str(config.DEFAULT_DB))
    args = parser.parse_args()
    minutes = ds.load_minutes(args.db)
    starts = ds.test_starts(minutes)
    d = ds.effect_sizes(minutes, ds.base_features(minutes, "all"))
    selected = ds.select_features(d)
    groups = {g: [f for f in selected if ds.MODALITIES[g](f)] for g in GROUPS}
    assert sum(len(v) for v in groups.values()) == len(selected), "入选特征中有不属于三个模块的"

    rows = []

    def record(scope, kind, feature, features):
        result = run(features, minutes, starts)
        rows.append({"scope": scope, "kind": kind, "feature": feature,
                     "cohen_d": float(d[feature]) if feature in d.index else np.nan, **result})
        print(f"{scope:<9}{kind:<16}{feature:<24}每分钟准确率 {result['minute_acc']:.1%}", flush=True)

    for group, features in groups.items():
        record(group, "baseline", "(all)", features)
        for f in features:
            if len(features) > 1:
                record(group, "leave_one_out", f, [x for x in features if x != f])
        for f in features:
            record(group, "only_one", f, [f])
    record("all", "baseline", "(all)", selected)
    for f in selected:
        record("all", "leave_one_out", f, [x for x in selected if x != f])
    for group, features in groups.items():
        record("all", "leave_modality_out", group, [x for x in selected if x not in features])

    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "feature_ablation.csv", index=False)

    def block(scope):
        part = table[table["scope"] == scope].copy()
        part["minute_acc_%"] = (part["minute_acc"] * 100).round(1)
        part["range_%"] = [f"{lo * 100:.1f}–{hi * 100:.1f}"
                           for lo, hi in zip(part["minute_acc_min"], part["minute_acc_max"])]
        part["cohen_d"] = part["cohen_d"].round(2)
        return part[["kind", "feature", "cohen_d", "n_features", "n_inputs", "minute_acc_%", "range_%",
                     "wrong_minutes_mean", "wrong_minutes_seed0"]].to_string(index=False, na_rep="")

    text = [f"模块内特征消融（{WINDOW} 分钟窗口，步长 1 分钟；每个会话按时间前 70% 的分钟训练、后 30% 测试；MLP；",
            f"每个特征取窗口内的均值和标准差；每分钟准确率为随机种子 {SEEDS} 的平均，range 为三个种子的最小–最大；",
            f"特征集固定为正式系统入选的 {len(selected)} 个，不重新筛选；cohen_d 为训练分钟上的 d，play − study）", ""]
    for scope, title in (("keyboard", "键盘"), ("mouse", "鼠标"), ("camera", "摄像头"), ("all", "三路一起")):
        text += [f"[{title}]", block(scope), ""]
    (RESULTS / "feature_ablation.txt").write_text("\n".join(text), encoding="utf-8")
    print("\n" + "\n".join(text))
    print(f"已写入 {RESULTS / 'feature_ablation.csv'} 和 feature_ablation.txt")


if __name__ == "__main__":
    main()
