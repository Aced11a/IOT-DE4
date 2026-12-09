"""Evaluate a trained model: test-window accuracy, the `other` threshold, the `away` rule.
Per-minute results are in predict.py.

Run from the project root:
    .venv\\Scripts\\python.exe -m src.model.evaluate [--model-file data\\models\\mlp_all.pt]
"""

import argparse

import numpy as np
import pandas as pd
import torch

from src.collect import config
from . import dataset as ds
from .train import MODEL_DIR, make_model, predict_proba

THRESHOLDS = np.arange(0.50, 0.96, 0.05)
AWAY_MINUTES = (5, 10, 15)


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = make_model(ckpt["kind"], len(ckpt["mean"]), ckpt["hparams"])
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt


def confusion(truth, pred):
    table = pd.crosstab(pd.Series(truth, name="真实"), pd.Series(pred, name="预测"))
    return table.reindex(index=ds.CLASSES, columns=ds.CLASSES, fill_value=0)


def away_rule(minutes, n):
    """Minutes inside runs of >= n consecutive minutes with no input and no face."""
    df = minutes.sort_values(["session_id", "minute"])
    idle = (df["any_input"] == 0) & (df["cam_face_present"] == 0)  # unknown face -> not idle
    away = pd.Series(False, index=df.index)
    for _, g in df[idle].groupby("session_id"):
        run = []
        for i, m in zip(g.index, g["minute"]):
            if run and m - df.at[run[-1], "minute"] != 60:
                away[run] = len(run) >= n
                run = []
            run.append(i)
        if run:
            away[run] = len(run) >= n
    return away.reindex(minutes.index)


def main():
    parser = argparse.ArgumentParser(description="评估已训练的模型")
    parser.add_argument("--db", default=str(config.DEFAULT_DB), help="数据库路径")
    parser.add_argument("--model-file", default=str(MODEL_DIR / "mlp_all.pt"))
    args = parser.parse_args()
    model, ckpt = load_model(args.model_file)
    minutes = ds.load_minutes(args.db)
    window = ckpt["window_minutes"]
    info, X = ds.build_windows(minutes, ckpt["features"], window)
    probs = predict_proba(model, ds.Standardizer(ckpt["mean"], ckpt["std"]).transform(X))
    print(f"模型 {ckpt['kind']}／输入 {ckpt['modality']}；窗口 {window} 分钟；"
          f"测试集为每个会话按时间最后 30% 的分钟内的窗口；训练时窗口数 {ckpt['result']['windows']}")

    # 1. Test windows
    _, test = ds.split(info)
    pred = np.array(ds.CLASSES)[probs.argmax(1)]
    truth = info["label"].to_numpy()
    p_max = probs.max(1)
    if not test.any():
        print("\n[1] 无测试窗口")
        return
    print(f"\n[1] 测试窗口 {test.sum()} 个，准确率 {(pred[test] == truth[test]).mean():.1%}")
    print(confusion(truth[test], pred[test]).to_string())

    # 2. `other` threshold
    other = (info["declared"] == "other").to_numpy()
    print(f"\n[2] other 阈值（测试窗口 {test.sum()} 个；声明为 other 的窗口 {other.sum()} 个，从未参与训练）")
    print(f"{'阈值':>6}{'study/play 保留':>16}{'保留部分准确率':>14}{'other 被识别':>14}")
    for t in THRESHOLDS:
        kept = test & (p_max >= t)
        acc = (pred[kept] == truth[kept]).mean() if kept.any() else float("nan")
        caught = (p_max[other] < t).mean() if other.any() else float("nan")
        print(f"{t:>6.2f}{kept.sum() / test.sum():>16.1%}{acc:>14.1%}{caught:>14.1%}")

    # 3. `away` rule (independent of the model)
    known = minutes["manual_label"].notna()
    truth_away = minutes["manual_label"] == "away"
    print(f"\n[3] away 规则（所有会话；声明 away 的分钟 {int(truth_away.sum())} 个）")
    for n in AWAY_MINUTES:
        pred_away = away_rule(minutes, n) & known
        tp = int((pred_away & truth_away).sum())
        precision = tp / pred_away.sum() if pred_away.sum() else float("nan")
        recall = tp / truth_away.sum() if truth_away.sum() else float("nan")
        print(f"  N={n:>2} 分钟：判为 away {int(pred_away.sum())} 分钟，精确率 {precision:.1%}，"
              f"召回率 {recall:.1%}")


if __name__ == "__main__":
    main()
