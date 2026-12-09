"""Per-minute states from the trained model -> `predictions` table, plus per-minute accuracy.

The model's window (3 minutes) slides over features_1min in 1-minute steps; each minute gets
the average probability of every window covering it.

Run from the project root (after build_features and train):
    .venv\\Scripts\\python.exe -m src.model.predict [--model-file data\\models\\mlp_all.pt]
"""

import argparse
import sqlite3

import numpy as np
import pandas as pd

from src.collect import config
from . import dataset as ds
from .evaluate import away_rule, confusion, load_model
from .train import MODEL_DIR, predict_proba

OTHER_THRESHOLD = 0.6   # provisional: below this confidence the state is `other`
AWAY_MINUTES = 10       # provisional: idle + no face for this long -> `away`


def per_minute(n_minutes, probs, usable, window):
    """Average the probabilities of the usable windows covering each minute (window i covers
    minutes i .. i+window-1); also the number of those windows voting for each class."""
    total = np.zeros((n_minutes, probs.shape[1]))
    votes = np.zeros((n_minutes, probs.shape[1]))
    count = np.zeros(n_minutes, dtype=int)
    for start in np.flatnonzero(usable):
        covered = slice(start, start + window)
        total[covered] += probs[start]
        votes[covered, probs[start].argmax()] += 1
        count[covered] += 1
    with np.errstate(invalid="ignore"):
        mean = total / count[:, None]
    return mean, votes, count


def predict_session(session, model, scaler, features, window, test_start):
    """One row per minute of a session. test_start: epoch minute where the session's test
    part begins (None if it has none)."""
    session = session.sort_values("minute").reset_index(drop=True)
    if len(session) > 1 and (session["minute"].diff().dropna() != 60).any():
        raise SystemExit(f"会话 {session['session_id'].iloc[0]} 的分钟不连续，无法滑动窗口。")
    X = ds.window_matrix(session, features, window)
    probs = predict_proba(model, scaler.transform(X)) if len(X) else np.empty((0, len(ds.CLASSES)))
    starts = session["minute"].to_numpy()[:len(X)]
    mean, votes, count = per_minute(len(session), probs, np.ones(len(X), dtype=bool), window)

    out = session[["session_id", "minute", "minute_start", "train_label"]].copy()
    out["p_study"], out["p_play"] = mean[:, 0], mean[:, 1]
    out["n_windows"] = count
    covered = count > 0
    classes = np.array(ds.CLASSES, dtype=object)
    out["model_label"] = np.where(covered, classes[np.nan_to_num(mean).argmax(1)], None)
    out["vote_label"] = np.where(covered, classes[votes.argmax(1)], None)
    out["confidence"] = np.where(covered, np.nanmax(np.where(covered[:, None], mean, 0), axis=1), np.nan)

    # Test part: only windows lying entirely inside it, so no training minute takes part.
    out["in_test"] = 0
    out["test_label"] = None
    out["test_confidence"] = np.nan
    if test_start is not None:
        in_test = session["minute"].to_numpy() >= test_start
        strict_mean, _, strict_count = per_minute(len(session), probs, starts >= test_start, window)
        ok = in_test & (strict_count > 0)
        out.loc[in_test, "in_test"] = 1
        out.loc[ok, "test_label"] = classes[np.nan_to_num(strict_mean).argmax(1)][ok]
        out.loc[ok, "test_confidence"] = np.nanmax(np.nan_to_num(strict_mean), axis=1)[ok]
    return out


def final_state(pred, minutes):
    state = pred["model_label"].where(pred["confidence"] >= OTHER_THRESHOLD, "other")
    state = state.where(pred["model_label"].notna(), None)
    away = away_rule(minutes, AWAY_MINUTES).to_numpy()
    return state.mask(away, "away")


def predict_all(minutes, model, scaler, features, window, test_starts):
    parts = [predict_session(session, model, scaler, features, window, test_starts.get(int(sid)))
             for sid, session in minutes.groupby("session_id")]
    return pd.concat(parts, ignore_index=True)


def report(pred, window):
    labelled = pred["train_label"].notna()
    test = labelled & pred["test_label"].notna()
    right = pred.loc[test, "test_label"] == pred.loc[test, "train_label"]
    print(f"\n[1] 测试部分（每个会话最后 30% 的分钟，只用完全落在其中的窗口）：{int(test.sum())} 分钟，"
          f"准确率 {right.mean():.1%}（判错 {int((~right).sum())} 分钟）")
    print(confusion(pred.loc[test, "train_label"].to_numpy(), pred.loc[test, "test_label"].to_numpy()).to_string())
    for _, row in pred[test][~right].iterrows():
        print(f"  判错: 会话 {row['session_id']} {row['minute_start']} 声明 {row['train_label']}"
              f" → 预测 {row['test_label']}（置信度 {row['test_confidence']:.2f}）")
    low = pred.loc[test, "test_confidence"] < OTHER_THRESHOLD
    print(f"  测试分钟中置信度低于 {OTHER_THRESHOLD} 的有 {int(low.sum())} 个，"
          f"其中判错的 {int((low & ~right).sum())} 个")

    every = labelled & pred["model_label"].notna()
    print(f"\n[2] 全部有标签分钟（含训练过的分钟，偏乐观）：{int(every.sum())} 分钟，"
          f"概率平均 {(pred.loc[every, 'model_label'] == pred.loc[every, 'train_label']).mean():.1%}，"
          f"多数票 {(pred.loc[every, 'vote_label'] == pred.loc[every, 'train_label']).mean():.1%}")
    by_session = pred[every].groupby("session_id").apply(
        lambda g: pd.Series({"分钟": len(g), "准确率": (g["model_label"] == g["train_label"]).mean(),
                             "平均置信度": g["confidence"].mean()}), include_groups=False)
    print(by_session.to_string(float_format=lambda v: f"{v:.3f}"))

    print(f"\n[3] 最终状态（other 阈值 {OTHER_THRESHOLD}，away {AWAY_MINUTES} 分钟，均为暂定）：")
    print(pd.crosstab(pred["train_label"].fillna("无标签"), pred["state"].fillna("无结果")).to_string())
    print(f"没有模型结果的分钟（会话不足 {window} 分钟）：{int(pred['model_label'].isna().sum())}")


def main():
    parser = argparse.ArgumentParser(description="按 1 分钟步长预测每分钟状态，写入 predictions 表")
    parser.add_argument("--db", default=str(config.DEFAULT_DB), help="数据库路径")
    parser.add_argument("--model-file", default=str(MODEL_DIR / "mlp_all.pt"))
    args = parser.parse_args()
    model, ckpt = load_model(args.model_file)
    scaler = ds.Standardizer(ckpt["mean"], ckpt["std"])
    minutes = ds.load_minutes(args.db)
    window = ckpt["window_minutes"]
    pred = predict_all(minutes, model, scaler, ckpt["features"], window, ckpt["test_starts"])
    pred["state"] = final_state(pred, minutes).to_numpy()
    pred["model"] = f"{ckpt['kind']}_{ckpt['modality']}"

    stored = pred.drop(columns=["train_label", "test_label", "test_confidence"])
    with sqlite3.connect(args.db) as conn:
        stored.to_sql("predictions", conn, if_exists="replace", index=False)
    print(f"模型 {pred['model'].iloc[0]}，窗口 {window} 分钟，输入特征 {len(ckpt['features'])} 个；"
          f"已写入 predictions（{len(stored)} 行）")
    report(pred, window)


if __name__ == "__main__":
    main()
