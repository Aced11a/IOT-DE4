"""Train the study/play window classifier (MLP, or logistic regression as the baseline).

Run from the project root (after src.features.build_features):
    .venv\\Scripts\\python.exe -m src.model.train                 # MLP, all inputs
    .venv\\Scripts\\python.exe -m src.model.train --model logreg
    .venv\\Scripts\\python.exe -m src.model.train --modality keyboard
    .venv\\Scripts\\python.exe -m src.model.train --ablation      # all comparisons
"""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from src.collect import config
from . import dataset as ds

MODEL_DIR = config.PROJECT_ROOT / "data" / "models"
HPARAMS = {"hidden": (64, 32), "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4,
           "batch_size": 64, "epochs": 500, "seed": 0}


def make_model(kind, n_inputs, hp=HPARAMS):
    if kind == "logreg":
        return nn.Linear(n_inputs, len(ds.CLASSES))
    layers, width = [], n_inputs
    for hidden in hp["hidden"]:
        layers += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(hp["dropout"])]
        width = hidden
    return nn.Sequential(*layers, nn.Linear(width, len(ds.CLASSES)))


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X).to(next(model.parameters()).device))
        return torch.softmax(logits, dim=1).cpu().numpy()


def fit(kind, X_train, y_train, hp=HPARAMS):
    """Class-weighted cross-entropy, Adam, a fixed number of epochs (no validation set)."""
    torch.manual_seed(hp["seed"])
    dev = device()
    model = make_model(kind, X_train.shape[1], hp).to(dev)
    counts = np.bincount(y_train, minlength=len(ds.CLASSES))
    weights = torch.tensor(np.where(counts > 0, len(y_train) / np.maximum(counts, 1) / len(counts), 0),
                           dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    Xt, yt = torch.from_numpy(X_train).to(dev), torch.from_numpy(y_train).to(dev)
    generator = torch.Generator().manual_seed(hp["seed"])
    for _ in range(hp["epochs"]):
        model.train()
        for batch in torch.randperm(len(Xt), generator=generator).split(hp["batch_size"]):
            optimizer.zero_grad()
            loss_fn(model(Xt[batch]), yt[batch]).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        train_loss = loss_fn(model(Xt), yt).item()
    return model, {"epochs": hp["epochs"], "train_loss": train_loss}


def accuracy(model, X, y):
    return float((predict_proba(model, X).argmax(1) == y).mean()) if len(y) else None


def train_one(kind, modality, minutes, window=ds.WINDOW_MINUTES, save=True, hp=HPARAMS):
    candidates = ds.base_features(minutes, modality)
    d = ds.effect_sizes(minutes, candidates)  # training minutes only
    features = ds.select_features(d)
    if not features:
        raise SystemExit(f"输入“{modality}”中没有特征超过 |d| 阈值 {ds.D_MIN}。")
    info, X = ds.build_windows(minutes, features, window)
    if info["label"].notna().sum() == 0:
        raise SystemExit(f"没有有标签的窗口（需要同一会话中连续 {window} 分钟、同一 study/play 标签）。")
    train, test = ds.split(info)
    labels = info["label"]
    for cls in ds.CLASSES:
        if not (labels[train] == cls).any() or not (labels[test] == cls).any():
            raise SystemExit(f"“{cls}”在训练集或测试集中没有窗口，数据太少，无法按 7:3 切分。")
    scaler = ds.Standardizer().fit(X[train])
    Xs = scaler.transform(X)
    y = np.full(len(info), -1, dtype=np.int64)
    y[info["label"].notna().to_numpy()] = ds.encode(info["label"].dropna())
    started = time.perf_counter()
    model, history = fit(kind, Xs[train], y[train], hp)
    result = {
        "model": kind, "modality": modality, "n_inputs": int(X.shape[1]), "window_minutes": window,
        "n_candidates": len(candidates),
        "effect_sizes": {name: round(float(d[name]), 3) for name in features},
        "windows": {"train": int(train.sum()), "test": int(test.sum())},
        "train_counts": dict(zip(ds.CLASSES, np.bincount(y[train], minlength=2).tolist())),
        "test_counts": dict(zip(ds.CLASSES, np.bincount(y[test], minlength=2).tolist())),
        "train_acc": accuracy(model, Xs[train], y[train]),
        "test_acc": accuracy(model, Xs[test], y[test]),
        "train_seconds": round(time.perf_counter() - started, 2),
        "device": str(device()), **history,
    }
    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        path = MODEL_DIR / f"{kind}_{modality}.pt"
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "kind": kind, "modality": modality, "features": features,
                    "mean": scaler.mean, "std": scaler.std, "hparams": hp,
                    "window_minutes": window, "test_starts": ds.test_starts(minutes),
                    "test_windows": [(int(s), int(t)) for s, t in
                                     zip(info.loc[test, "session_id"], info.loc[test, "start"])],
                    "result": result}, path)
        result["path"] = str(path)
    result["fitted"] = (model, scaler, features)  # for callers that evaluate further; not saved
    return result


def fmt(value):
    return "—" if value is None else f"{value:.1%}"


def main():
    parser = argparse.ArgumentParser(description="训练 study/play 窗口分类器")
    parser.add_argument("--db", default=str(config.DEFAULT_DB), help="数据库路径")
    parser.add_argument("--model", choices=("mlp", "logreg"), default="mlp")
    parser.add_argument("--modality", choices=tuple(ds.MODALITIES), default="all")
    parser.add_argument("--ablation", action="store_true",
                        help="训练 MLP（全部／键盘／鼠标／摄像头）和逻辑回归（全部），打印对比表")
    args = parser.parse_args()
    minutes = ds.load_minutes(args.db)

    runs = ([("mlp", m) for m in ("all", "keyboard", "mouse", "camera")] + [("logreg", "all")]
            if args.ablation else [(args.model, args.modality)])
    print(f"设备: {device()}" + (f"（{torch.cuda.get_device_name(0)}）" if torch.cuda.is_available() else ""))
    print(f"{'模型':<7}{'输入':<10}{'维度':>5}{'训练/测试窗口':>14}"
          f"{'训练准确率':>10}{'测试准确率':>10}{'轮数':>6}{'耗时s':>7}")
    for kind, modality in runs:
        r = train_one(kind, modality, minutes)
        w = r["windows"]
        print(f"{kind:<7}{modality:<10}{r['n_inputs']:>5}"
              f"{w['train']:>10}/{w['test']:<6}"
              f"{fmt(r['train_acc']):>12}{fmt(r['test_acc']):>12}"
              f"{r['epochs']:>6}{r['train_seconds']:>8}")
        if modality == "all" and kind == "mlp" or not args.ablation:
            chosen = r
    print(f"入选特征 {len(chosen['effect_sizes'])}／{chosen['n_candidates']} 个"
          f"（训练集 Cohen's d，键鼠 |d|>{ds.D_MIN['default']}，摄像头 |d|>{ds.D_MIN['camera']}）：")
    for name, value in sorted(chosen["effect_sizes"].items(), key=lambda kv: -abs(kv[1])):
        print(f"  {name:<24}{value:>7.2f}")
    print(f"窗口 {ds.WINDOW_MINUTES} 分钟、步长 1 分钟。训练集类别窗口数: {r['train_counts']}；"
          f"测试集: {r['test_counts']}（每个会话按时间最后 {ds.TEST_FRACTION:.0%} 的分钟）；"
          f"模型保存在 {MODEL_DIR}")


if __name__ == "__main__":
    main()
