"""features_1min -> sliding windows, feature matrix and the per-session 70/30 time split.

A window is WINDOW_MINUTES consecutive minutes of one session (step 1 minute); its input
is the mean and standard deviation of each selected 1-minute feature over those minutes.
"""

import sqlite3

import numpy as np
import pandas as pd

CLASSES = ("study", "play")
WINDOW_MINUTES = 3
TEST_FRACTION = 0.3  # last 30% of each session's labelled minutes, by time
QUALITY = {"ms_samples", "cam_obs"}  # data-quality counts, not behaviour
D_MIN = {"camera": 0.5, "default": 1.2}  # keep features whose |Cohen's d| exceeds this
MODALITIES = {
    "keyboard": lambda f: f == "key_presses" or f.startswith("kb_"),
    "mouse": lambda f: f.startswith("ms_"),
    "camera": lambda f: f.startswith(("cam_", "emo_")),
    "all": lambda f: True,
}
FEATURE_PREFIXES = ("kb_", "ms_", "cam_", "emo_")


def assign_parts(minutes):
    """'train' / 'test' for every labelled minute: within each session the labelled minutes
    are ordered by time and the last TEST_FRACTION are the test part."""
    part = pd.Series(None, index=minutes.index, dtype=object)
    labelled = minutes[minutes["train_label"].notna()]
    for _, rows in labelled.sort_values("minute").groupby("session_id"):
        n_test = int(round(len(rows) * TEST_FRACTION))
        part[rows.index[:len(rows) - n_test]] = "train"
        part[rows.index[len(rows) - n_test:]] = "test"
    return part


def load_minutes(db_path):
    """features_1min, ordered, with the train/test part of each minute."""
    with sqlite3.connect(db_path) as conn:
        minutes = pd.read_sql("SELECT * FROM features_1min", conn)
    minutes = minutes.sort_values(["session_id", "minute"]).reset_index(drop=True)
    minutes["part"] = assign_parts(minutes)
    return minutes


def base_features(minutes, modality):
    """Candidate 1-minute feature names for the chosen modality."""
    names = [c for c in minutes.columns
             if c in ("key_presses", "any_input") or c.startswith(FEATURE_PREFIXES)]
    keep = MODALITIES[modality]
    return [n for n in names if n not in QUALITY and keep(n)]


def effect_sizes(minutes, features):
    """Cohen's d (play - study) of each 1-minute feature, from training minutes only."""
    rows = minutes[minutes["part"] == "train"]
    study = rows.loc[rows["train_label"] == "study", features]
    play = rows.loc[rows["train_label"] == "play", features]
    with np.errstate(all="ignore"):
        return (play.mean() - study.mean()) / np.sqrt((play.var() + study.var()) / 2)


def select_features(d):
    """Features whose |d| exceeds the threshold for their modality (D_MIN)."""
    def threshold(name):
        return D_MIN["camera"] if MODALITIES["camera"](name) else D_MIN["default"]
    return [name for name, value in d.items() if abs(value) > threshold(name)]


def window_columns(features):
    return [f"{f}_mean" for f in features] + [f"{f}_std" for f in features]


def window_matrix(session, features, window=WINDOW_MINUTES):
    """Rows = windows of one session's minutes (ordered, consecutive); row i is the window
    starting at minute i. Columns: mean of each feature, then std (ddof=0) of each."""
    n = len(session) - window + 1
    if n <= 0:
        return np.empty((0, 2 * len(features)))
    rolling = session[features].rolling(window, min_periods=1)
    mean, std = rolling.mean().to_numpy(), rolling.std(ddof=0).to_numpy()
    return np.hstack([mean[window - 1:], std[window - 1:]])


def uniform(values):
    """The shared value of a window's minutes, or None if they differ or any is missing."""
    first = values[0]
    return first if first is not None and all(v == first for v in values) else None


def build_windows(minutes, features, window=WINDOW_MINUTES):
    """One row per window. Returns (info, X); info has session_id, start (epoch of the first
    minute), label (shared train_label or None), declared (shared final_label or None) and
    part ('train' / 'test' when every minute is in that part, else None)."""
    info, blocks = [], []
    for sid, session in minutes.groupby("session_id"):
        session = session.sort_values("minute").reset_index(drop=True)
        X = window_matrix(session, features, window)
        if not len(X):
            continue
        start = session["minute"].to_numpy()
        consecutive = start[window - 1:] - start[:len(X)] == 60 * (window - 1)
        columns = {name: session[name].astype(object).where(session[name].notna(), None).tolist()
                   for name in ("train_label", "final_label", "part")}
        for i in np.flatnonzero(consecutive):
            label = uniform(columns["train_label"][i:i + window])
            info.append({"session_id": sid, "start": int(start[i]),
                         "label": label if label in CLASSES else None,
                         "declared": uniform(columns["final_label"][i:i + window]),
                         "part": uniform(columns["part"][i:i + window])})
        blocks.append(X[consecutive])
    info = pd.DataFrame(info, columns=["session_id", "start", "label", "declared", "part"])
    X = np.vstack(blocks) if blocks else np.empty((0, 2 * len(features)))
    return info, X


def split(info):
    """Boolean masks (train, test) over labelled windows lying entirely in one part."""
    labelled = info["label"].notna()
    return ((labelled & (info["part"] == "train")).to_numpy(),
            (labelled & (info["part"] == "test")).to_numpy())


def test_starts(minutes):
    """{session_id: epoch minute where the session's test part begins}."""
    rows = minutes[minutes["part"] == "test"]
    return {int(sid): int(start) for sid, start in rows.groupby("session_id")["minute"].min().items()}


class Standardizer:
    """Training-set mean/std per column (NaN ignored); NaN -> 0 after scaling."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, X):
        with np.errstate(all="ignore"):
            self.mean = np.nan_to_num(np.nanmean(X, axis=0))
            std = np.nan_to_num(np.nanstd(X, axis=0))
        self.std = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X):
        return np.nan_to_num((X - self.mean) / self.std).astype(np.float32)


def encode(labels):
    return np.array([CLASSES.index(label) for label in labels], dtype=np.int64)
