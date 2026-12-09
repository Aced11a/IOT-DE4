"""Basic time-series views of the collected data, study vs play.
Not part of the system: reads the database, writes figures to validation/figures/.

Run from the project root:
    .venv\\Scripts\\python.exe -m validation.timeseries_figures [--db PATH]
"""

import argparse
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.collect import config  # noqa: E402

FIGURES = Path(__file__).with_name("figures")
SESSIONS = {2: "play", 3: "study", 4: "study", 5: "study", 6: "play", 7: "study"}
TIMELINE = {"study": 4, "play": 6}          # one session of each for the time-series figure
COLORS = {"study": "tab:blue", "play": "tab:red"}
EMOTIONS = ("neutral", "surprise", "happy", "sad", "angry", "contempt", "disgust", "fear")
MIN_PRESSES = 5                              # keys pressed less often are left blank in hold heatmaps


def vk(char):
    return f"vk:{ord(char)}"


# Generic ANSI layout: rows of (label, key_id, width in key units). Virtual-key codes are
# not guaranteed to sit at these physical positions on every keyboard.
LAYOUT = [
    [("Esc", "esc", 1)] + [(f"F{i}", f"f{i}", 1) for i in range(1, 13)],
    [("`", "vk:192", 1)] + [(c, vk(c), 1) for c in "1234567890"]
    + [("-", "vk:189", 1), ("=", "vk:187", 1), ("Bksp", "backspace", 2)],
    [("Tab", "tab", 1.5)] + [(c, vk(c), 1) for c in "QWERTYUIOP"]
    + [("[", "vk:219", 1), ("]", "vk:221", 1), ("\\", "vk:220", 1.5)],
    [("Caps", "caps_lock", 1.75)] + [(c, vk(c), 1) for c in "ASDFGHJKL"]
    + [(";", "vk:186", 1), ("'", "vk:222", 1), ("Enter", "enter", 2.25)],
    [("Shift", "shift", 2.25)] + [(c, vk(c), 1) for c in "ZXCVBNM"]
    + [(",", "vk:188", 1), (".", "vk:190", 1), ("/", "vk:191", 1), ("Shift", "shift_r", 2.75)],
    [("Ctrl", "ctrl_l", 1.25), ("Win", "cmd", 1.25), ("Alt", "alt_l", 1.25), ("Space", "space", 6.25),
     ("Alt", "alt_gr", 1.25), ("Ctrl", "ctrl_r", 1.25), ("←", "left", 1), ("↑", "up", 1),
     ("↓", "down", 1), ("→", "right", 1)],
]


def keyboard_heatmap(ax, values, norm, cmap, title, fmt):
    """values: {key_id: number}. Keys without a value are drawn empty."""
    for row_index, row in enumerate(LAYOUT):
        x = 0.0
        for label, key_id, width in row:
            value = values.get(key_id)
            face = cmap(norm(value)) if value is not None and value > 0 else "white"
            ax.add_patch(Rectangle((x, -row_index), width - 0.08, 0.92, facecolor=face,
                                   edgecolor="grey", linewidth=0.5))
            dark = value is not None and value > 0 and norm(value) > 0.55
            ax.text(x + width / 2 - 0.04, -row_index + 0.62, label, ha="center", va="center",
                    fontsize=7, color="white" if dark else "black")
            if value is not None and value > 0:
                ax.text(x + width / 2 - 0.04, -row_index + 0.25, fmt(value), ha="center", va="center",
                        fontsize=6, color="white" if dark else "black")
            x += width
    ax.set(xlim=(-0.2, 16.7), ylim=(-len(LAYOUT) + 0.9, 1.1), title=title)
    ax.set_aspect("equal")
    ax.axis("off")


def keyboard_figures(keys):
    cmap = plt.get_cmap("viridis_r")
    for kind, title, label, fmt in (
            ("share", "Share of key presses", "share of presses (log scale)", lambda v: f"{v:.1%}"),
            ("hold", "Median hold time per key", "median hold time, s (log scale)", lambda v: f"{v:.2f}")):
        data = {}
        for cls, group in keys.groupby("cls"):
            counts = group["key_id"].value_counts()
            if kind == "share":
                data[cls] = (counts / counts.sum()).to_dict()
            else:
                medians = group.groupby("key_id")["d"].median()
                data[cls] = medians[counts[counts >= MIN_PRESSES].index].to_dict()
        every = [v for d in data.values() for v in d.values() if v and v > 0]
        norm = LogNorm(vmin=min(every), vmax=max(every))
        fig, axes = plt.subplots(2, 1, figsize=(10, 7.4))
        for ax, cls in zip(axes, ("study", "play")):
            keyboard_heatmap(ax, data[cls], norm, cmap, f"{title} — {cls}", fmt)
        fig.subplots_adjust(right=0.88, hspace=0.12, top=0.95, bottom=0.03)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([0.9, 0.2, 0.02, 0.6]),
                     label=label)
        fig.savefig(FIGURES / f"keyboard_{kind}_heatmap.png", dpi=170)
        plt.close(fig)


def interval_figure(keys):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    bins = np.logspace(-3, 2, 70)
    for cls, group in keys.groupby("cls"):
        gaps = group.sort_values(["s", "e"]).groupby("s")["e"].diff().dropna()
        gaps = gaps[gaps > 0]
        axes[0].hist(gaps, bins=bins, histtype="step", weights=np.full(len(gaps), 1 / len(gaps)),
                     color=COLORS[cls], lw=1.4,
                     label=f"{cls} (n={len(gaps):,}, median {gaps.median() * 1000:.0f} ms)")
        ordered = np.sort(gaps.to_numpy())
        axes[1].plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered), color=COLORS[cls], label=cls)
    axes[0].set(xscale="log", xlabel="interval between consecutive key presses (s)",
                ylabel="share of intervals per bin", title="Inter-key interval")
    axes[1].set(xscale="log", xlabel="interval between consecutive key presses (s)",
                ylabel="cumulative share", title="Cumulative distribution", xlim=(1e-3, 1e2))
    for x in (0.05, 10):
        axes[1].axvline(x, color="grey", ls=":", lw=0.8)
    axes[1].text(0.05, 0.92, " 50 ms", fontsize=8)
    axes[1].text(10, 0.5, " 10 s\n (idle gap)", fontsize=8)
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "key_interval_distribution.png", dpi=170)
    plt.close(fig)


def interval_compact_figure(keys):
    """The histogram alone at single-column width (8 pt text), for the Keyboard subsection of the
    report. Bins are equal on the log axis (8 per decade); a bar is the percentage of all intervals
    of that class that fall in the bin. The line marks the 15.6 ms resolution of time.monotonic()."""
    resolution = 0.0156
    bins = np.logspace(-3, 2, 41)
    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(figsize=(3.5, 1.9))
        for cls in ("study", "play"):
            group = keys[keys["cls"] == cls]
            gaps = group.sort_values(["s", "e"]).groupby("s")["e"].diff().dropna()
            gaps = gaps[gaps > 0]
            ax.hist(gaps, bins=bins, histtype="step", weights=np.full(len(gaps), 100 / len(gaps)),
                    color=COLORS[cls], lw=1.2, label=f"{cls} (median {gaps.median() * 1000:.0f} ms)")
            print(f"按键间隔 {cls}：n={len(gaps):,}，中位 {gaps.median() * 1000:.0f} 毫秒，"
                  f"短于 15.6 毫秒 {(gaps < resolution).mean():.1%}，短于 50 毫秒 {(gaps < 0.05).mean():.1%}")
        ax.axvline(resolution, color="k", ls="--", lw=0.8)
        ax.text(resolution * 0.85, ax.get_ylim()[1] * 0.93, "15.6 ms", ha="right", va="top", fontsize=7)
        ax.set(xscale="log", xlim=(1e-3, 1e2), xlabel="interval between consecutive keystrokes",
               ylabel="share of intervals (%)")
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100], labels=["1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s"])
        ax.minorticks_off()
        ax.grid(alpha=0.3)
        ax.tick_params(length=2.5, pad=2)
        ax.legend(fontsize=7, loc="upper right", handlelength=1.2, handletextpad=0.4, borderpad=0.3)
        fig.tight_layout(pad=0.3)
        fig.savefig(FIGURES / "key_interval_compact.png", dpi=300)
        fig.savefig(FIGURES / "key_interval_compact.pdf")
        plt.close(fig)


def mouse_figure(conn):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    speed_bins, accel_bins = np.logspace(0, 5, 70), np.logspace(1, 7, 70)
    samples = {}
    for sid, cls in SESSIONS.items():
        df = pd.read_sql("SELECT elapsed_s AS e, x, speed_px_s AS v, accel_x_px_s2 AS ax, accel_y_px_s2 AS ay"
                         " FROM mouse_samples WHERE session_id = ? ORDER BY e", conn, params=(sid,))
        df["a"] = np.hypot(df["ax"], df["ay"])
        samples.setdefault(cls, []).append(df)
    for cls, parts in samples.items():
        df = pd.concat(parts)
        moving, accel = df["v"][df["v"] > 0], df["a"][df["a"] > 0]
        axes[0, 0].hist(moving, bins=speed_bins, histtype="step", color=COLORS[cls], lw=1.4,
                        weights=np.full(len(moving), 1 / len(moving)),
                        label=f"{cls}: moving {len(moving) / df['v'].notna().sum():.0%} of samples, "
                              f"median {moving.median():.0f} px/s")
        axes[0, 1].hist(accel, bins=accel_bins, histtype="step", color=COLORS[cls], lw=1.4,
                        weights=np.full(len(accel), 1 / len(accel)),
                        label=f"{cls}: median {accel.median():,.0f} px/s²")
    axes[0, 0].set(xscale="log", xlabel="pointer speed while moving (px/s)", ylabel="share of samples per bin",
                   title="Pointer speed (10 Hz samples)")
    axes[0, 1].set(xscale="log", xlabel="pointer acceleration magnitude (px/s²)",
                   ylabel="share of samples per bin",
                   title="Pointer acceleration (second difference of position)")
    for ax, cls in zip(axes[1], ("study", "play")):
        df = samples[cls][-1 if cls == "play" else 0]
        window = (df["v"] > 0).rolling(600).mean()          # the minute with the most movement
        end = int(window.idxmax())
        part = df.iloc[max(0, end - 600):end]
        ax.plot(part["e"] - part["e"].iloc[0], part["x"], color=COLORS[cls], lw=0.8)
        ax.set(xlabel="time (s)", ylabel="pointer x (px)", ylim=(-50, 2610),
               title=f"Raw pointer x, minute with most movement — {cls}")
    axes[0, 0].legend(fontsize=7.5)
    axes[0, 1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "mouse_speed_acceleration.png", dpi=170)
    plt.close(fig)


def pointer_lock_figure(conn):
    """The two raw pointer-x traces of mouse_figure alone, at single-column width (8 pt text), for
    the feature subsection of the report: (a) study, (b) play, each the minute with the most
    movement of one session (same choice as mouse_figure). Dashed lines mark the screen edges."""
    traces, right_edge = {}, 0
    for cls, sid in (("study", next(s for s, c in SESSIONS.items() if c == "study")),
                     ("play", [s for s, c in SESSIONS.items() if c == "play"][-1])):
        df = pd.read_sql("SELECT elapsed_s AS e, x, speed_px_s AS v FROM mouse_samples"
                         " WHERE session_id = ? ORDER BY e", conn, params=(sid,))
        right_edge = max(right_edge, float(df["x"].max()))
        end = int((df["v"] > 0).rolling(600).mean().idxmax())      # the minute with the most movement
        part = df.iloc[max(0, end - 600):end]
        traces[cls] = (part["e"] - part["e"].iloc[0], part["x"] / 1000)
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.titlepad": 3}):
        fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.65), sharey=True)
        for ax, letter, cls in zip(axes, "ab", ("study", "play")):
            for edge in (0, right_edge / 1000):
                ax.axhline(edge, color="k", ls="--", lw=0.6)
            ax.plot(*traces[cls], color=COLORS[cls], lw=0.7)
            ax.set(xlabel="time (s)", xlim=(0, 60), ylim=(-0.12, right_edge / 1000 + 0.12))
            ax.set_xticks([0, 20, 40, 60])
            ax.set_title(f"({letter}) {cls}", loc="left")
            ax.tick_params(length=2.5, pad=2)
        axes[0].set_ylabel("pointer x (1000 px)")
        fig.tight_layout(pad=0.3, w_pad=0.8)
        fig.savefig(FIGURES / "pointer_lock_compact.png", dpi=300)
        fig.savefig(FIGURES / "pointer_lock_compact.pdf")
        plt.close(fig)
    print(f"指针锁定图：屏幕右边缘 x = {right_edge:.0f} px")


def timeline_figure(minutes):
    fig, axes = plt.subplots(4, 2, figsize=(12, 8.5), sharex="col",
                             gridspec_kw={"height_ratios": [1, 1, 1.2, 0.18]})
    limits = {"key_presses": minutes["key_presses"].max() * 1.05, "ms_speed_p90": minutes["ms_speed_p90"].max() * 1.05}
    for col, (cls, sid) in enumerate(TIMELINE.items()):
        df = minutes[minutes["session_id"] == sid].sort_values("minute").reset_index(drop=True)
        t = np.arange(len(df))
        axes[0, col].bar(t, df["key_presses"], width=1.0, color=COLORS[cls])
        axes[0, col].set(ylabel="key presses / min", ylim=(0, limits["key_presses"]),
                         title=f"{cls} — session {sid} ({len(df)} min)")
        axes[1, col].plot(t, df["ms_speed_p90"], color=COLORS[cls], lw=1)
        axes[1, col].set(ylabel="pointer speed p90 (px/s)", ylim=(0, limits["ms_speed_p90"]))
        stack = [df[f"emo_{name}"].fillna(0) for name in EMOTIONS]
        axes[2, col].stackplot(t, stack, labels=EMOTIONS, colors=plt.get_cmap("tab10").colors[:8], step="mid")
        axes[2, col].set(ylabel="emotion probability", ylim=(0, 1))
        face = df["cam_face_present"].fillna(0).to_numpy()[None, :]
        axes[3, col].imshow(face, aspect="auto", cmap="Greys_r", vmin=0, vmax=1,
                            extent=(-0.5, len(df) - 0.5, 0, 1))
        axes[3, col].set(yticks=[], xlabel="minute of session (black = no face detected)", ylabel="face")
    axes[2, 1].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(FIGURES / "timeline_study_vs_play.png", dpi=170)
    plt.close(fig)


def timeline_compact_figure(minutes):
    """The same content as timeline_figure at full-column-pair width and reduced height
    (8 pt text), for the main text of the report."""
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.titlepad": 3}):
        fig, axes = plt.subplots(4, 2, figsize=(7.16, 3.0), sharex="col",
                                 gridspec_kw={"height_ratios": [1, 1, 1.4, 0.16], "hspace": 0.3, "wspace": 0.2})
        limits = {"key_presses": minutes["key_presses"].max() * 1.05,
                  "ms_speed_p90": minutes["ms_speed_p90"].max() * 1.05}
        for col, (cls, sid) in enumerate(TIMELINE.items()):
            df = minutes[minutes["session_id"] == sid].sort_values("minute").reset_index(drop=True)
            t = np.arange(len(df))
            axes[0, col].bar(t, df["key_presses"], width=1.0, color=COLORS[cls])
            axes[0, col].set(ylim=(0, limits["key_presses"]), title=f"{cls} (session {sid}, {len(df)} min)")
            axes[1, col].plot(t, df["ms_speed_p90"] / 1000, color=COLORS[cls], lw=0.8)
            axes[1, col].set(ylim=(0, limits["ms_speed_p90"] / 1000))
            stack = [df[f"emo_{name}"].fillna(0) for name in EMOTIONS]
            axes[2, col].stackplot(t, stack, labels=EMOTIONS, colors=plt.get_cmap("tab10").colors[:8], step="mid")
            axes[2, col].set(ylim=(0, 1), yticks=[0, 0.5, 1])
            face = df["cam_face_present"].fillna(0).to_numpy()[None, :]
            axes[3, col].imshow(face, aspect="auto", cmap="Greys_r", vmin=0, vmax=1,
                                extent=(-0.5, len(df) - 0.5, 0, 1))
            axes[3, col].set(yticks=[], xlabel="minute of session", xlim=(-0.5, len(df) - 0.5))
        for row, label in enumerate(("keys / min", "speed p90\n(1000 px/s)", "emotion\nprob.")):
            axes[row, 0].set_ylabel(label)
        axes[3, 0].set_ylabel("face", rotation=0, ha="right", va="center")
        for ax in axes.ravel():
            ax.tick_params(length=2.5, pad=2)
        fig.align_ylabels(axes[:3, 0])
        # panel letters at the far left of each row: (a) keyboard, (b) mouse, (c) camera
        fig.subplots_adjust(left=0.13, right=0.995, top=0.94, bottom=0.115)
        for row, letter in enumerate("abc"):
            fig.text(0.004, axes[row, 0].get_position().y1, f"({letter})", ha="left", va="top", fontweight="bold")
        # no legend in the figure: a legend inside panel (c) hides data and one under the figure
        # reads as if it applied to all rows. The report caption gives the colour key instead
        # (tab10 order: neutral, surprise, happy, sad, angry, contempt, disgust, fear).
        fig.savefig(FIGURES / "timeline_compact.png", dpi=300)
        fig.savefig(FIGURES / "timeline_compact.pdf")
        plt.close(fig)


def emotion_figure(conn):
    df = pd.read_sql("SELECT session_id AS s, face_present AS f, " + ", ".join(EMOTIONS)
                     + " FROM camera_obs WHERE session_id BETWEEN 2 AND 7", conn)
    df["cls"] = df["s"].map(SESSIONS)
    df[list(EMOTIONS)] = df[list(EMOTIONS)].apply(pd.to_numeric, errors="coerce")
    faces = df[df["f"] == 1]
    means = faces.groupby("cls")[list(EMOTIONS)].mean()
    sems = faces.groupby("cls")[list(EMOTIONS)].sem()
    top = faces[list(EMOTIONS)].idxmax(axis=1).groupby(faces["cls"]).value_counts(normalize=True).unstack(fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(EMOTIONS))
    for offset, cls in ((-0.2, "study"), (0.2, "play")):
        n = int((faces["cls"] == cls).sum())
        axes[0].bar(x + offset, means.loc[cls], 0.4, yerr=sems.loc[cls], color=COLORS[cls], capsize=2,
                    label=f"{cls} ({n} frames with a face)")
        axes[1].bar(x + offset, top.loc[cls].reindex(EMOTIONS, fill_value=0), 0.4, color=COLORS[cls], label=cls)
    axes[0].set(xticks=x, xticklabels=EMOTIONS, ylabel="mean probability (± s.e.m.)",
                title="Mean emotion probability per frame")
    axes[1].set(xticks=x, xticklabels=EMOTIONS, ylabel="share of frames",
                title="Most likely emotion of each frame")
    absent = 1 - df.groupby("cls")["f"].mean()
    axes[1].text(0.98, 0.95, "frames without a face:\n" + "\n".join(f"{c}: {absent[c]:.1%}" for c in ("study", "play")),
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=8)
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=30)
        ax.legend(fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIGURES / "camera_emotion_statistics.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="原始时间序列的基础可视化（学习对游戏）")
    parser.add_argument("--db", default=str(config.DEFAULT_DB), help="数据库路径")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    conn = sqlite3.connect(args.db)
    keys = pd.read_sql("SELECT session_id AS s, key_id, pressed_elapsed_s AS e, duration_s AS d"
                       " FROM key_events WHERE session_id BETWEEN 2 AND 7", conn)
    keys["cls"] = keys["s"].map(SESSIONS)
    minutes = pd.read_sql("SELECT * FROM features_1min WHERE session_id BETWEEN 2 AND 7", conn)
    timeline_figure(minutes)
    timeline_compact_figure(minutes)
    keyboard_figures(keys)
    interval_figure(keys)
    interval_compact_figure(keys)
    mouse_figure(conn)
    pointer_lock_figure(conn)
    emotion_figure(conn)
    conn.close()
    print("已写入", FIGURES, "：timeline_study_vs_play、keyboard_share_heatmap、keyboard_hold_heatmap、"
          "key_interval_distribution、mouse_speed_acceleration、camera_emotion_statistics")


if __name__ == "__main__":
    main()
