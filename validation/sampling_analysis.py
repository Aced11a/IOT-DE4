"""How much information survives lower sampling rates? Analysis of a sampling_pilot recording.
Not part of the system.

Run from the project root:
    .venv\\Scripts\\python.exe -m validation.sampling_analysis [PILOT_DIR]
Default PILOT_DIR: the newest data/validation/pilot_* folder.
Prints the tables, saves them to validation/results/ (a text report and CSV files) and
writes figures to validation/figures/.
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.collect import config  # noqa: E402

FIGURES = Path(__file__).with_name("figures")
RESULTS = Path(__file__).with_name("results")
REF_HZ = 1000                                   # uniform grid for the pointer reference
SPECTRUM_HZ = 100                               # grid for the velocity spectrum (see velocity_spectrum)
MOUSE_RATES = (500, 200, 100, 50, 20, 10, 5, 2, 1)
CAMERA_INTERVALS = (1, 2, 5, 10, 20, 30, 60)    # seconds
EMOTIONS = ("angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise")


# ---------- mouse ----------

def reference_grid(events, duration):
    """Pointer position on a uniform REF_HZ grid: the last reported position holds."""
    t = np.arange(0, duration, 1 / REF_HZ)
    index = np.searchsorted(events["elapsed_s"].to_numpy(), t, side="right") - 1
    valid = index >= 0
    xy = events[["x", "y"]].to_numpy(dtype=float)[np.clip(index, 0, None)]
    return t[valid], xy[valid]


def path_length(xy):
    return float(np.hypot(*np.diff(xy, axis=0).T).sum())


def per_second_speed(t, xy):
    """Mean speed (px/s) in each whole second: path covered by the samples in that second."""
    step = np.hypot(*np.diff(xy, axis=0).T)
    second = t[1:].astype(int)
    return pd.Series(step).groupby(second).sum()


def mouse_table(t, xy, poll):
    true_path = path_length(xy)
    true_speed = per_second_speed(t, xy)
    rows = []
    for rate in MOUSE_RATES:
        k = REF_HZ // rate
        ts, s = t[::k], xy[::k]
        rebuilt = np.column_stack([np.interp(t, ts, s[:, i]) for i in (0, 1)])
        error = np.hypot(*(rebuilt - xy).T)
        speed = per_second_speed(ts, s).reindex(true_speed.index, fill_value=0)
        rows.append({"rate_hz": rate, "samples_per_hour": rate * 3600,
                     "path_retained": path_length(s) / true_path,
                     "speed_corr_1s": float(np.corrcoef(speed, true_speed)[0, 1]),
                     "position_rmse_px": float(np.sqrt((error ** 2).mean())),
                     "position_p99_px": float(np.percentile(error, 99))})
    table = pd.DataFrame(rows)

    # the collector's real 10 Hz stream, recorded at the same time
    pt, pxy = poll["elapsed_s"].to_numpy(), poll[["x", "y"]].to_numpy(dtype=float)
    keep = (pt >= t[0]) & (pt <= t[-1])
    at_poll = xy[np.clip(np.searchsorted(t, pt[keep]), 0, len(t) - 1)]
    mismatch = np.hypot(*(pxy[keep] - at_poll).T)
    actual = {"path_retained": path_length(pxy[keep]) / true_path,
              "interval_ms_median": float(np.median(np.diff(pt)) * 1000),
              "interval_ms_p99": float(np.percentile(np.diff(pt), 99) * 1000),
              "agreement_px_median": float(np.median(mismatch)),
              "agreement_px_p99": float(np.percentile(mismatch, 99))}
    return table, actual, true_path


def velocity_spectrum(xy, segment_s=8.0):
    """Welch power spectrum of the pointer velocity (x and y summed), Hann windows, 50% overlap.

    Velocity is the displacement per 10 ms (SPECTRUM_HZ grid), not per 1 ms: positions are
    whole pixels, so 1 ms differences are mostly 0/1-pixel steps and their spectrum is flat
    quantisation noise up to 500 Hz. The 100 Hz grid keeps 96% of the path length."""
    velocity = np.diff(xy[::REF_HZ // SPECTRUM_HZ], axis=0) * SPECTRUM_HZ
    n = int(segment_s * SPECTRUM_HZ)
    window = np.hanning(n)
    power = np.zeros(n // 2 + 1)
    for start in range(0, len(velocity) - n + 1, n // 2):
        chunk = velocity[start:start + n]
        chunk = (chunk - chunk.mean(axis=0)) * window[:, None]
        power += (np.abs(np.fft.rfft(chunk, axis=0)) ** 2).sum(axis=1)
    freq = np.fft.rfftfreq(n, 1 / SPECTRUM_HZ)
    cumulative = np.cumsum(power) / power.sum()
    return freq, power, cumulative


def energy_frequency(freq, cumulative, share):
    return float(freq[np.searchsorted(cumulative, share)])


# ---------- camera ----------

def camera_tables(frames):
    period = float(frames["elapsed_s"].diff().median())
    face = frames["face_present"].to_numpy(dtype=float)
    area = (frames["face_w"] * frames["face_h"] / (frames["frame_w"] * frames["frame_h"])).to_numpy()
    signals = {"face_present": face, "neutral": frames["neutral"].fillna(0).to_numpy(),
               "surprise": frames["surprise"].fillna(0).to_numpy(), "face_area": area}
    truth = {name: np.nanmean(values) for name, values in signals.items()}
    rows = []
    for interval in CAMERA_INTERVALS:
        k = max(1, round(interval / period))
        row = {"interval_s": interval, "frames_in_3min": len(face) // k}
        for name, values in signals.items():
            estimates = np.array([np.nanmean(values[phase::k]) for phase in range(k)
                                  if not np.isnan(values[phase::k]).all()])
            row[f"{name}_rmse"] = float(np.sqrt(((estimates - truth[name]) ** 2).mean()))
            row[f"{name}_worst"] = float(np.abs(estimates - truth[name]).max())
        rows.append(row)
    errors = pd.DataFrame(rows)

    # absences: runs of consecutive frames without a face
    run_id = (frames["face_present"] != frames["face_present"].shift()).cumsum()
    absent = frames[frames["face_present"] == 0].groupby(run_id)["elapsed_s"].agg(["min", "size"])
    absent["duration_s"] = absent["size"] * period
    detection = pd.DataFrame([{"interval_s": interval,
                               "mean_detect_probability": float(np.minimum(1, absent["duration_s"] / interval).mean()),
                               "longest_detect_probability": float(min(1, absent["duration_s"].max() / interval))}
                              for interval in CAMERA_INTERVALS])
    lags = (1, 2, 4, 6, 10, 20, 40, 60, 120)
    autocorr = pd.DataFrame({"lag_s": [lag * period for lag in lags],
                             **{name: [pd.Series(np.nan_to_num(signals[name])).autocorr(lag) for lag in lags]
                                for name in ("neutral", "surprise", "face_present")}})
    return errors, absent, detection, autocorr, truth, period


# ---------- figures ----------

def figures(table, actual, freq, power, cumulative, cam_errors, autocorr, t, xy, poll, stem):
    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    ax.semilogx(table["rate_hz"], table["path_retained"] * 100, "o-", label="path length")
    ax.semilogx(table["rate_hz"], table["speed_corr_1s"] * 100, "^-", label="1-s speed profile (correlation)")
    ax.plot([10], [actual["path_retained"] * 100], "*", ms=16, color="k", label="collector's real 10 Hz stream")
    ax.axvline(10, color="grey", ls="--", lw=0.8)
    ax.set(xlabel="pointer sampling rate (Hz)", ylabel="retained vs 1 kHz reference (%)",
           title="Pointer: information retained", ylim=(0, 105))
    ax.legend(fontsize=8)
    ax2 = ax.twinx()
    ax2.loglog(table["rate_hz"], table["samples_per_hour"], ":", color="tab:red")
    ax2.set_ylabel("rows per hour (dotted)", color="tab:red")

    ax = axes[1]
    ax.semilogx(freq[1:], cumulative[1:] * 100)
    for share in (0.90, 0.95, 0.99):
        f = energy_frequency(freq, cumulative, share)
        ax.axvline(f, ls=":", color="grey")
        ax.text(f, share * 100 - 12, f"{share:.0%}\n{f:.1f} Hz", fontsize=8, ha="center")
    ax.axvline(5, color="k", ls="--", lw=0.8)
    ax.text(5, 5, "Nyquist of 10 Hz", fontsize=8, rotation=90, va="bottom", ha="right")
    ax.set(xlabel="frequency (Hz)", ylabel="cumulative velocity power (%)",
           title="Pointer velocity spectrum (100 Hz grid)", xlim=(0.125, 50))

    ax = axes[2]
    for name, label in (("face_present", "face present"), ("neutral", "neutral prob."),
                        ("surprise", "surprise prob.")):
        ax.plot(cam_errors["interval_s"], cam_errors[f"{name}_rmse"], "o-", label=label)
    ax.axvline(60, color="grey", ls="--", lw=0.8)
    ax.set(xlabel="camera sampling interval (s)", ylabel="RMSE of the 3-min mean (all phases)",
           title="Camera: error of the window mean", xscale="log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{stem}_summary.png", dpi=150)
    plt.close(fig)

    # the left panel alone, at single-column size with 10 pt text (for the report)
    with plt.rc_context({"font.size": 10}):
        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        ax.semilogx(table["rate_hz"], table["path_retained"] * 100, "o-", ms=4, label="x: path length (px)")
        ax.semilogx(table["rate_hz"], table["speed_corr_1s"] * 100, "^-", ms=4, label="v: speed (px/s)")
        ax.axvline(10, color="k", ls="--", lw=1)
        ax.set(xlabel="sampling rate (Hz)", ylabel="retained (%)", ylim=(0, 105))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=10, loc="lower right")
        fig.tight_layout(pad=0.3)
        fig.savefig(FIGURES / f"{stem}_pointer_retained.png", dpi=300)
        plt.close(fig)

    # the middle panel alone, same size: cumulative velocity power, Nyquist of 10 Hz and the 99% frequency
    with plt.rc_context({"font.size": 10}):
        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        at_nyquist = cumulative[np.searchsorted(freq, 5)] * 100
        f99 = energy_frequency(freq, cumulative, 0.99)
        ax.axvspan(0.125, 5, color="tab:blue", alpha=0.08)
        ax.semilogx(freq[1:], cumulative[1:] * 100, lw=1.8)
        ax.axvline(5, color="k", ls="--", lw=1)
        ax.plot([5], [at_nyquist], "o", color="k", ms=5)
        ax.text(0.15, 84, f"{at_nyquist:.0f}% of power\nbelow 5 Hz", ha="left", va="center")
        ax.axvline(f99, color="grey", ls=":", lw=1.2)
        ax.text(f99 * 1.15, 50, f"99%\n{f99:.1f} Hz", ha="left", va="center")
        ax.set(xlabel="frequency (Hz)", ylabel="cumulative velocity power (%)",
               xlim=(0.125, 50), ylim=(0, 105))
        ax.set_xticks([1, 10], labels=["1", "10"])
        ax.grid(alpha=0.3)
        fig.tight_layout(pad=0.3)
        fig.savefig(FIGURES / f"{stem}_pointer_spectrum.png", dpi=300)
        plt.close(fig)

    # the right panel alone, same size: error of the 3-minute mean against the camera sampling interval
    with plt.rc_context({"font.size": 10}):
        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        for (name, label), marker in zip((("face_present", "face present"), ("neutral", "neutral prob."),
                                          ("surprise", "surprise prob.")), "o^s"):
            ax.plot(cam_errors["interval_s"], cam_errors[f"{name}_rmse"], marker + "-", ms=4, label=label)
        ax.axvline(60, color="k", ls="--", lw=1)
        ax.set(xlabel="camera sampling interval (s)", ylabel="RMSE of the 3-min mean", xscale="log",
               ylim=(0, None))
        ax.set_xticks([1, 2, 5, 10, 20, 30, 60], labels=["1", "2", "5", "10", "20", "30", "60"])
        ax.minorticks_off()
        ax.grid(alpha=0.3)
        ax.legend(fontsize=10, loc="upper left")
        fig.tight_layout(pad=0.3)
        fig.savefig(FIGURES / f"{stem}_camera_error.png", dpi=300)
        plt.close(fig)

    # a 4-second excerpt of the busiest part: reference vs 10 Hz
    speed = per_second_speed(t, xy)
    start = float(speed.rolling(4).sum().idxmax() - 3)
    sel = (t >= start) & (t < start + 4)
    pt = poll["elapsed_s"].to_numpy()
    psel = (pt >= start) & (pt < start + 4)

    # the four report panels as a full-width 2 x 2 grid (8 pt text): replaces the three
    # single-column figures and the appendix excerpt in the report
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.titlepad": 3}):
        fig, grid = plt.subplots(2, 2, figsize=(7.16, 3.5))
        axes = grid.ravel()
        ax = axes[0]
        ax.semilogx(table["rate_hz"], table["path_retained"] * 100, "o-", ms=3, lw=1.2, label="path (x)")
        ax.semilogx(table["rate_hz"], table["speed_corr_1s"] * 100, "^-", ms=3, lw=1.2, label="speed (v)")
        ax.axvline(10, color="k", ls="--", lw=0.8)
        ax.set(xlabel="sampling rate (Hz)", ylabel="retained (%)", ylim=(0, 105))
        ax.set_xticks([1, 10, 100], labels=["1", "10", "100"])
        ax.legend(fontsize=7, loc="lower right", handlelength=1.2, handletextpad=0.4, borderpad=0.3)
        ax = axes[1]
        ax.axvspan(0.125, 5, color="tab:blue", alpha=0.08)
        ax.semilogx(freq[1:], cumulative[1:] * 100, lw=1.4)
        ax.axvline(5, color="k", ls="--", lw=0.8)
        ax.plot([5], [at_nyquist], "o", color="k", ms=3.5)
        ax.text(0.15, 80, f"{at_nyquist:.0f}% below\n5 Hz", ha="left", va="center", fontsize=7)
        ax.axvline(f99, color="grey", ls=":", lw=1)
        ax.text(f99 * 1.15, 45, f"99% below\n{f99:.1f} Hz", ha="left", va="center", fontsize=7)
        ax.set(xlabel="frequency (Hz)", ylabel="cumulative power (%)", xlim=(0.125, 50), ylim=(0, 105))
        ax.set_xticks([1, 10], labels=["1", "10"])
        ax = axes[2]
        ax.plot(t[sel] - start, xy[sel, 0] / 1000, lw=0.8, label="1 kHz")
        ax.plot(pt[psel] - start, poll["x"].to_numpy()[psel] / 1000, "o-", ms=2, lw=0.8, label="10 Hz")
        ax.set(xlabel="time (s)", ylabel="pointer x (1000 px)", xlim=(0, 4))
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)                    # head-room for the legend
        ax.legend(fontsize=7, loc="upper left", ncol=2, handlelength=1.5, columnspacing=1, borderpad=0.3)
        ax = axes[3]
        for (name, label), marker in zip((("face_present", "face present"), ("neutral", "neutral"),
                                          ("surprise", "surprise")), "o^s"):
            ax.plot(cam_errors["interval_s"], cam_errors[f"{name}_rmse"], marker + "-", ms=3, lw=1.2, label=label)
        ax.axvline(60, color="k", ls="--", lw=0.8)
        ax.set(xlabel="camera interval (s)", ylabel="RMSE of 3-min mean", xscale="log", ylim=(0, None))
        ax.set_xticks([1, 2, 5, 10, 20, 30, 60], labels=["1", "2", "5", "10", "20", "30", "60"])
        ax.minorticks_off()
        ax.legend(fontsize=7, loc="upper left", handlelength=1.0, handletextpad=0.4, borderpad=0.3)
        for ax, letter in zip(axes, "abcd"):
            ax.set_title(f"({letter})", loc="left", fontweight="bold")
            ax.grid(alpha=0.3)
            ax.tick_params(length=2.5, pad=2)
        fig.align_ylabels(grid[:, 0])
        fig.align_ylabels(grid[:, 1])
        fig.tight_layout(pad=0.3, w_pad=1.5, h_pad=0.8)
        fig.savefig(FIGURES / f"{stem}_row.png", dpi=300)
        fig.savefig(FIGURES / f"{stem}_row.pdf")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(t[sel] - start, xy[sel, 0], lw=0.8, label="reference (move events, ~1 kHz)")
    ax.plot(pt[psel] - start, poll["x"].to_numpy()[psel], "o-", ms=3, lw=0.8, label="collector 10 Hz")
    ax.set(xlabel="time (s)", ylabel="pointer x (px)", title="Fastest 4 seconds of the recording")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{stem}_pointer_excerpt.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for name in ("neutral", "surprise", "face_present"):
        ax.plot(autocorr["lag_s"], autocorr[name], "o-", label=name)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set(xlabel="lag (s)", ylabel="autocorrelation", xscale="log",
           title="Camera signals: how fast they decorrelate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{stem}_camera_autocorr.png", dpi=150)
    plt.close(fig)


class Tee(io.TextIOBase):
    """Write to the console and keep a copy for the saved report."""

    def __init__(self, console):
        self.console, self.copy = console, io.StringIO()

    def write(self, text):
        self.console.write(text)
        return self.copy.write(text)

    def flush(self):
        self.console.flush()


def main():
    tee = Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        stem = analyse()
    (RESULTS / f"{stem}_report.txt").write_text(tee.copy.getvalue(), encoding="utf-8")


def analyse():
    parser = argparse.ArgumentParser(description="采样率失真分析（试采数据）")
    parser.add_argument("pilot", nargs="?", help="试采目录；默认取最新的 data/validation/pilot_*")
    args = parser.parse_args()
    root = config.PROJECT_ROOT / "data" / "validation"
    pilot = Path(args.pilot) if args.pilot else sorted(root.glob("pilot_*"))[-1]
    meta = json.loads((pilot / "meta.json").read_text(encoding="utf-8"))
    events = pd.read_csv(pilot / "mouse_events.csv")
    poll = pd.read_csv(pilot / "mouse_poll.csv")
    frames = pd.read_csv(pilot / "camera_frames.csv")
    opens = pd.read_csv(pilot / "camera_open.csv")
    fmt = lambda v: f"{v:.3f}"  # noqa: E731

    print(f"试采 {pilot.name}：{meta['duration_s']:.1f} 秒，移动事件 {len(events)} 个，"
          f"10 Hz 样本 {len(poll)} 个，摄像头密集帧 {len(frames)} 个")
    gaps = events["elapsed_s"].diff().dropna()
    moving = gaps[gaps < 0.05]
    print(f"\n[鼠标] 移动时事件间隔中位 {moving.median() * 1000:.2f} 毫秒（约 {1 / moving.median():.0f} Hz）；"
          f"有移动的秒数 {events['elapsed_s'].astype(int).nunique()}／{int(meta['duration_s'])}")
    t, xy = reference_grid(events, meta["duration_s"])
    table, actual, true_path = mouse_table(t, xy, poll)
    print(f"参照路径总长 {true_path:,.0f} px")
    print(table.to_string(index=False, float_format=fmt))
    print(f"采集器实际的 10 Hz：路径保留 {actual['path_retained']:.1%}；间隔中位 "
          f"{actual['interval_ms_median']:.1f} 毫秒、p99 {actual['interval_ms_p99']:.1f} 毫秒；"
          f"与参照位置相差中位 {actual['agreement_px_median']:.1f} px、p99 {actual['agreement_px_p99']:.0f} px")
    freq, power, cumulative = velocity_spectrum(xy)
    print("速度功率谱累计能量：" + "，".join(
        f"{share:.0%} 在 {energy_frequency(freq, cumulative, share):.1f} Hz 以下" for share in (0.5, 0.9, 0.95, 0.99))
          + f"；5 Hz 以下占 {cumulative[np.searchsorted(freq, 5)]:.1%}")

    print(f"\n[摄像头] 按主干方式取帧 {len(opens)} 次：打开共 "
          f"{opens['total_open_s'].min():.2f}–{opens['total_open_s'].max():.2f} 秒，读取 "
          f"{opens['frames_read'].min()}–{opens['frames_read'].max()} 帧，"
          f"亮度达标用时 {opens['first_bright_s'].min():.2f}–{opens['first_bright_s'].max():.2f} 秒")
    errors, absent, detection, autocorr, truth, period = camera_tables(frames)
    print(f"密集参照：每 {period:.2f} 秒 1 帧；推理中位 {frames['process_ms'].median():.1f} 毫秒；"
          f"3 分钟均值：人脸在场 {truth['face_present']:.3f}，neutral {truth['neutral']:.3f}，"
          f"surprise {truth['surprise']:.3f}")
    print("不同采样间隔估计 3 分钟均值的误差（遍历所有起始相位）：")
    print(errors.to_string(index=False, float_format=fmt))
    print(f"无人脸的连续段 {len(absent)} 段，时长中位 {absent['duration_s'].median():.1f} 秒、"
          f"最长 {absent['duration_s'].max():.1f} 秒；至少被采到一次的概率：")
    print(detection.to_string(index=False, float_format=fmt))
    print("自相关：")
    print(autocorr.to_string(index=False, float_format=fmt))

    figures(table, actual, freq, power, cumulative, errors, autocorr, t, xy, poll, pilot.name)
    RESULTS.mkdir(exist_ok=True)
    stem = pilot.name
    table.to_csv(RESULTS / f"{stem}_mouse_rates.csv", index=False)
    pd.DataFrame([actual]).to_csv(RESULTS / f"{stem}_mouse_collector_10hz.csv", index=False)
    pd.DataFrame({"frequency_hz": freq, "power": power, "cumulative": cumulative}).to_csv(
        RESULTS / f"{stem}_mouse_velocity_spectrum.csv", index=False)
    opens.to_csv(RESULTS / f"{stem}_camera_open.csv", index=False)
    errors.to_csv(RESULTS / f"{stem}_camera_intervals.csv", index=False)
    detection.to_csv(RESULTS / f"{stem}_camera_absence_detection.csv", index=False)
    autocorr.to_csv(RESULTS / f"{stem}_camera_autocorr.csv", index=False)
    print(f"\n图已写入 {FIGURES}；表格和本报告已写入 {RESULTS}")
    return stem


if __name__ == "__main__":
    main()
