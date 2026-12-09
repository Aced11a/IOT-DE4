"""3-minute high-rate pilot for the sampling-rate argument.

Not part of the system: it records reference signals that are denser than what the
collector stores, so the distortion caused by 10 Hz pointer sampling and by one camera
frame per minute can be measured afterwards. It reuses collector code read-only.

Run from the project root:
    .venv\\Scripts\\python.exe -m validation.sampling_pilot [--duration 180] [--save-frames]
One recording is enough: the question is how much of the signal survives at lower
sampling rates, not how activities differ.
Output: data/validation/pilot_<time>/ (CSV files + meta.json).
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from src.collect import config
from src.collect.label_source import make_dpi_aware, virtual_screen

make_dpi_aware()  # before pynput reads coordinates, as the collector does

import cv2  # noqa: E402
from pynput.mouse import Controller, Listener  # noqa: E402

from src.collect.camera_source import EmotionAnalyzer  # noqa: E402

OUT_ROOT = config.PROJECT_ROOT / "data" / "validation"
CAMERA_DENSE_PERIOD_S = 0.5   # analyse one frame this often while the camera stays open
OPEN_TRIALS = 3               # collector-style open/warm-up/release captures, timed
EMOTIONS = ("angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise")


class Clock:
    def __init__(self):
        self.wall0 = time.time()
        self.tick0 = time.perf_counter_ns()

    def now(self):
        return (time.perf_counter_ns() - self.tick0) / 1e9


def timed_open(index, warmup_s, max_warmup_s, min_brightness):
    """The collector's capture_frame procedure, instrumented: how long the camera is
    open, how many frames are read, and how brightness settles."""
    started = time.perf_counter()
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    opened = time.perf_counter()
    frames, first_bright, frame = 0, None, None
    try:
        if not capture.isOpened():
            return None, {"error": "camera_unavailable"}
        while True:
            ok, image = capture.read()
            if ok:
                frame = image
                frames += 1
                if first_bright is None and image.mean() >= min_brightness:
                    first_bright = time.perf_counter() - opened
            waited = time.perf_counter() - opened
            bright = frame is not None and frame.mean() >= min_brightness
            if waited >= max_warmup_s or (waited >= warmup_s and bright):
                break
    finally:
        capture.release()
    released = time.perf_counter()
    return frame, {"open_call_s": opened - started, "reading_s": waited,
                   "total_open_s": released - started, "frames_read": frames,
                   "first_bright_s": first_bright,
                   "final_brightness": None if frame is None else float(frame.mean())}


def camera_thread(clock, stop, analyzer, out_dir, save_frames, log):
    """Collector-style timed captures first, then one analysed frame every 0.5 s."""
    with open(out_dir / "camera_open.csv", "w", newline="") as f:
        writer = None
        for trial in range(OPEN_TRIALS):
            if stop.is_set():
                return
            at = clock.now()
            frame, info = timed_open(config.CAMERA_INDEX, config.CAMERA_WARMUP_S,
                                     config.CAMERA_MAX_WARMUP_S, config.CAMERA_MIN_BRIGHTNESS)
            row = {"trial": trial, "elapsed_s": at, **info}
            if frame is not None:
                began = time.perf_counter()
                row["face_present"] = analyzer.analyze(frame).get("face_present")
                row["process_ms"] = (time.perf_counter() - began) * 1000
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=["trial", "elapsed_s", "open_call_s", "reading_s",
                                                       "total_open_s", "frames_read", "first_bright_s",
                                                       "final_brightness", "face_present", "process_ms",
                                                       "error"])
                writer.writeheader()
            writer.writerow(row)
            stop.wait(1.0)

    capture = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    fields = ["elapsed_s", "frames_since_last", "brightness", "process_ms", "face_present",
              "face_x", "face_y", "face_w", "face_h", "frame_w", "frame_h", *EMOTIONS]
    try:
        if not capture.isOpened():
            log.append("摄像头无法打开，密集帧未记录")
            return
        with open(out_dir / "camera_frames.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            next_due, read_since, analysed = clock.now(), 0, 0
            while not stop.is_set():
                ok, frame = capture.read()   # keep reading so the analysed frame is fresh
                if not ok:
                    continue
                read_since += 1
                at = clock.now()
                if at < next_due:
                    continue
                next_due += CAMERA_DENSE_PERIOD_S * ((at - next_due) // CAMERA_DENSE_PERIOD_S + 1)
                began = time.perf_counter()
                row = analyzer.analyze(frame)
                row.update(elapsed_s=at, frames_since_last=read_since, brightness=float(frame.mean()),
                           process_ms=(time.perf_counter() - began) * 1000,
                           frame_w=frame.shape[1], frame_h=frame.shape[0])
                writer.writerow(row)
                read_since = 0
                if save_frames:
                    cv2.imwrite(str(out_dir / "frames" / f"{at:08.2f}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, config.CAMERA_JPEG_QUALITY])
                analysed += 1
            log.append(f"密集帧 {analysed} 个")
    finally:
        capture.release()


def poll_thread(clock, stop, rows):
    """Pointer position every 0.1 s, the same loop as the collector's mouse sampler."""
    pointer = Controller()
    period_ns = int(config.MOUSE_PERIOD_S * 1e9)
    next_tick = time.perf_counter_ns()
    while not stop.is_set():
        now = time.perf_counter_ns()
        if now < next_tick:
            stop.wait((next_tick - now) / 1e9)
            continue
        x, y = pointer.position
        rows.append((clock.now(), int(x), int(y)))
        next_tick += ((time.perf_counter_ns() - next_tick) // period_ns + 1) * period_ns


def write_rows(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="采样率验证用的高频试采（不属于主干）")
    parser.add_argument("--note", default="", help="可选：记一句当时在做什么，写入 meta.json")
    parser.add_argument("--duration", type=float, default=180.0, help="秒，默认 180")
    parser.add_argument("--save-frames", action="store_true", help="保存每个分析过的画面（默认不保存）")
    parser.add_argument("--no-camera", action="store_true", help="只记录鼠标")
    args = parser.parse_args()

    out_dir = OUT_ROOT / f"pilot_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    (out_dir / "frames" if args.save_frames else out_dir).mkdir(parents=True, exist_ok=True)
    analyzer = None if args.no_camera else EmotionAnalyzer(config.EMOTION_MODEL)

    clock, stop, log = Clock(), threading.Event(), []
    moves, polls = [], []
    listener = Listener(on_move=lambda x, y: moves.append((clock.now(), int(x), int(y))))
    threads = [threading.Thread(target=poll_thread, args=(clock, stop, polls), daemon=True)]
    if analyzer:
        threads.append(threading.Thread(target=camera_thread, daemon=True,
                                        args=(clock, stop, analyzer, out_dir, args.save_frames, log)))
    listener.start()
    for thread in threads:
        thread.start()
    print(f"试采开始：{args.duration:.0f} 秒，输出 {out_dir}", flush=True)
    print("照常使用电脑即可；按 Ctrl+C 可提前结束。", flush=True)
    try:
        while clock.now() < args.duration:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    stop.set()
    listener.stop()
    for thread in threads:
        thread.join()
    elapsed = clock.now()

    write_rows(out_dir / "mouse_events.csv", ("elapsed_s", "x", "y"), moves)
    write_rows(out_dir / "mouse_poll.csv", ("elapsed_s", "x", "y"), polls)
    meta = {"note": args.note,"started_at": datetime.fromtimestamp(clock.wall0).isoformat(),
            "duration_s": elapsed, "screen": virtual_screen(), "mouse_poll_period_s": config.MOUSE_PERIOD_S,
            "camera_dense_period_s": None if args.no_camera else CAMERA_DENSE_PERIOD_S,
            "camera_open_trials": 0 if args.no_camera else OPEN_TRIALS,
            "emotion_model": config.EMOTION_MODEL, "frames_saved": bool(args.save_frames),
            "move_events": len(moves), "poll_samples": len(polls)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"结束：{elapsed:.1f} 秒；鼠标移动事件 {len(moves)} 个"
          f"（平均 {len(moves) / elapsed:.0f} 个／秒），10 Hz 样本 {len(polls)} 个；" + "；".join(log))


if __name__ == "__main__":
    main()
