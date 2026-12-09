"""Unified collector: keyboard, mouse, camera and labels into one SQLite database.

Run from the project root:
    .venv\\Scripts\\python.exe -m src.collect.collector study            # training phase
    .venv\\Scripts\\python.exe -m src.collect.collector --phase formal   # formal phase
While running, type study / play / other / away + Enter to switch the manual
label (training phase), or q + Enter (or Ctrl+C) to stop.
"""

import argparse
import os
from pathlib import Path

from . import config
from .label_source import make_dpi_aware

# Must happen before pynput and screen capture read any coordinates.
make_dpi_aware()

from .camera_source import CameraSource  # noqa: E402
from .db import SessionClock, Writer, create_session  # noqa: E402
from .keyboard_source import KeyboardSource  # noqa: E402
from .label_source import ManualLabels, ProcessSource, virtual_screen  # noqa: E402
from .mouse_source import MouseSource  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="统一采集器：键盘、鼠标、摄像头与标签")
    parser.add_argument("label", nargs="?", choices=config.LABELS,
                        help="训练阶段必填：当前人工声明的活动")
    parser.add_argument("--phase", choices=config.PHASES, default="train",
                        help="train：人工声明 + 前台进程；formal：只记录前台进程")
    parser.add_argument("--db", type=Path, default=config.DEFAULT_DB, help="数据库路径")
    parser.add_argument("--no-camera", action="store_true", help="不启动摄像头（调试用）")
    args = parser.parse_args()
    if args.phase == "train" and args.label is None:
        parser.error("训练阶段需要指定当前活动，例如：study")
    if args.phase == "formal" and args.label is not None:
        parser.error("正式阶段不使用人工标签")
    return args


def main():
    args = parse_args()
    db_path = args.db.resolve()
    clock = SessionClock()
    camera_period = None if args.no_camera else config.CAMERA_PERIOD_S
    session_id = create_session(db_path, clock, args.phase, config.MOUSE_PERIOD_S,
                                camera_period, config.PROCESS_PERIOD_S, virtual_screen())
    writer = Writer(db_path, config.COMMIT_INTERVAL_S)
    writer.start()

    manual = ManualLabels(writer, session_id, clock)
    if args.label:
        manual.set(args.label)
    keyboard = KeyboardSource(writer, session_id, clock)
    mouse = MouseSource(writer, session_id, clock, config.MOUSE_PERIOD_S, config.MOUSE_MAX_GAP_S)
    process = ProcessSource(writer, session_id, clock, manual, config)
    camera = None if args.no_camera else CameraSource(
        writer, session_id, clock, config.CAMERA_PERIOD_S, config.CAMERA_INDEX,
        config.CAMERA_WARMUP_S, config.CAMERA_MAX_WARMUP_S, config.CAMERA_MIN_BRIGHTNESS,
        config.EMOTION_MODEL,
        frame_dir=db_path.parent / "faces" if config.CAMERA_SAVE_FRAMES else None,
        jpeg_quality=config.CAMERA_JPEG_QUALITY)
    sources = [s for s in (keyboard, mouse, process, camera) if s is not None]
    for source in sources:
        source.start()

    print(f"数据库: {db_path}（会话 {session_id}，阶段 {args.phase}）", flush=True)
    if args.phase == "train":
        print(f"当前活动: {args.label}。输入 {' / '.join(config.LABELS)} 并回车切换；"
              "输入 q 回车或按 Ctrl+C 结束。", flush=True)
    else:
        print("输入 q 回车或按 Ctrl+C 结束。", flush=True)

    try:
        while True:
            text = input().strip().lower()
            if text in ("q", "quit", "exit"):
                break
            if args.phase == "train" and text in config.LABELS:
                if manual.set(text):
                    print(f"已切换为 {text}", flush=True)
            elif text:
                print(f"无法识别：{text}", flush=True)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        print("正在停止……", flush=True)
        for source in reversed(sources):
            source.stop()
        manual.close()
        at, elapsed = clock.now()
        writer.execute("UPDATE sessions SET ended_at = ?, ended_elapsed_s = ? WHERE id = ?",
                       (at, elapsed, session_id))
        writer.close()

    print(f"\n会话 {session_id} 结束，时长 {elapsed / 60:.1f} 分钟")
    print("键盘:", keyboard.recorder.summary())
    print("鼠标:", mouse.summary())
    print("前台进程:", process.summary())
    if camera:
        print("摄像头:", camera.summary())
    print("写入行数:", dict(writer.counts))
    print(f"数据库大小: {os.path.getsize(db_path) / 1024:.0f} KB"
          f"（另有 WAL 文件时以合并后为准）")
    if writer.error:
        print(f"注意：本次有写入失败，最后一次错误: {writer.error}")


if __name__ == "__main__":
    main()
