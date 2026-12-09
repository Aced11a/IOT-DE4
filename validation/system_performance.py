"""Latency, throughput, storage and resource use of the local pipeline.
Not part of the system. Uses temporary databases only; the real database is opened read-only.

Run from the project root:
    .venv\\Scripts\\python.exe -m validation.system_performance [--collector-seconds 75]
Results are printed and saved to validation/results/system_performance.txt.
The collector test records real keyboard / mouse / camera activity into a temporary
database that is deleted afterwards; pass --collector-seconds 0 to skip it.
"""

import argparse
import contextlib
import ctypes
from ctypes import wintypes
import io
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from src.collect import config
from src.collect.db import SCHEMA, SessionClock, Writer, create_session

RESULTS = Path(__file__).with_name("results")
RAW_TABLES = ("mouse_samples", "key_events", "mouse_events", "camera_obs", "process_obs")
DERIVED_TABLES = ("features_1min", "predictions")


def sample_row(session_id, clock):
    at, elapsed = clock.now()
    return dict(session_id=session_id, sampled_at=at, elapsed_s=elapsed, x=100, y=200,
                distance_px=3.0, speed_px_s=30.0, accel_x_px_s2=1.0, accel_y_px_s2=1.0)


def write_latency(folder, seconds=20.0, rows_per_s=12):
    """Time from handing a row to the writer until another connection can read it."""
    path = folder / "latency.sqlite3"
    clock = SessionClock()
    session_id = create_session(path, clock, "train", 0.1, 60.0, 5.0)
    writer = Writer(path, config.COMMIT_INTERVAL_S)
    writer.start()
    queued, visible, stop = [], {}, threading.Event()

    def watch():
        reader = sqlite3.connect(path)
        seen = 0
        while not stop.is_set() or seen < len(queued):
            count = reader.execute("SELECT COUNT(*) FROM mouse_samples").fetchone()[0]
            now = time.perf_counter()
            for index in range(seen, count):
                visible[index] = now
            seen = count
            time.sleep(0.005)
        reader.close()

    watcher = threading.Thread(target=watch)
    watcher.start()
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        queued.append(time.perf_counter())
        writer.insert("mouse_samples", **sample_row(session_id, clock))
        time.sleep(1 / rows_per_s)
    writer.close()
    stop.set()
    watcher.join()
    return np.array([visible[i] - t for i, t in enumerate(queued) if i in visible]) * 1000


def write_throughput(folder, rows=200_000):
    """Rows per second the single writer thread can store (queue -> committed)."""
    path = folder / "throughput.sqlite3"
    clock = SessionClock()
    session_id = create_session(path, clock, "train", 0.1, 60.0, 5.0)
    writer = Writer(path, config.COMMIT_INTERVAL_S)
    row = sample_row(session_id, clock)
    started = time.perf_counter()
    writer.start()
    for _ in range(rows):
        writer.insert("mouse_samples", **row)
    writer.close()
    return rows / (time.perf_counter() - started)


def storage(folder, db_path):
    """Bytes per row of each table: copy the table alone into an empty database."""
    source = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    hours = source.execute("SELECT SUM(ended_elapsed_s) / 3600 FROM sessions").fetchone()[0]
    rows = []
    for table in RAW_TABLES + DERIVED_TABLES:
        count = source.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        path = folder / f"{table}.sqlite3"
        copy = sqlite3.connect(path)
        if table in RAW_TABLES:
            copy.executescript(SCHEMA)
            empty = None
        copy.execute("ATTACH DATABASE ? AS src", (str(db_path),))  # only read from
        if table in RAW_TABLES:
            copy.commit()
            empty = os.path.getsize(path)
            copy.execute(f"INSERT INTO {table} SELECT * FROM src.{table}")
        else:
            empty = 0
            copy.execute(f"CREATE TABLE {table} AS SELECT * FROM src.{table}")
        copy.commit()
        copy.execute("DETACH DATABASE src")
        copy.execute("VACUUM")
        copy.close()
        size = os.path.getsize(path) - (empty or 0)
        rows.append((table, count, size, size / max(count, 1), count / hours, size / hours))
    source.close()
    return hours, rows


class ProcessCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


def cpu_seconds(handle):
    times = [wintypes.FILETIME() for _ in range(4)]
    ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(handle), *[ctypes.byref(t) for t in times])
    return sum((t.dwHighDateTime << 32 | t.dwLowDateTime) for t in times[2:]) / 1e7  # kernel + user


def working_set_mb(handle):
    counters = ProcessCounters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(handle), ctypes.byref(counters), counters.cb)
    return counters.WorkingSetSize / 2 ** 20, counters.PeakWorkingSetSize / 2 ** 20


def worker_handle(launcher_pid):
    """In a venv on Windows, python.exe is a small launcher that starts the real interpreter
    as a child process; the work happens there. Returns a query handle for that child
    (or for the launcher itself if it has no child)."""
    found = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"(Get-CimInstance Win32_Process -Filter 'ParentProcessId={launcher_pid}').ProcessId"],
        capture_output=True, text=True).stdout.split()
    pid = int(found[0]) if found else launcher_pid
    open_process = ctypes.windll.kernel32.OpenProcess
    open_process.restype = wintypes.HANDLE
    return open_process(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED_INFORMATION | VM_READ


def collector_resources(folder, seconds):
    """Run the real collector on a temporary database and read its CPU time and memory."""
    path = folder / "collector.sqlite3"
    process = subprocess.Popen([sys.executable, "-m", "src.collect.collector", "study", "--db", str(path)],
                               cwd=config.PROJECT_ROOT, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, text=True)
    time.sleep(10)                                   # start-up: model loading, first camera capture
    handle = worker_handle(process.pid)
    cpu0, t0 = cpu_seconds(handle), time.perf_counter()
    memory = []
    while time.perf_counter() - t0 < seconds:
        time.sleep(1)
        memory.append(working_set_mb(handle)[0])
    cpu1, t1 = cpu_seconds(handle), time.perf_counter()
    peak = working_set_mb(handle)[1]
    process.communicate("q\n", timeout=30)
    check = sqlite3.connect(path)
    camera = check.execute(
        "SELECT COUNT(*), AVG(process_ms) FROM camera_obs WHERE process_ms IS NOT NULL").fetchone()
    check.close()
    return {"cpu_percent_of_one_core": (cpu1 - cpu0) / (t1 - t0) * 100, "seconds": t1 - t0,
            "memory_mb_median": float(np.median(memory)), "memory_mb_peak": peak,
            "logical_cores": os.cpu_count(), "camera_analyses": camera[0]}


def model_latency():
    """Time to classify one 15-minute window with the saved model, on the CPU."""
    import torch
    from src.model.evaluate import load_model
    from src.model.train import MODEL_DIR, predict_proba
    path = MODEL_DIR / "mlp_all.pt"
    if not path.exists():
        return None
    model, ckpt = load_model(path)
    x = np.zeros((1, len(ckpt["mean"])), dtype=np.float32)
    predict_proba(model, x)
    started = time.perf_counter()
    for _ in range(1000):
        predict_proba(model, x)
    return ((time.perf_counter() - started), sum(p.numel() for p in model.parameters()),
            torch.get_num_threads(), x.shape[1])


def report(args):
    print("系统性能测量（本机；临时数据库，测量后删除）")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        folder = Path(tmp)
        latency = write_latency(folder)
        print(f"\n[1] 写入延迟：一行记录从交给写入线程到另一个连接能读到（每秒 12 行，共 {len(latency)} 行）："
              f"中位 {np.median(latency):.0f} 毫秒，p95 {np.percentile(latency, 95):.0f} 毫秒，"
              f"最大 {latency.max():.0f} 毫秒（设计：每秒提交一次）")
        rate = write_throughput(folder)
        hours, tables = storage(folder, args.db)
        actual = sum(t[4] for t in tables if t[0] in RAW_TABLES) / 3600
        print(f"\n[2] 写入能力：单个写入线程 {rate:,.0f} 行／秒；实际采集约 {actual:.1f} 行／秒，"
              f"余量约 {rate / actual:,.0f} 倍")
        print(f"\n[3] 存储（{hours:.2f} 小时的真实数据，逐表单独拷贝后测量）：")
        print(f"{'表':<16}{'行数':>9}{'字节/行':>9}{'行/小时':>10}{'KB/小时':>9}")
        for name, count, size, per_row, rows_h, bytes_h in tables:
            print(f"{name:<16}{count:>9,}{per_row:>9.0f}{rows_h:>10,.0f}{bytes_h / 1024:>9.1f}")
        raw_mb_h = sum(t[5] for t in tables if t[0] in RAW_TABLES) / 2 ** 20
        print(f"原始表合计 {raw_mb_h:.2f} MB／小时（{raw_mb_h * 2 ** 20 * 8 / 3600 / 1000:.1f} kbit／秒）；"
              f"按每天 8 小时：一周 {raw_mb_h * 56:.0f} MB，一年 {raw_mb_h * 8 * 365 / 1024:.1f} GB。"
              f"整个数据库文件现为 {os.path.getsize(args.db) / 2 ** 20:.1f} MB（含索引、特征表和旧表）")
        timing = model_latency()
        if timing:
            total, parameters, threads, inputs = timing
            print(f"\n[4] 模型推理（CPU，{threads} 线程）：每个窗口 {total:.3f} 毫秒（1000 次平均，模型输入 {inputs} 维），"
                  f"参数 {parameters:,} 个；窗口每分钟只需算一次")
        if args.collector_seconds > 0:
            usage = collector_resources(folder, args.collector_seconds)
            print(f"\n[5] 采集器资源占用（真实运行 {usage['seconds']:.0f} 秒，含 {usage['camera_analyses']} 次摄像头分析）："
                  f"CPU 平均占一个核的 {usage['cpu_percent_of_one_core']:.1f}%"
                  f"（本机 {usage['logical_cores']} 个逻辑核，即整机的 "
                  f"{usage['cpu_percent_of_one_core'] / usage['logical_cores']:.2f}%）；"
                  f"内存中位 {usage['memory_mb_median']:.0f} MB，峰值 {usage['memory_mb_peak']:.0f} MB")


class Tee(io.TextIOBase):
    def __init__(self, console):
        self.console, self.copy = console, io.StringIO()

    def write(self, text):
        self.console.write(text)
        return self.copy.write(text)

    def flush(self):
        self.console.flush()


def main():
    parser = argparse.ArgumentParser(description="本地流水线的延迟、吞吐、存储和资源占用")
    parser.add_argument("--db", default=str(config.DEFAULT_DB), help="真实数据库（只读）")
    parser.add_argument("--collector-seconds", type=float, default=75.0,
                        help="真实运行采集器的时长；0 表示跳过")
    args = parser.parse_args()
    tee = Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        report(args)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "system_performance.txt").write_text(tee.copy.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
