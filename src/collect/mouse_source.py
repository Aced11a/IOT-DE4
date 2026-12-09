"""Mouse position samples and click/scroll events. Ported from test/mouse/collect_mouse.py.

Changes from the experiment: runs as a thread, rows go to the shared writer,
and a release row carries the click duration instead of a press row ID.
"""

from collections import Counter
import threading
import time

from pynput.mouse import Controller, Listener


class MotionRecorder:
    """Speed and acceleration from consecutive measured samples; no synthetic points."""

    def __init__(self, writer, session_id, max_gap_s):
        self.writer = writer
        self.session_id = session_id
        self.max_gap_s = max_gap_s
        self.previous = None           # (x, y, elapsed_s)
        self.previous_velocity = None
        self.samples = 0
        self.invalid_gaps = 0

    def record(self, x, y, at, elapsed):
        distance = speed = ax = ay = velocity = None
        if self.previous is not None:
            px, py, pt = self.previous
            dt = elapsed - pt
            distance = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
            if 0 < dt <= self.max_gap_s:
                velocity = ((x - px) / dt, (y - py) / dt)
                speed = distance / dt
                if self.previous_velocity is not None:
                    ax = (velocity[0] - self.previous_velocity[0]) / dt
                    ay = (velocity[1] - self.previous_velocity[1]) / dt
            else:
                self.invalid_gaps += 1
        self.previous = (x, y, elapsed)
        self.previous_velocity = velocity
        self.writer.insert("mouse_samples", session_id=self.session_id, sampled_at=at,
                           elapsed_s=elapsed, x=x, y=y, distance_px=distance, speed_px_s=speed,
                           accel_x_px_s2=ax, accel_y_px_s2=ay)
        self.samples += 1


class ClickRecorder:
    """Every press, release and scroll is stored; a matched release carries its duration."""

    def __init__(self, writer, session_id):
        self.writer = writer
        self.session_id = session_id
        self.held = {}  # button -> press elapsed_s
        self.counts = Counter()
        self.unmatched_releases = 0

    def process(self, kind, x, y, at, elapsed, button=None, dx=None, dy=None):
        duration = None
        if kind == "press":
            self.held.setdefault(button, elapsed)
        elif kind == "release":
            start = self.held.pop(button, None)
            if start is None or elapsed < start:
                self.unmatched_releases += 1
            else:
                duration = elapsed - start
        self.writer.insert("mouse_events", session_id=self.session_id, kind=kind, occurred_at=at,
                           elapsed_s=elapsed, x=x, y=y, button=button, scroll_dx=dx, scroll_dy=dy,
                           duration_s=duration)
        self.counts[kind if kind != "press" else f"press:{button}"] += 1


class MouseSource:
    def __init__(self, writer, session_id, clock, period_s, max_gap_s):
        self.clock = clock
        self.period_ns = int(period_s * 1e9)
        self.motion = MotionRecorder(writer, session_id, max_gap_s)
        self.clicks = ClickRecorder(writer, session_id)
        self.pointer = Controller()
        self.listener = Listener(on_click=self._on_click, on_scroll=self._on_scroll)
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._sample_loop, name="mouse-sampler", daemon=True)

    def _on_click(self, x, y, button, pressed):
        at, elapsed = self.clock.now()
        self.clicks.process("press" if pressed else "release", x, y, at, elapsed, button=button.name)

    def _on_scroll(self, x, y, dx, dy):
        at, elapsed = self.clock.now()
        self.clicks.process("scroll", x, y, at, elapsed, dx=dx, dy=dy)

    def _sample_loop(self):
        next_tick = time.perf_counter_ns()
        while not self._stop.is_set():
            now = time.perf_counter_ns()
            if now < next_tick:
                self._stop.wait((next_tick - now) / 1e9)
                continue
            x, y = self.pointer.position
            at, elapsed = self.clock.now()
            self.motion.record(int(x), int(y), at, elapsed)
            # Skip missed ticks instead of back-filling them.
            next_tick += ((time.perf_counter_ns() - next_tick) // self.period_ns + 1) * self.period_ns

    def start(self):
        self.listener.start()
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join()
        self.listener.stop()
        self.listener.join()

    def summary(self):
        return {"位置样本": self.motion.samples, "采样间隔异常": self.motion.invalid_gaps,
                **dict(self.clicks.counts), "无对应按下的松开": self.clicks.unmatched_releases}
