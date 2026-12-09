"""Keyboard events -> key_events. Ported from test/keyboard/collect_keyboard.py.

Changes from the experiment: perf_counter-based session clock instead of
time.monotonic() (15.6 ms resolution), rows go to the shared writer, and a row
is written once the key is released (unreleased keys are flushed at stop).
"""

from collections import Counter

from pynput.keyboard import Key, KeyCode, Listener


def key_id(key):
    """Identify a key without retaining the character typed by the user."""
    if isinstance(key, Key):
        return key.name
    if isinstance(key, KeyCode) and key.vk is not None:
        return f"vk:{key.vk}"
    return None


class KeyboardRecorder:
    """Pairs press/release per key; auto-repeat presses while held are not new presses."""

    def __init__(self, writer, session_id):
        self.writer = writer
        self.session_id = session_id
        self.held = {}        # key -> (pressed_at, pressed_elapsed_s, interval_s)
        self.last_press = {}  # key -> elapsed_s of the last valid press
        self.counts = Counter()
        self.repeats = Counter()
        self.unmatched_releases = Counter()
        self.skipped = 0

    def process(self, kind, identity, at, elapsed):
        if identity is None:
            self.skipped += 1
            return
        if kind == "press":
            if identity in self.held:
                self.repeats[identity] += 1
                return
            previous = self.last_press.get(identity)
            interval = elapsed - previous if previous is not None else None
            self.held[identity] = (at, elapsed, interval)
            self.last_press[identity] = elapsed
            self.counts[identity] += 1
        else:
            start = self.held.pop(identity, None)
            if start is None:
                self.unmatched_releases[identity] += 1
                return
            self._write(identity, start, at, elapsed - start[1])

    def flush(self):
        """Keys still held at stop are stored with an empty release."""
        for identity, start in list(self.held.items()):
            self._write(identity, start, None, None)
        self.held.clear()

    def _write(self, identity, start, released_at, duration):
        pressed_at, pressed_elapsed, interval = start
        self.writer.insert("key_events", session_id=self.session_id, key_id=identity,
                           pressed_at=pressed_at, pressed_elapsed_s=pressed_elapsed,
                           released_at=released_at, duration_s=duration, interval_s=interval)

    def summary(self):
        return {"有效按下": sum(self.counts.values()), "不同键": len(self.counts),
                "自动重复": sum(self.repeats.values()),
                "无对应按下的松开": sum(self.unmatched_releases.values()),
                "无法标识": self.skipped}


class KeyboardSource:
    def __init__(self, writer, session_id, clock):
        self.clock = clock
        self.recorder = KeyboardRecorder(writer, session_id)
        self.listener = Listener(on_press=lambda key: self._on("press", key),
                                 on_release=lambda key: self._on("release", key))

    def _on(self, kind, key):
        at, elapsed = self.clock.now()
        self.recorder.process(kind, key_id(key), at, elapsed)

    def start(self):
        self.listener.start()

    def stop(self):
        self.listener.stop()
        self.listener.join()
        self.recorder.flush()
