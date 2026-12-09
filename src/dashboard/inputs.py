"""Live keyboard and mouse view for the Sense page: display only.

The dashboard listens to the keyboard and the mouse itself and pushes what it sees to the
page, so a key lights up when it goes down instead of after the collector has stored it.
Nothing here is saved or written to a database, and the features and the model never see
it: they keep using what the collector stores. It listens only while the collector is
collecting and a page is showing the keyboard or the mouse on the Sense page.
Keys are named with the collector's key_id, which does not keep the character typed.
"""

from collections import deque
from contextlib import closing
import threading
import time

from pynput import keyboard, mouse

from src.collect.keyboard_source import key_id
from . import store

MOUSE_HZ = 60
STILL_EVERY_S = 0.1     # a sample is still sent this often while the pointer does not move
IDLE_AFTER_S = 3.0      # no page asked for this long: stop listening
CHECK_EVERY_S = 0.5     # how often "is the collector collecting?" is read from the live database
KEEP = 2000             # newest items kept for the pages that are connected


class InputPreview(threading.Thread):
    def __init__(self, live_db):
        super().__init__(name="input-preview", daemon=True)
        self.live_db = live_db
        self.changed = threading.Condition()
        self.items = deque(maxlen=KEEP)   # (seq, item); item["k"]: d/u key, m mouse, c click, s scroll
        self.seq = 0
        self.held = set()
        self.state, self.reason = "off", "no viewer"
        self.last_request = 0.0
        self.listeners = []
        self.pointer = None
        self.halted = threading.Event()

    # ------------------------------------------------------------------ for the request handlers
    def wait(self, after, timeout=1.0):
        """Items newer than `after`, waiting up to `timeout` for one. Also tells the thread
        that a page is watching."""
        self.last_request = time.monotonic()
        with self.changed:
            if self.seq <= after:
                self.changed.wait(timeout)
            items = [item for seq, item in self.items if seq > after]
            return {"seq": self.seq, "state": self.state, "reason": self.reason,
                    "held": sorted(self.held), "items": items}

    # ------------------------------------------------------------------ listeners
    def _push(self, item=None, **state):
        with self.changed:
            if item is not None:
                self.seq += 1
                self.items.append((self.seq, item))
            for name, value in state.items():
                setattr(self, name, value)
            self.changed.notify_all()

    def _key(self, kind, key):
        identity = key_id(key)
        if identity is None:
            return
        with self.changed:
            if kind == "d" and identity in self.held:
                return  # auto-repeat while held
            (self.held.add if kind == "d" else self.held.discard)(identity)
        self._push({"k": kind, "id": identity})

    def _click(self, _x, _y, button, pressed):
        if pressed:
            self._push({"k": "c", "button": button.name})

    def _listen(self):
        self.pointer = mouse.Controller()
        self.listeners = [
            keyboard.Listener(on_press=lambda key: self._key("d", key),
                              on_release=lambda key: self._key("u", key)),
            mouse.Listener(on_click=self._click, on_scroll=lambda *_: self._push({"k": "s"})),
        ]
        for listener in self.listeners:
            listener.start()
        self._push(state="live", reason="")

    def _release(self, state, reason):
        for listener in self.listeners:
            listener.stop()
        self.listeners = []
        with self.changed:
            self.held.clear()
        if (state, reason) != (self.state, self.reason):
            self._push(state=state, reason=reason)

    def _allowed(self):
        if time.monotonic() - self.last_request > IDLE_AFTER_S:
            return "off", "no viewer"
        with closing(store.connect_ro(self.live_db)) as conn:
            session = store.latest_session(conn)
        if session is None or not session["collecting"]:
            return "off", "collector not running"
        return "live", ""

    # ------------------------------------------------------------------ thread
    def run(self):
        checked, previous, sent = 0.0, None, 0.0
        while not self.halted.is_set():
            now = time.monotonic()
            try:
                if now - checked >= CHECK_EVERY_S:
                    checked = now
                    state, reason = self._allowed()
                    if state == "live" and not self.listeners:
                        self._listen()
                        previous = None
                    elif state != "live":
                        self._release(state, reason)
                if self.listeners:
                    x, y = self.pointer.position
                    moved = previous is None or (x, y) != previous[:2]
                    if moved or now - sent >= STILL_EVERY_S:
                        speed = 0.0
                        if previous is not None and now > previous[2]:
                            speed = ((x - previous[0]) ** 2 + (y - previous[1]) ** 2) ** 0.5 / (now - previous[2])
                        self._push({"k": "m", "x": int(x), "y": int(y), "v": round(speed)})
                        sent = now
                    previous = (x, y, now)
            except Exception as error:  # noqa: BLE001 - the view must never take the server down
                self._release("error", f"{type(error).__name__}: {error}")
                self.halted.wait(1.0)
            self.halted.wait(1 / MOUSE_HZ if self.listeners else 0.2)
        self._release("off", "server stopped")

    def stop(self):
        self.halted.set()
