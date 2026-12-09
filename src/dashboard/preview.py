"""Live camera preview for the Sense page: display only.

A few frames per second with the same face detection and emotion model as the collector.
Nothing is saved and nothing is written to a database; the model keeps using the one frame
per minute that the collector stores. The camera is opened only while a page is showing the
Sense view and the collector is running, and it is released around the moment the collector
takes its own frame (DirectShow gives the camera to one program at a time).
"""

from contextlib import closing
import threading
import time

import cv2

from src.collect import config
from src.collect.camera_source import EmotionAnalyzer
from . import store

FPS = 5
IDLE_AFTER_S = 3.0      # no page asked for the preview for this long: release the camera
YIELD_BEFORE_S = 3.0    # release this long before the collector's next frame is due
YIELD_MAX_S = 8.0       # ...and wait at most this long after it was due
JPEG_WIDTH = 480
JPEG_QUALITY = 70


def plan(conn, now=None):
    """(state, reason): may the preview hold the camera right now?"""
    session = store.latest_session(conn)
    if session is None or not session["collecting"]:
        return "off", "collector not running"
    period = session["camera_period_s"]
    if not period:
        return "live", ""  # collector started with --no-camera: nothing to give way to
    last = store.latest_camera(conn, session["id"])
    if last is None:
        return "wait", "waiting for the collector's first frame"
    since_last = (session["now_elapsed"] if now is None else now) - last["elapsed_s"]
    missed = int(since_last // period)          # frames that were due but are not stored yet
    overdue = since_last - missed * period      # time since the latest due moment
    until_next = period - overdue
    if until_next < YIELD_BEFORE_S or (missed >= 1 and overdue < YIELD_MAX_S):
        return "paused", "paused for the collector's frame"
    return "live", ""


class Preview(threading.Thread):
    def __init__(self, live_db):
        super().__init__(name="camera-preview", daemon=True)
        self.live_db = live_db
        self.lock = threading.Lock()
        self.info = {"state": "off", "reason": "no viewer", "seq": 0}
        self.jpeg = None
        self.last_request = 0.0
        self.analyzer = None
        self.capture = None
        self._halt = threading.Event()

    # ------------------------------------------------------------------ for the request handlers
    def snapshot(self):
        """Latest result; also tells the thread that a page is watching."""
        self.last_request = time.monotonic()
        with self.lock:
            return dict(self.info)

    def image(self):
        with self.lock:
            return self.jpeg

    # ------------------------------------------------------------------ thread
    def _set(self, state, reason):
        with self.lock:
            self.info.update(state=state, reason=reason)

    def _release(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def _allowed(self):
        if time.monotonic() - self.last_request > IDLE_AFTER_S:
            return "off", "no viewer"
        with closing(store.connect_ro(self.live_db)) as conn:
            return plan(conn)

    def _frame(self):
        if self.analyzer is None:
            self.analyzer = EmotionAnalyzer(config.EMOTION_MODEL)  # before the camera is opened
            return
        if self.capture is None:
            self.capture = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
            if not self.capture.isOpened():
                self._release()
                self._set("error", "camera unavailable")
                self._halt.wait(1.0)
                return
        ok, frame = self.capture.read()
        if not ok:
            self._release()
            self._halt.wait(0.5)
            return
        started = time.perf_counter()
        row = self.analyzer.analyze(frame)
        process_ms = (time.perf_counter() - started) * 1000
        height, width = frame.shape[:2]
        small = cv2.resize(frame, (JPEG_WIDTH, round(height * JPEG_WIDTH / width)))
        ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        with self.lock:
            self.jpeg = jpeg.tobytes() if ok else self.jpeg
            self.info = dict(row, state="live", reason="", seq=self.info["seq"] + 1, frame_w=width,
                             frame_h=height, process_ms=round(process_ms, 1), fps=FPS,
                             at=time.strftime("%H:%M:%S"))

    def run(self):
        while not self._halt.is_set():
            started = time.monotonic()
            try:
                state, reason = self._allowed()
                if state == "live":
                    self._frame()
                else:
                    self._release()
                    self._set(state, reason)
            except Exception as error:  # noqa: BLE001 - the preview must never take the server down
                self._release()
                self._set("error", f"{type(error).__name__}: {error}")
                self._halt.wait(1.0)
            self._halt.wait(max(0.02, 1 / FPS - (time.monotonic() - started)))
        self._release()

    def stop(self):
        self._halt.set()
