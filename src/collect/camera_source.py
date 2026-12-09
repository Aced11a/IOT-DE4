"""One face detection + HSEmotion emotion analysis per minute -> camera_obs.

During the checking phase the analysed frame is also saved as a JPEG (frame_dir);
pass frame_dir=None to keep only the derived results.
"""

from datetime import datetime
from pathlib import Path
import threading
import time
import urllib.request  # noqa: F401 - hsemotion_onnx uses urllib.request without importing it

import cv2

# HSEmotion class -> camera_obs column (column names kept from the earlier DeepFace schema)
EMOTION_COLUMNS = {"Anger": "angry", "Contempt": "contempt", "Disgust": "disgust",
                   "Fear": "fear", "Happiness": "happy", "Neutral": "neutral",
                   "Sadness": "sad", "Surprise": "surprise"}
FACE_MARGIN = 0.1  # widen the Haar box on each side; HSEmotion was trained on looser crops


class EmotionAnalyzer:
    """OpenCV Haar face detection, then HSEmotion on the largest face."""

    def __init__(self, model_name):
        from hsemotion_onnx.facial_emotions import HSEmotionRecognizer  # loads ONNX model
        self.recognizer = HSEmotionRecognizer(model_name=model_name)
        self.columns = [EMOTION_COLUMNS[self.recognizer.idx_to_class[i]]
                        for i in sorted(self.recognizer.idx_to_class)]
        self.model = f"hsemotion/{model_name}"
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.detector.empty():
            raise RuntimeError("Haar cascade not found")

    def analyze(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                               minSize=(60, 60))
        if len(faces) == 0:
            return {"face_present": 0}
        x, y, w, h = (int(v) for v in max(faces, key=lambda f: f[2] * f[3]))
        m = int(FACE_MARGIN * w)
        x0, y0 = max(0, x - m), max(0, y - m)
        crop = cv2.cvtColor(frame[y0:y + h + m, x0:x + w + m], cv2.COLOR_BGR2RGB)
        _, scores = self.recognizer.predict_emotions(crop, logits=False)
        row = {name: float(p) for name, p in zip(self.columns, scores)}
        row.update(face_present=1, dominant_emotion=max(row, key=row.get),
                   face_x=x, face_y=y, face_w=w, face_h=h)
        return row


def capture_frame(index, warmup_s, max_warmup_s, min_brightness):
    """Open the camera only for this capture, so it is not held between minutes.

    A camera opened after a long idle period can return near-black frames until
    auto exposure settles, so read for warmup_s and longer while still dark."""
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        if not capture.isOpened():
            return None
        frame = None
        started = time.monotonic()
        while True:
            ok, image = capture.read()
            if ok:
                frame = image
            waited = time.monotonic() - started
            bright = frame is not None and frame.mean() >= min_brightness
            if waited >= max_warmup_s or (waited >= warmup_s and bright):
                return frame
    finally:
        capture.release()


class CameraSource:
    def __init__(self, writer, session_id, clock, period_s, index, warmup_s, max_warmup_s,
                 min_brightness, model_name, frame_dir=None, jpeg_quality=85):
        self.writer = writer
        self.session_id = session_id
        self.clock = clock
        self.period_s = period_s
        self.index = index
        self.warmup = (warmup_s, max_warmup_s, min_brightness)
        self.model_name = model_name
        self.frame_dir = Path(frame_dir) if frame_dir else None
        self.jpeg_quality = jpeg_quality
        self.saved_frames = 0
        self.observations = 0
        self.faces = 0
        self.process_ms = []
        self.errors = 0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="camera", daemon=True)

    def _loop(self):
        try:
            analyzer = EmotionAnalyzer(self.model_name)  # slow; keep it off the start-up path
        except Exception as error:  # noqa: BLE001 - report and keep other sources running
            print(f"[摄像头] 表情模型无法加载，摄像头停用: {error}", flush=True)
            return
        next_time = time.monotonic()
        while not self._stop.wait(max(0.0, next_time - time.monotonic())):
            next_time += self.period_s
            self._observe(analyzer)

    def _observe(self, analyzer):
        at, elapsed = self.clock.now()
        row = {"session_id": self.session_id, "observed_at": at, "elapsed_s": elapsed}
        frame = capture_frame(self.index, *self.warmup)
        if frame is None:
            row["error"] = "camera_unavailable"
            self.errors += 1
        else:
            frame_h, frame_w = frame.shape[:2]
            row["brightness"] = float(frame.mean())
            started = time.perf_counter()
            try:
                row.update(analyzer.analyze(frame))
            except Exception as error:  # noqa: BLE001 - one bad frame must not stop collection
                row["error"] = f"analyze_failed: {type(error).__name__}"
                self.errors += 1
            process_ms = (time.perf_counter() - started) * 1000
            row.update(frame_w=frame_w, frame_h=frame_h, process_ms=process_ms,
                       emotion_model=analyzer.model)
            self.process_ms.append(process_ms)
            self.faces += row.get("face_present", 0) or 0
            if self.frame_dir is not None:
                row["frame_path"] = self._save(frame, elapsed, row)
        self.writer.insert("camera_obs", **row)
        self.observations += 1

    def _save(self, frame, elapsed, row):
        """Save the analysed frame; return its path relative to the database folder."""
        stamp = datetime.fromtimestamp(self.clock.wall(elapsed)).strftime("%Y-%m-%d_%H-%M-%S")
        tag = f"face-{row.get('dominant_emotion')}" if row.get("face_present") else "noface"
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        path = self.frame_dir / f"{stamp}_{tag}.jpg"
        if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]):
            return None
        self.saved_frames += 1
        return path.relative_to(self.frame_dir.parent).as_posix()

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join()

    def summary(self):
        times = sorted(self.process_ms)
        return {"摄像头分析次数": self.observations, "检测到人脸": self.faces,
                "保存画面": self.saved_frames, "错误": self.errors,
                "处理耗时中位数_ms": round(times[len(times) // 2]) if times else None}
