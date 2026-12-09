"""Collector settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "data" / "iot.sqlite3"

LABELS = ("study", "play", "other", "away")
PHASES = ("train", "formal")

MOUSE_PERIOD_S = 0.1          # 10 Hz pointer position sampling
MOUSE_MAX_GAP_S = 0.3         # larger gaps break speed/acceleration estimation
CAMERA_PERIOD_S = 60.0        # one face detection + HSEmotion analysis per minute
EMOTION_MODEL = "enet_b0_8_best_vgaf"  # HSEmotion model, cached in ~/.hsemotion
CAMERA_INDEX = 0
CAMERA_WARMUP_S = 1.0         # keep reading frames this long after opening (auto exposure)
CAMERA_MAX_WARMUP_S = 3.0     # ...and up to this long while the frame is still dark
CAMERA_MIN_BRIGHTNESS = 20    # mean pixel value (0-255) below which a frame counts as dark
CAMERA_SAVE_FRAMES = True     # keep each analysed frame in data/faces/ (local only)
CAMERA_JPEG_QUALITY = 85
PROCESS_PERIOD_S = 5.0        # foreground process check
CONFLICT_REMIND_S = 300.0     # declared study/other but a game in front this long -> remind
CONFLICT_POPUP = True         # show the reminder as a topmost Windows message box (never kills anything)
COMMIT_INTERVAL_S = 1.0       # database writer commits at most once per second

DEFAULT_PROCESS_LABEL = "other"
PROCESS_LABELS_FILE = Path(__file__).with_name("process_labels.txt")


def load_process_labels(path):
    """Read 'exe = label' lines (# starts a comment). Returns {exe: label}, lower-case."""
    allowed = {"study", "play", "other"}
    labels = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, sep, label = (part.strip().lower() for part in line.partition("="))
        if not sep or not name or label not in allowed:
            raise ValueError(f"{path.name} 第 {number} 行格式错误：应为“进程名 = "
                             f"{' / '.join(sorted(allowed))}”")
        labels[name] = label
    return labels


# Foreground process (lower-case exe name) -> label, edited in process_labels.txt.
PROCESS_LABELS = load_process_labels(PROCESS_LABELS_FILE)
