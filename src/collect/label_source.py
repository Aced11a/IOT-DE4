"""Manual label intervals and foreground process labels (no screenshots)."""

import ctypes
from ctypes import wintypes
import os
import threading

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
kernel32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD,
                                                 wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))
kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
user32.MessageBoxW.argtypes = (wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT)
MB_ICONWARNING, MB_TOPMOST, MB_SETFOREGROUND = 0x30, 0x40000, 0x10000


def show_popup(title, text):
    """Topmost message box in its own thread, so sampling never waits for the click."""
    threading.Thread(target=user32.MessageBoxW, daemon=True, name="reminder",
                     args=(None, text, title, MB_ICONWARNING | MB_TOPMOST | MB_SETFOREGROUND)).start()


def make_dpi_aware():
    """Use physical pixels for pointer coordinates on scaled displays."""
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)  # per-monitor aware
    except (AttributeError, OSError):
        user32.SetProcessDPIAware()


def virtual_screen():
    """(left, top, width, height) of all monitors together, in physical pixels once
    make_dpi_aware() has run. Used later to find the screen edges for mouse features."""
    return tuple(user32.GetSystemMetrics(index) for index in (76, 77, 78, 79))


def foreground_process_name():
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return None
    try:
        size = wintypes.DWORD(1024)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return None
        return os.path.basename(buffer.value)
    finally:
        kernel32.CloseHandle(handle)


def classify_process(name, process_labels, default):
    if name is None:
        return None
    return process_labels.get(name.lower(), default)


class ManualLabels:
    """Closed intervals of the label typed in the collector console."""

    def __init__(self, writer, session_id, clock):
        self.writer = writer
        self.session_id = session_id
        self.clock = clock
        self.lock = threading.Lock()
        self.current = None  # (label, started_at, start_elapsed_s)
        self.switches = 0

    @property
    def label(self):
        with self.lock:
            return self.current[0] if self.current else None

    def set(self, label):
        at, elapsed = self.clock.now()
        with self.lock:
            if self.current and self.current[0] == label:
                return False
            self._close(at, elapsed)
            self.current = (label, at, elapsed)
            self.switches += 1
            return True

    def close(self):
        at, elapsed = self.clock.now()
        with self.lock:
            self._close(at, elapsed)
            self.current = None

    def _close(self, at, elapsed):
        if self.current:
            label, started_at, start_elapsed = self.current
            self.writer.insert("labels", session_id=self.session_id, source="manual", label=label,
                               started_at=started_at, start_elapsed_s=start_elapsed,
                               ended_at=at, end_elapsed_s=elapsed)


class ProcessSource:
    """Foreground process every few seconds, labelled from process_labels.txt."""

    def __init__(self, writer, session_id, clock, manual, config):
        self.writer = writer
        self.session_id = session_id
        self.clock = clock
        self.manual = manual
        self.config = config
        self.observations = 0
        self.disagreements = 0  # observations whose process label differs from the manual one
        self.conflict_since = None  # elapsed_s when "declared study/other, game in front" began
        self.last_remind = None
        self.reminders = 0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="foreground", daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            self._observe()
            self._stop.wait(self.config.PROCESS_PERIOD_S)

    def _observe(self):
        cfg = self.config
        at, elapsed = self.clock.now()
        name = foreground_process_name()
        label = classify_process(name, cfg.PROCESS_LABELS, cfg.DEFAULT_PROCESS_LABEL)
        self.writer.insert("process_obs", session_id=self.session_id, observed_at=at,
                           elapsed_s=elapsed, process_name=name, process_label=label)
        self.observations += 1
        manual = self.manual.label
        if label is not None and manual not in (None, "away") and label != manual:
            self.disagreements += 1
        self._check_forgotten_switch(manual, label, name, elapsed)

    def _check_forgotten_switch(self, manual, label, name, elapsed):
        """Remind (console + popup) when a game has been in front for a while although the
        declared label is study/other. Only reminds: never kills a process or changes labels."""
        if label != "play" or manual not in ("study", "other"):
            self.conflict_since = self.last_remind = None
            return
        if self.conflict_since is None:
            self.conflict_since = elapsed
        period = self.config.CONFLICT_REMIND_S
        since = self.last_remind if self.last_remind is not None else self.conflict_since
        if elapsed - since < period:
            return
        self.last_remind = elapsed
        self.reminders += 1
        minutes = (elapsed - self.conflict_since) / 60
        text = (f"前台是游戏（{name}），当前声明是 {manual}，已持续 {minutes:.0f} 分钟。\n\n"
                "要切换吗？请在采集器窗口输入 play 回车。\n（只是提醒，不会关闭任何程序）")
        print(f"\n[提醒] {text}", flush=True)
        if self.config.CONFLICT_POPUP:
            show_popup("采集器：声明可能忘了切换", text)

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join()

    def summary(self):
        return {"前台进程记录": self.observations, "与人工声明不一致": self.disagreements,
                "忘记切换提醒": self.reminders}
