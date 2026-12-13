"""Camera sources: the Mac's own camera and Wi-Fi (RTSP / HTTP) cameras."""
import json
import os
import sys
import threading
import time
from pathlib import Path

# TCP avoids the broken pictures that UDP often gives over Wi-Fi.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2

from paths import DATA

CONFIG = DATA / "cameras.json"
LOCAL_NAME = "Mac camera" if sys.platform == "darwin" else "Built-in camera"


def load():
    """(list of cameras, index of the one shown on Live)."""
    try:
        data = json.loads(CONFIG.read_text())
        raw, selected = data["cameras"], int(data.get("selected", 0))
    except (OSError, ValueError, KeyError, TypeError):
        raw, selected = [], 0
    found = []
    for item in raw if isinstance(raw, list) else []:
        try:
            found.append({"name": str(item["name"]), "url": item.get("url"),
                          "enabled": bool(item.get("enabled", True))})
        except (KeyError, TypeError, AttributeError):
            continue
    if not any(camera["url"] is None for camera in found):
        found.insert(0, {"name": LOCAL_NAME, "url": None, "enabled": True})
    return found, selected if 0 <= selected < len(found) else 0


def save(cameras, selected):
    # Holds camera passwords, so only this user may read it.
    CONFIG.touch(mode=0o600)
    CONFIG.write_text(json.dumps({"cameras": cameras, "selected": selected}, indent=2))


class LocalCamera:
    """The Mac camera. Opened on the main thread so macOS can ask for permission."""

    def __init__(self):
        self.lock = threading.Lock()
        self.capture = cv2.VideoCapture(0)

    def read(self):
        with self.lock:
            ok, frame = self.capture.read()
        if not ok:
            time.sleep(0.5)
        return ok, frame

    def reopen(self):
        """Opening the camera again makes macOS ask for permission again."""
        fresh = cv2.VideoCapture(0)
        with self.lock:
            old, self.capture = self.capture, fresh
        old.release()

    def release(self):
        with self.lock:
            self.capture.release()

    def join(self):
        pass


class NetworkCamera:
    """Reads a stream in its own thread, keeps the newest frame and reconnects."""

    def __init__(self, url):
        self.url = url
        self.frame, self.when = None, 0.0
        self.changed = threading.Condition()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stopped.is_set():
            capture = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
            ])
            while not self.stopped.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                with self.changed:
                    self.frame, self.when = frame, time.monotonic()
                    self.changed.notify_all()
            capture.release()
            self.stopped.wait(2)  # pause before reconnecting

    def read(self):
        """Wait for the next frame (up to a second)."""
        with self.changed:
            self.changed.wait(timeout=1.0)
            if self.frame is None or time.monotonic() - self.when > 3:
                return False, None
            return True, self.frame

    def reopen(self):
        pass  # reconnects by itself

    def release(self):
        self.stopped.set()
        with self.changed:
            self.changed.notify_all()

    def join(self):
        self.thread.join(timeout=6)


def open_camera(camera):
    return LocalCamera() if camera["url"] is None else NetworkCamera(camera["url"])
