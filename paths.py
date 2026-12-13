"""Where the app finds its models and keeps its data."""
import os
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
BUNDLE = Path(getattr(sys, "_MEIPASS", APP))  # inside a built app, files are unpacked here


def _data_dir():
    if not getattr(sys, "frozen", False):
        return APP  # running from source: keep using the project folder
    if sys.platform == "darwin":
        folder = Path.home() / "Library" / "Application Support" / "Face Recognizer"
    elif os.name == "nt":
        folder = Path(os.environ.get("APPDATA", Path.home())) / "Face Recognizer"
    else:
        folder = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "face-recognizer"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


DATA = _data_dir()
