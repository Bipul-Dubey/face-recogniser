"""Start the app when the user logs in (macOS, Windows, Linux)."""
import os
import plistlib
import sys
from pathlib import Path

from paths import APP

LABEL = "local.face-recognizer"


def _command():
    if getattr(sys, "frozen", False):
        if sys.platform == "darwin":  # .../Face Recognizer.app/Contents/MacOS/FaceRecognizer
            return ["/usr/bin/open", str(Path(sys.executable).parents[2])]
        return [sys.executable]
    python = sys.executable
    if os.name == "nt" and python.lower().endswith("python.exe"):
        python = python[:-10] + "pythonw.exe"  # no console window
    return [python, str(APP / "app.py")]


def _file():
    if sys.platform == "darwin":
        return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    if os.name == "nt":
        return Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "FaceRecognizer.bat"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "autostart" / "face-recognizer.desktop"


def enable(on):
    path = _file()
    if not on:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    command = _command()
    if sys.platform == "darwin":
        path.write_bytes(plistlib.dumps({"Label": LABEL, "ProgramArguments": command, "RunAtLoad": True,
                                         "WorkingDirectory": str(APP)}))
    elif os.name == "nt":
        path.write_text('@start "" ' + " ".join(f'"{part}"' for part in command) + "\r\n")
    else:
        quoted = " ".join(f'"{part}"' for part in command)
        path.write_text(f"[Desktop Entry]\nType=Application\nName=Face Recognizer\nExec={quoted}\n"
                        "X-GNOME-Autostart-enabled=true\n")


def is_enabled():
    return _file().exists()
