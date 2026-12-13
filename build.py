"""Build the desktop app for the system you run this on.

    python build.py

PyInstaller cannot cross-compile: run this on a Mac for the Mac app, on Windows for
the Windows app and on Linux for the Linux app. The result is in dist/.
"""
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"


def run(*command):
    print(">", " ".join(map(str, command)))
    subprocess.check_call(command, cwd=ROOT)


def main():
    run(sys.executable, "-m", "pip", "install", "--quiet", "-r", "requirements.txt", "pyinstaller")
    run(sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "FaceRecognizer.spec")
    system = {"darwin": "macos", "win32": "windows"}.get(sys.platform, "linux")
    name = f"FaceRecognizer-{system}-{platform.machine().lower()}"
    if system == "macos":
        app = DIST / "Face Recognizer.app"
        archive = DIST / f"{name}.zip"
        archive.unlink(missing_ok=True)
        run("ditto", "-c", "-k", "--keepParent", app, archive)  # keeps the app's links and permissions
        print(f"\nDone: {app}\nTo share: {archive}")
    else:
        kind = "zip" if system == "windows" else "gztar"
        archive = shutil.make_archive(str(DIST / name), kind, DIST, "FaceRecognizer")
        print(f"\nDone: {DIST / 'FaceRecognizer'}\nTo share: {archive}")


if __name__ == "__main__":
    main()
