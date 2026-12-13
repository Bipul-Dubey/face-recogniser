"""Build one shareable file for the system you run this on:

    python build.py              (builds for this computer's system)
    python build.py --windows    (or --macos / --linux)

    macOS   -> release/FaceRecognizer-macos.dmg
    Windows -> release/FaceRecognizer-windows.exe
    Linux   -> release/FaceRecognizer-linux

PyInstaller cannot cross-compile, so build on each system for that system.
Temporary build files are deleted afterwards; only the release/ file is kept.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "release"


def run(*command, cwd=ROOT):
    print(">", " ".join(map(str, command)))
    subprocess.check_call([str(c) for c in command], cwd=cwd)


SYSTEMS = {"darwin": "macos", "win32": "windows"}
THIS = SYSTEMS.get(sys.platform, "linux")
WHERE = {"macos": "a Mac", "windows": "a Windows PC", "linux": "a Linux computer"}


def main():
    parser = argparse.ArgumentParser(description="Build one shareable app file.")
    for name in ("macos", "windows", "linux"):
        parser.add_argument(f"--{name}", dest="target", action="store_const", const=name,
                            help=f"build the {name} app (must be run on {WHERE[name]})")
    target_system = parser.parse_args().target or THIS
    if target_system != THIS:
        sys.exit(f"Can't build the {target_system} app on {WHERE[THIS]}: each app must be built on "
                 f"its own system. Copy this folder to {WHERE[target_system]} and run:\n"
                 f"    python build.py --{target_system}")
    run(sys.executable, "-m", "pip", "install", "--quiet", "-r", "requirements.txt", "pyinstaller")
    RELEASE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        work, dist = Path(temp) / "build", Path(temp) / "dist"
        run(sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
            "--workpath", work, "--distpath", dist, "FaceRecognizer.spec")
        if sys.platform == "darwin":
            target = RELEASE / "FaceRecognizer-macos.dmg"
            target.unlink(missing_ok=True)
            folder = Path(temp) / "dmg"
            folder.mkdir()
            shutil.move(str(dist / "Face Recognizer.app"), folder)
            (folder / "Applications").symlink_to("/Applications")  # drag-to-install shortcut
            run("hdiutil", "create", "-volname", "Face Recognizer", "-srcfolder", folder,
                "-ov", "-format", "UDZO", target)
        elif sys.platform == "win32":
            target = RELEASE / "FaceRecognizer-windows.exe"
            shutil.copy2(dist / "FaceRecognizer.exe", target)
        else:
            target = RELEASE / "FaceRecognizer-linux"
            shutil.copy2(dist / "FaceRecognizer", target)
    shutil.rmtree(ROOT / "__pycache__", ignore_errors=True)
    print(f"\nDone. Share this file: {target}")


if __name__ == "__main__":
    main()
