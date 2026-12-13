# PyInstaller recipe. Run `python build.py` instead of using this directly.
import sys

a = Analysis(["app.py"], datas=[("models", "models"), ("assets/icon.png", "assets")], hiddenimports=["PIL._tkinter_finder"])
pyz = PYZ(a.pure)

if sys.platform == "darwin":
    # macOS apps are a folder that looks like one file (Face Recognizer.app).
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="FaceRecognizer", console=False,
              icon="assets/icon.icns")
    coll = COLLECT(exe, a.binaries, a.datas, name="FaceRecognizer")
    app = BUNDLE(
        coll,
        name="Face Recognizer.app",
        icon="assets/icon.icns",
        bundle_identifier="local.face-recognizer",
        info_plist={
            "NSCameraUsageDescription": "Face Recognizer uses the camera to recognise registered people.",
            "NSLocalNetworkUsageDescription": "Face Recognizer connects to Wi-Fi cameras on your network.",
            "NSHighResolutionCapable": True,
        },
    )
else:
    # Windows and Linux: everything packed into one file.
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, name="FaceRecognizer", console=False,
              icon="assets/icon.ico" if sys.platform == "win32" else None)
