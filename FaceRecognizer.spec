# PyInstaller recipe. Run `python build.py` instead of using this directly.
import sys

a = Analysis(["app.py"], datas=[("models", "models")], hiddenimports=["PIL._tkinter_finder"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="FaceRecognizer", console=False)
coll = COLLECT(exe, a.binaries, a.datas, name="FaceRecognizer")
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Face Recognizer.app",
        bundle_identifier="local.face-recognizer",
        info_plist={
            "NSCameraUsageDescription": "Face Recognizer uses the camera to recognise registered people.",
            "NSLocalNetworkUsageDescription": "Face Recognizer connects to Wi-Fi cameras on your network.",
            "NSHighResolutionCapable": True,
        },
    )
