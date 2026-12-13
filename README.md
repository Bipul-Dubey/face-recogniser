# Face Recognizer (offline)

## Setup (once, needs internet)
    cd ~/Desktop/my_work/face-recognizer
    /opt/homebrew/bin/python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run (works offline)
    source .venv/bin/activate
    python app.py

## Pages
- **Live**: the selected camera, who is in view, and today's unknown visits. Esc returns here.
- **People**: register, then click a person to add samples, retake, rename or delete.
- **Activity**: every visit, with camera and time. Filter by Unknown or Recognised.
  Click an unknown face to register that person from it.
- **Cameras**: add Wi-Fi cameras (RTSP or HTTP), switch the Live view, turn cameras on or off.

## How recognition works
- Every camera that is on is watched at the same time, in the background.
- Each face is followed across frames and its name is decided by a vote over recent
  frames, so labels don't flicker. "Checking…" shows while it decides.
- A face is logged after about a second in view. The same face on the same camera
  within 10 minutes counts as one visit.

## Privacy
- Everything stays in this folder: faces.db (face data, visit history and small face
  pictures of visitors) and cameras.json (camera addresses and passwords, plain text).
- History older than 30 days is deleted automatically. Use "Clear history" to delete it all.
- Tell people they are being recorded where that is required. A photo can fool the system,
  so don't use it for security or door access.

## Build an app to share (no Python needed by the people you share it with)

Build on each system for that system: a Mac cannot build the Windows .exe, and Windows
cannot build the Mac app. Copy this project folder (with `models/`) to each computer first.
The build installs what it needs (including PyInstaller) and takes a few minutes.

### macOS
    cd ~/Desktop/my_work/face-recognizer
    /opt/homebrew/bin/python3.12 -m venv .venv
    source .venv/bin/activate
    python build.py
Result: `dist/Face Recognizer.app`, and `dist/FaceRecognizer-macos-<chip>.zip` to share.
First launch: right-click the app and choose **Open** (it is not signed).

### Windows (Command Prompt or PowerShell)
Install Python 3.12 from python.org first, with "tcl/tk" and "Add to PATH" ticked.
    cd path\to\face-recognizer
    py -3.12 -m venv .venv
    .venv\Scripts\activate
    python build.py
Result: `dist\FaceRecognizer\FaceRecognizer.exe`, and `dist\FaceRecognizer-windows-amd64.zip`
to share. People unzip it and double-click `FaceRecognizer.exe`. If Windows shows
"Windows protected your PC", click **More info → Run anyway** (it is not signed).

### Linux (Ubuntu / Debian)
    sudo apt install python3-venv python3-tk
    cd ~/face-recognizer
    python3 -m venv .venv
    source .venv/bin/activate
    python build.py
Result: `dist/FaceRecognizer/FaceRecognizer`, and `dist/FaceRecognizer-linux-x86_64.tar.gz`
to share. People extract it and run `./FaceRecognizer`.

### What to share
Share only the .zip or .tar.gz from `dist/`. It contains the app and the face models, not your
source files. (Python apps can be partly unpacked by a determined person; the code is not
shown as plain files, but it is not fully hidden either.)

### Where a built app keeps its data
- macOS: `~/Library/Application Support/Face Recognizer/`
- Windows: `%APPDATA%\Face Recognizer\`
- Linux: `~/.local/share/face-recognizer/`

Each person who installs it starts with no registered faces. Running from source
(`python app.py`) keeps using `faces.db` in this folder.

## Troubleshooting
- No camera image: click "Allow camera", or System Settings > Privacy & Security > Camera.
- Wi-Fi camera never connects: test the address in VLC, and check
  System Settings > Privacy & Security > Local Network for your terminal app.
- "No module named _tkinter": `brew install python-tk@3.12`.
- Models: YuNet (MIT) and SFace (Apache 2.0) from OpenCV Zoo.
