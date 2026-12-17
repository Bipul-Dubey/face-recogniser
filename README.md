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
- **People**: register, then click a person to see their sample photos, add or remove samples,
  retake, rename or delete. "Last seen" shows when and on which camera.
- **Activity**: every visit, with camera and time. Filter by Unknown or Recognised.
  Click an unknown face to register that person from it.
- **Cameras**: "Find cameras on Wi-Fi" searches your network (ONVIF and RTSP ports). Click a camera,
  type its username and password if it has one, and the app tries common stream addresses.
  If that fails, use "Add by address" with the address from the camera's manual.
  You can also switch the Live view and turn cameras on or off here.

- **Settings**: visit gap (default 10 min), how long history is kept (default 30 days, or forever),
  how long a face must be in view before it's logged, match strictness, saving photos of unknown
  visitors, mirroring the Mac camera, and backups (back up now, or automatically every N days;
  the last 5 backups are kept). Settings are saved in settings.json.

## Surveillance features
- **Grid view**: on Live, click **Grid** to watch all cameras at once (up to 9). Click a camera to see it alone.
- **Groups**: each person is a **Member**, **Visitor** or **Blocked**. Choose when registering, or click
  "Group" on a person to change it. Blocked people are marked in red everywhere.
- **Visitor passes**: visitors are deleted automatically after the time in Settings (default 24 hours).
- **Consent**: registering someone requires ticking "This person agreed to be registered".
- **Video clips**: Settings > Recording > Record video clips (off by default). Each logged visit gets a
  short clip; open it from Activity with "Play video clip". Clips are deleted with the history.
- **Attendance**: Activity > Export CSV gives date, name, group, first and last seen, hours and cameras.
- **Frozen camera warning**: a camera whose picture stops changing shows "Picture frozen".
- **App lock**: Settings > Privacy & security > Set PIN. Click **Lock** (top right) to lock;
  cameras keep watching while locked.
- **Start with the computer**: Settings > Privacy & security.
- **Notice sign**: Settings > Privacy & security > Save sign, then add contact details and print it.
- **App activity log**: records unlocks, registrations, deletions, exports and setting changes (export as CSV).

## How recognition works
- Every camera that is on is watched at the same time, in the background.
- Each face is followed across frames and its name is decided by a vote over recent
  frames, so labels don't flicker. "Checking…" shows while it decides.
- A face is logged after about a second in view. The same face on the same camera
  within 10 minutes counts as one visit.

## Privacy
- Everything stays in this folder: faces.db (face data, visit history and small face
  pictures of visitors) and cameras.json (camera addresses and passwords, plain text).
- History older than the period in Settings (default 30 days) is deleted automatically. Use "Clear history" to delete it all.
- Tell people they are being recorded where that is required. A photo can fool the system,
  so don't use it for security or door access.

## Build an app to share (no Python needed by the people you share it with)

One command per system. Add `--macos`, `--windows` or `--linux` to say which one (it must match the computer you're on; without a flag it builds for this computer). It produces a single file in `release/` and deletes the temporary
build files. Build on each system for that system (a Mac cannot build the Windows .exe).
Copy this project folder (with `models/`) to each computer first. It takes a few minutes.

| System | Run in the project folder | You get |
|---|---|---|
| macOS | `source .venv/bin/activate && python build.py` | `release/FaceRecognizer-macos.dmg` |
| Windows | `.venv\Scripts\activate && python build.py` | `release\FaceRecognizer-windows.exe` |
| Linux | `source .venv/bin/activate && python build.py` | `release/FaceRecognizer-linux` |

First-time setup of `.venv` on each system:
- macOS: `/opt/homebrew/bin/python3.12 -m venv .venv` (needs `brew install python-tk@3.12`)
- Windows: install Python 3.12 from python.org (tick "tcl/tk" and "Add to PATH"), then `py -3.12 -m venv .venv`
- Linux: `sudo apt install python3-venv python3-tk`, then `python3 -m venv .venv`

### Using the shared file
- macOS: open the .dmg and drag **Face Recognizer** to Applications. First launch: right-click → **Open** (not signed).
- Windows: double-click the .exe. If "Windows protected your PC" appears: **More info → Run anyway** (not signed).
- Linux: `chmod +x FaceRecognizer-linux && ./FaceRecognizer-linux`
- The single-file .exe and Linux app take a few seconds to start, because they unpack themselves first.

The file contains the app and face models, not your source files. (Python apps can be partly
unpacked by a determined person, so the code is not fully hidden.)

### Where a built app keeps its data
- macOS: `~/Library/Application Support/Face Recognizer/`
- Windows: `%APPDATA%\Face Recognizer\`
- Linux: `~/.local/share/face-recognizer/`

Each person starts with no registered faces. Running from source (`python app.py`) keeps using
`faces.db` in this folder.

## Troubleshooting
- No camera image: click "Allow camera", or System Settings > Privacy & Security > Camera.
- Wi-Fi camera never connects: test the address in VLC, and check
  System Settings > Privacy & Security > Local Network for your terminal app.
- "No module named _tkinter": `brew install python-tk@3.12`.
- Models: YuNet (MIT) and SFace (Apache 2.0) from OpenCV Zoo.
