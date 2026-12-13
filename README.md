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

## Troubleshooting
- No camera image: click "Allow camera", or System Settings > Privacy & Security > Camera.
- Wi-Fi camera never connects: test the address in VLC, and check
  System Settings > Privacy & Security > Local Network for your terminal app.
- "No module named _tkinter": `brew install python-tk@3.12`.
- Models: YuNet (MIT) and SFace (Apache 2.0) from OpenCV Zoo.
