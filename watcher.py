"""Watches one camera in the background: finds faces, follows them and names them."""
import itertools
import threading
import time
import traceback
from collections import Counter, deque

import cv2
import numpy as np

from engine import FaceEngine, best_match, to_percent

FRAME_W, FRAME_H = 960, 540
CONFIRM_AFTER = 1.0  # seconds a face must stay in view before the visit is logged
FORGET_AFTER = 1.0   # seconds out of view before a face is forgotten
MAX_FACES = 10
_ids = itertools.count(1)


def cover(frame, w=FRAME_W, h=FRAME_H):
    """Scale and centre-crop to a fixed 16:9 size."""
    fh, fw = frame.shape[:2]
    scale = max(w / fw, h / fh)
    frame = cv2.resize(frame, (max(w, round(fw * scale)), max(h, round(fh * scale))))
    y, x = (frame.shape[0] - h) // 2, (frame.shape[1] - w) // 2
    return frame[y:y + h, x:x + w].copy()


def overlap(a, b):
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    inter = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def thumbnail(frame, face, size=96):
    x, y, w, h = face[:4]
    side, cx, cy = max(w, h) * 1.4, x + w / 2, y + h / 2
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x1, y1 = int(min(cx + side / 2, frame.shape[1])), int(min(cy + side / 2, frame.shape[0]))
    crop = frame[y0:y1, x0:x1]
    return None if crop.size == 0 else cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


class Track:
    """One face followed across frames. Its name is a vote over recent frames,
    so a single bad frame does not make the label flicker."""

    def __init__(self, face, now):
        self.id = next(_ids)
        self.face, self.first, self.last = face, now, now
        self.votes = deque(maxlen=12)    # (name or None, score)
        self.vectors = deque(maxlen=30)  # averaged for logging
        self.thumb, self.thumb_area, self.logged = None, 0, False

    def state(self):
        if len(self.votes) < 3:
            return "checking", None, 0.0
        name, count = Counter(n for n, _ in self.votes).most_common(1)[0]
        if count < 0.6 * len(self.votes):
            return "checking", None, 0.0
        if name is None:
            return "unknown", None, 0.0
        return "known", name, float(np.mean([s for n, s in self.votes if n == name]))


class Watcher:
    def __init__(self, camera, gallery, events, source):
        self.camera = camera["name"]
        self.mirror = camera["url"] is None  # selfie view for the Mac camera
        self.gallery, self.events, self.source = gallery, events, source
        self.engine = FaceEngine()
        self.tracks = []
        self.connected = False
        self.latest = None  # (frame, [face views]) for the window to show
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stopped.set()
        self.source.release()

    def join(self):
        self.thread.join(timeout=2)
        self.source.join()

    def _run(self):
        while not self.stopped.is_set():
            try:
                self._step()
            except Exception:  # keep watching even if one frame goes wrong
                traceback.print_exc()
                time.sleep(1)

    def _step(self):
        ok, raw = self.source.read()
        if self.stopped.is_set():
            return
        if not ok or raw is None:
            self.connected, self.latest = False, None
            for track in list(self.tracks):
                self._end(track)
            return
        now = time.time()
        frame = cover(raw)
        if self.mirror:
            frame = cv2.flip(frame, 1)
        faces = sorted(self.engine.detect(frame), key=lambda f: -f[2] * f[3])[:MAX_FACES]
        seen = self._update(frame, faces, now)
        self.latest = (frame, [self._view(track) for track in seen])
        self.connected = True

    def _update(self, frame, faces, now):
        gallery = self.gallery()
        free, seen = list(self.tracks), []
        for face in faces:
            track = max(free, key=lambda t: overlap(t.face, face), default=None)
            if track is not None and overlap(track.face, face) > 0.3:
                free.remove(track)
                track.face, track.last = face, now
            else:
                track = Track(face, now)
                self.tracks.append(track)
            vector = self.engine.embed(frame, face)
            track.votes.append(best_match(gallery, vector))
            track.vectors.append(vector)
            area = face[2] * face[3]
            if area > track.thumb_area:
                track.thumb, track.thumb_area = thumbnail(frame, face), area
            self._maybe_log(track, now)
            seen.append(track)
        for track in [t for t in self.tracks if now - t.last > FORGET_AFTER]:
            self._end(track)
        return seen

    def _maybe_log(self, track, now):
        if track.logged or now - track.first < CONFIRM_AFTER or len(track.votes) < 5:
            return
        state, name, score = track.state()
        if state == "checking":
            return
        mean = np.mean(track.vectors, axis=0)
        mean = (mean / np.linalg.norm(mean)).astype(np.float32)
        thumb = None
        if track.thumb is not None:
            ok, jpeg = cv2.imencode(".jpg", track.thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
            thumb = jpeg.tobytes() if ok else None
        self.events.put(("seen", self.camera, track.id, name, score, mean, thumb, track.first))
        track.logged = True

    def _end(self, track):
        self.tracks.remove(track)
        if track.logged:
            self.events.put(("gone", self.camera, track.id, track.last))

    @staticmethod
    def _view(track):
        state, name, score = track.state()
        return {"face": track.face, "box": track.face[:4], "points": track.face[4:14].reshape(5, 2),
                "state": state, "name": name, "percent": to_percent(score) if name else 0}
