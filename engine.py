"""Face detection, recognition and local storage. No network access."""
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np

from paths import BUNDLE, DATA

DETECTOR_MODEL = BUNDLE / "models" / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = BUNDLE / "models" / "face_recognition_sface_2021dec.onnx"
DB_PATH = DATA / "faces.db"

import settings

GROUPS = ("Member", "Visitor", "Blocked")

KINDS = {
    "all": "",
    "unknown": "WHERE person IS NULL",
    "known": "WHERE person IS NOT NULL",
}


def to_percent(score):
    """Friendly scale for the screen. This is NOT a probability."""
    return int(round(float(np.interp(score, [0.0, settings.threshold(), 0.70, 1.0], [0, 60, 95, 100]))))


def best_match(gallery, vector):
    """(name or None, best similarity score) against a (names, vectors) gallery."""
    names, vectors = gallery
    if not names:
        return None, 0.0
    scores = vectors @ vector
    best = int(np.argmax(scores))
    score = float(scores[best])
    return (names[best] if score >= settings.threshold() else None), score


class FaceEngine:
    """One per thread: OpenCV's networks must not be shared between threads."""

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(str(DETECTOR_MODEL), "", (320, 320), 0.8)
        self.recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER_MODEL), "")

    def detect(self, frame):
        """Rows of [x, y, w, h, 5 landmark (x, y) pairs, confidence]."""
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        return [] if faces is None else list(faces)

    def embed(self, frame, face):
        aligned = self.recognizer.alignCrop(frame, face)
        vector = self.recognizer.feature(aligned).flatten().astype(np.float32)
        return vector / np.linalg.norm(vector)


class FaceStore:
    """Used from the main thread only. Camera threads read `gallery`."""

    def __init__(self, path=DB_PATH):
        self.db = sqlite3.connect(str(path))
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS people (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
            CREATE TABLE IF NOT EXISTS samples (
                person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
                embedding BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS sightings (
                id INTEGER PRIMARY KEY,
                camera TEXT NOT NULL,
                person TEXT,
                score REAL NOT NULL,
                first_seen REAL NOT NULL,
                last_seen REAL NOT NULL,
                embedding BLOB NOT NULL,
                thumb BLOB);
            CREATE INDEX IF NOT EXISTS sightings_by_time ON sightings (last_seen);
            """
        )
        self.db.execute("CREATE TABLE IF NOT EXISTS audit (time REAL NOT NULL, action TEXT NOT NULL, detail TEXT)")
        for table, column in (("samples", "thumb BLOB"), ("people", "grp TEXT NOT NULL DEFAULT 'Member'"),
                              ("people", "expires REAL"), ("people", "consent INTEGER NOT NULL DEFAULT 0"),
                              ("people", "created REAL"), ("sightings", "clip TEXT")):
            try:  # bring older databases up to date
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
            except sqlite3.OperationalError:
                pass
        self.db.commit()
        self._reload()

    def _reload(self):
        rows = self.db.execute(
            "SELECT p.name, s.embedding FROM samples s JOIN people p ON p.id = s.person_id"
        ).fetchall()
        names = [name for name, _ in rows]
        vectors = np.array([np.frombuffer(blob, np.float32) for _, blob in rows])
        self.gallery = (names, vectors)  # replaced in one step, so threads always see a whole one

    # ---------- people ----------
    def add_sample(self, name, vector, thumb=None):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO people (name) VALUES (?)", (name,))
            self.db.execute(
                "INSERT INTO samples (person_id, embedding, thumb) SELECT id, ?, ? FROM people WHERE name = ?",
                (np.asarray(vector, np.float32).tobytes(), thumb, name),
            )
            # Earlier "unknown" visits of this face now belong to this person.
            for sid, blob in self.db.execute(
                    "SELECT id, embedding FROM sightings WHERE person IS NULL").fetchall():
                score = float(np.frombuffer(blob, np.float32) @ vector)
                if score >= settings.threshold():
                    self.db.execute("UPDATE sightings SET person = ?, score = ? WHERE id = ?",
                                    (name, score, sid))
        self._reload()

    def clear_samples(self, name):
        with self.db:
            self.db.execute(
                "DELETE FROM samples WHERE person_id = (SELECT id FROM people WHERE name = ?)",
                (name,),
            )
        self._reload()

    def people(self):
        """[(name, number_of_samples)]"""
        return self.db.execute(
            "SELECT p.name, COUNT(s.person_id) FROM people p "
            "LEFT JOIN samples s ON s.person_id = p.id GROUP BY p.id ORDER BY p.name COLLATE NOCASE"
        ).fetchall()

    def rename(self, old, new):
        """Raises sqlite3.IntegrityError if the new name is already taken."""
        with self.db:
            self.db.execute("UPDATE people SET name = ? WHERE name = ?", (new, old))
            self.db.execute("UPDATE sightings SET person = ? WHERE person = ?", (new, old))
        self._reload()

    def delete(self, name):
        """Removes the person, their samples and their activity history (with clips)."""
        self._remove_clips("WHERE person = ?", (name,))
        with self.db:
            self.db.execute("DELETE FROM people WHERE name = ?", (name,))
            self.db.execute("DELETE FROM sightings WHERE person = ?", (name,))
        self._reload()

    def details(self):
        """{name: (group, expires, consent)}"""
        return {name: (grp, expires, bool(consent)) for name, grp, expires, consent in
                self.db.execute("SELECT name, grp, expires, consent FROM people")}

    def set_details(self, name, group=None, expires=None, consent=None):
        with self.db:
            if group is not None:
                self.db.execute("UPDATE people SET grp = ?, expires = ? WHERE name = ?", (group, expires, name))
            if consent is not None:
                self.db.execute("UPDATE people SET consent = ? WHERE name = ?", (int(consent), name))
            self.db.execute("UPDATE people SET created = COALESCE(created, ?) WHERE name = ?", (time.time(), name))

    def expire_visitors(self, now):
        """Delete visitor passes that have ended. Returns their names."""
        names = [n for (n,) in self.db.execute(
            "SELECT name FROM people WHERE expires IS NOT NULL AND expires < ?", (now,))]
        for name in names:
            self.delete(name)
        return names

    def match(self, vector):
        return best_match(self.gallery, vector)

    def last_seen(self):
        """{person: (time, camera)} of each person's latest sighting."""
        rows = self.db.execute(
            "SELECT person, MAX(last_seen), camera FROM sightings WHERE person IS NOT NULL GROUP BY person"
        ).fetchall()
        return {person: (when, camera) for person, when, camera in rows}

    def samples(self, name):
        """[(sample id, photo or None)], newest first."""
        return self.db.execute(
            "SELECT s.rowid, s.thumb FROM samples s JOIN people p ON p.id = s.person_id "
            "WHERE p.name = ? ORDER BY s.rowid DESC", (name,)).fetchall()

    def delete_sample(self, sample_id):
        with self.db:
            self.db.execute("DELETE FROM samples WHERE rowid = ?", (sample_id,))
        self._reload()

    # ---------- activity ----------
    def record(self, camera, person, score, vector, thumb, when):
        """Log a sighting, or extend a recent visit of the same face on the same camera."""
        since = when - settings.get("visit_minutes") * 60
        visit = None
        if person:
            visit = self.db.execute(
                "SELECT id FROM sightings WHERE camera = ? AND person = ? AND last_seen >= ? "
                "ORDER BY last_seen DESC LIMIT 1", (camera, person, since)).fetchone()
        else:
            for sid, blob in self.db.execute(
                "SELECT id, embedding FROM sightings WHERE camera = ? AND person IS NULL "
                "AND last_seen >= ? ORDER BY last_seen DESC", (camera, since)).fetchall():
                if float(np.frombuffer(blob, np.float32) @ vector) >= settings.threshold():
                    visit = (sid,)
                    break
        with self.db:
            if visit:
                self.db.execute("UPDATE sightings SET last_seen = MAX(last_seen, ?) WHERE id = ?",
                                (when, visit[0]))
                return visit[0]
            cursor = self.db.execute(
                "INSERT INTO sightings (camera, person, score, first_seen, last_seen, embedding, thumb) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (camera, person, score, when, when, np.asarray(vector, np.float32).tobytes(), thumb))
            return cursor.lastrowid

    def touch(self, sighting_id, when):
        with self.db:
            self.db.execute("UPDATE sightings SET last_seen = MAX(last_seen, ?) WHERE id = ?",
                            (when, sighting_id))

    def count_sightings(self, kind="all"):
        return self.db.execute(f"SELECT COUNT(*) FROM sightings {KINDS[kind]}").fetchone()[0]

    def sightings(self, kind="all", offset=0, limit=8):
        return self.db.execute(
            "SELECT id, camera, person, score, first_seen, last_seen, thumb FROM sightings "
            f"{KINDS[kind]} ORDER BY last_seen DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()

    def sighting(self, sighting_id):
        return self.db.execute(
            "SELECT id, camera, person, score, first_seen, last_seen, thumb FROM sightings WHERE id = ?",
            (sighting_id,)).fetchone()

    def totals(self, since):
        """(unknown visits, recognised visits) since a time, all cameras."""
        unknown, known = self.db.execute(
            "SELECT COALESCE(SUM(person IS NULL), 0), COALESCE(SUM(person IS NOT NULL), 0) "
            "FROM sightings WHERE last_seen >= ?", (since,)).fetchone()
        return unknown, known

    def camera_stats(self, since):
        """{camera: (unknown since, unknown all time, recognised since)}"""
        rows = self.db.execute(
            "SELECT camera, SUM(person IS NULL AND last_seen >= ?), SUM(person IS NULL), "
            "SUM(person IS NOT NULL AND last_seen >= ?) FROM sightings GROUP BY camera",
            (since, since)).fetchall()
        return {camera: (a or 0, b or 0, c or 0) for camera, a, b, c in rows}

    def unknown_since(self, camera, since):
        return self.db.execute(
            "SELECT COUNT(*) FROM sightings WHERE camera = ? AND person IS NULL AND last_seen >= ?",
            (camera, since)).fetchone()[0]

    def register_sighting(self, sighting_id, name):
        """Save a logged face as a sample of `name` (new or existing person)."""
        row = self.db.execute("SELECT embedding, thumb FROM sightings WHERE id = ?", (sighting_id,)).fetchone()
        if not row:
            return
        self.add_sample(name, np.frombuffer(row[0], np.float32), row[1])
        with self.db:
            self.db.execute("UPDATE sightings SET person = ?, score = 1.0 WHERE id = ?",
                            (name, sighting_id))

    def delete_sighting(self, sighting_id):
        self._remove_clips("WHERE id = ?", (sighting_id,))
        with self.db:
            self.db.execute("DELETE FROM sightings WHERE id = ?", (sighting_id,))

    def clear_history(self):
        self._remove_clips("", ())
        with self.db:
            self.db.execute("DELETE FROM sightings")

    def _remove_clips(self, where, args):
        for (clip,) in self.db.execute(f"SELECT clip FROM sightings {where}", args).fetchall():
            if clip:
                Path(clip).unlink(missing_ok=True)

    def set_clip(self, sighting_id, clip):
        """Keep the first clip of a visit."""
        with self.db:
            self.db.execute("UPDATE sightings SET clip = COALESCE(clip, ?) WHERE id = ?", (clip, sighting_id))

    def clip(self, sighting_id):
        row = self.db.execute("SELECT clip FROM sightings WHERE id = ?", (sighting_id,)).fetchone()
        return row[0] if row and row[0] and Path(row[0]).exists() else None

    def attendance(self, since):
        """Per person per day: (day, name, group, first seen, last seen, cameras)."""
        return self.db.execute(
            "SELECT date(s.first_seen, 'unixepoch', 'localtime') AS day, s.person, "
            "COALESCE(p.grp, ''), MIN(s.first_seen), MAX(s.last_seen), GROUP_CONCAT(DISTINCT s.camera) "
            "FROM sightings s LEFT JOIN people p ON p.name = s.person "
            "WHERE s.person IS NOT NULL AND s.first_seen >= ? GROUP BY day, s.person ORDER BY day, s.person",
            (since,)).fetchall()

    def audit(self, action, detail=""):
        with self.db:
            self.db.execute("INSERT INTO audit VALUES (?, ?, ?)", (time.time(), action, detail))

    def audit_log(self):
        return self.db.execute("SELECT time, action, detail FROM audit ORDER BY time").fetchall()

    def counts(self):
        """(people, samples, logged visits)"""
        return tuple(self.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                     for table in ("people", "samples", "sightings"))

    def backup(self, target):
        """Consistent copy of the database, safe while the app is running."""
        destination = sqlite3.connect(str(target))
        with destination:
            self.db.backup(destination)
        destination.close()

    def prune(self, before):
        self._remove_clips("WHERE last_seen < ?", (before,))
        with self.db:
            self.db.execute("DELETE FROM sightings WHERE last_seen < ?", (before,))
