"""User settings, saved in settings.json next to the face data."""
import hashlib
import hmac
import json
import os

from paths import DATA

FILE = DATA / "settings.json"

STRICTNESS = {"relaxed": 0.33, "normal": 0.363, "strict": 0.42}  # similarity needed for a match
DEFAULTS = {
    "visit_minutes": 10,         # same face on the same camera within this counts as one visit
    "keep_days": 30,             # 0 = keep history forever
    "confirm_seconds": 1.0,      # time in view before a face is logged
    "strictness": "normal",
    "save_unknown_photos": True,
    "mirror_local": True,
    "auto_backup_days": 0,       # 0 = off
    "visitor_hours": 24,         # how long a visitor pass lasts
    "record_clips": False,
    "clip_seconds": 10,          # length of each clip (half before the face appears)
    "start_at_login": False,
    "pin_hash": "",
    "pin_salt": "",
    "backup_folder": "",
    "last_backup": 0.0,
}
# Choices offered by the - / + buttons
CHOICES = {
    "visit_minutes": [1, 2, 5, 10, 15, 20, 30, 45, 60, 90, 120],
    "keep_days": [1, 3, 7, 14, 30, 60, 90, 180, 365, 0],
    "confirm_seconds": [0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
    "auto_backup_days": [0, 1, 3, 7, 14, 30],
    "visitor_hours": [2, 4, 8, 12, 24, 48, 72],
    "clip_seconds": [6, 10, 20, 30],
}

values = dict(DEFAULTS)


def load():
    try:
        saved = json.loads(FILE.read_text())
    except (OSError, ValueError):
        return
    for key, default in DEFAULTS.items():
        if key in saved and isinstance(saved[key], type(default) if not isinstance(default, float) else (int, float)):
            values[key] = saved[key]
    if values["strictness"] not in STRICTNESS:
        values["strictness"] = "normal"


def save():
    FILE.write_text(json.dumps(values, indent=2))


def get(key):
    return values[key]


def set(key, value):  # noqa: A001
    values[key] = value
    save()


def reset():
    keep = {k: values[k] for k in ("backup_folder", "last_backup", "pin_hash", "pin_salt", "start_at_login")}
    values.clear()
    values.update(DEFAULTS, **keep)
    save()


def set_pin(pin):
    """Store a salted hash of the PIN (never the PIN itself). Empty PIN removes the lock."""
    if not pin:
        values["pin_hash"] = values["pin_salt"] = ""
    else:
        salt = os.urandom(16).hex()
        values["pin_salt"], values["pin_hash"] = salt, _hash(pin, salt)
    save()


def check_pin(pin):
    return bool(values["pin_hash"]) and hmac.compare_digest(_hash(pin, values["pin_salt"]), values["pin_hash"])


def _hash(pin, salt):
    return hashlib.pbkdf2_hmac("sha256", pin.encode(), bytes.fromhex(salt), 200_000).hex()


def threshold():
    return STRICTNESS[values["strictness"]]


def step(key, direction):
    """Next or previous choice for a - / + setting."""
    options = CHOICES[key]
    current = values[key]
    index = options.index(current) if current in options else min(
        range(len(options)), key=lambda i: abs((options[i] or 10 ** 6) - (current or 10 ** 6)))
    set(key, options[max(0, min(len(options) - 1, index + direction))])


load()
