"""Face Recognizer: watches every camera, names registered people and logs unknown visitors."""
import csv
import datetime
import math
import os
import queue
import re
import sqlite3
import threading
import subprocess
import sys
import time
import tkinter as tk
from tkinter import font as tkfont
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

import autostart
import cameras
import discovery
import settings
from engine import DETECTOR_MODEL, GROUPS, RECOGNIZER_MODEL, FaceEngine, FaceStore, to_percent
from glass import backdrop, glass, paste, rounded_mask, tint
from pathlib import Path

from paths import BUNDLE, DATA
from watcher import FRAME_H, FRAME_W, Watcher, thumbnail as face_photo

ICON = BUNDLE / "assets" / "icon.png"

START_W, START_H, MIN_W, MIN_H = 1240, 760, 1000, 640
GOOD_SAMPLES = 5
CAMERA_SETTINGS = "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"

TEXT, MUTED, ENTRY_BG, ORANGE_HEX = "#18181b", "#6b7280", "#ffffff", "#ea580c"
ON_DARK, ON_DARK_MUTED = "#ffffff", "#d4d4d8"
GREEN_HEX, RED_HEX, AMBER_HEX, GREY_HEX = "#16a34a", "#e11d48", "#d97706", "#9ca3af"
WHITE, NAVY, BLACK = (255, 255, 255), (252, 251, 250), (0, 0, 0)
ACCENT, GREEN, RED, AMBER = (26, 106, 255), (128, 222, 74), (133, 113, 251), (36, 191, 251)
GROUP_COLOUR = {"Visitor": "#d97706", "Blocked": "#e11d48"}
STATE = {"known": (GREEN, GREEN_HEX), "unknown": (RED, RED_HEX), "checking": (AMBER, AMBER_HEX)}

# Button styles: (fill colour, opacity, text colour)
PRIMARY = (ACCENT, 1.0, "#ffffff")
PLAIN = (BLACK, 0.05, TEXT)
DANGER = ((60, 50, 225), 0.95, "#ffffff")
SOFT_DANGER = ((225, 225, 255), 0.6, RED_HEX)
ROW = (BLACK, 0.025, TEXT)
ROW_ON = (ACCENT, 0.12, TEXT)
NAV = (WHITE, 0.0, TEXT)
NAV_ON = (ACCENT, 0.12, ORANGE_HEX)

PAGES = (("live", "Live", "Recognising faces as they appear"),
         ("people", "People", "Register and manage faces"),
         ("activity", "Activity", "Who was seen, on which camera, and when"),
         ("cameras", "Cameras", "Every camera that is on is watched at the same time"),
         ("settings", "Settings", "How the app records visits and keeps your data"))


def short(text, limit=22):
    return text if len(text) <= limit else text[:limit - 1] + "…"


def day_start():
    return datetime.datetime.combine(datetime.date.today(), datetime.time()).timestamp()


def when(ts):
    moment = datetime.datetime.fromtimestamp(ts)
    days = (datetime.date.today() - moment.date()).days
    if days == 0:
        return moment.strftime("Today %H:%M")
    if days == 1:
        return moment.strftime("Yesterday %H:%M")
    return moment.strftime("%d %b %H:%M")


def ago(ts):
    seconds = time.time() - ts
    if seconds < 60:
        return "Just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    return when(ts)


def hide_password(url):
    return re.sub(r"//([^:/@]+):[^@/]*@", r"//\1:••••@", url)


def load_font(size):
    for path in ("/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc",
                 "/Library/Fonts/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def draw_icon(image, kind, cx, cy, colour):
    colour = tuple(colour) + ((255,) if image.shape[2] == 4 and len(colour) == 3 else ())
    line = dict(color=colour, thickness=2, lineType=cv2.LINE_AA)
    if kind == "live":
        cv2.circle(image, (cx, cy), 9, **line)
        cv2.circle(image, (cx, cy), 3, colour, -1, cv2.LINE_AA)
    elif kind == "people":
        cv2.circle(image, (cx, cy - 4), 5, **line)
        cv2.ellipse(image, (cx, cy + 11), (9, 7), 0, 180, 360, **line)
    elif kind == "activity":
        points = [(cx - 11, cy), (cx - 5, cy), (cx - 2, cy - 8), (cx + 3, cy + 8), (cx + 6, cy), (cx + 11, cy)]
        for a, b in zip(points, points[1:]):
            cv2.line(image, a, b, **line)
    elif kind == "cameras":
        cv2.rectangle(image, (cx - 11, cy - 6), (cx + 3, cy + 6), **line)
        for a, b in (((cx + 3, cy - 2), (cx + 10, cy - 6)), ((cx + 10, cy - 6), (cx + 10, cy + 6)),
                     ((cx + 10, cy + 6), (cx + 3, cy + 2))):
            cv2.line(image, a, b, **line)
    elif kind == "settings":
        cv2.circle(image, (cx, cy), 5, **line)
        for angle in range(0, 360, 45):
            rad = np.radians(angle)
            a = (int(cx + 8 * np.cos(rad)), int(cy + 8 * np.sin(rad)))
            b = (int(cx + 11 * np.cos(rad)), int(cy + 11 * np.sin(rad)))
            cv2.line(image, a, b, color=colour, thickness=3, lineType=cv2.LINE_AA)
        cv2.circle(image, (cx, cy), 9, **line)
    else:  # expand: four corner brackets
        for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            corner = (cx + sx * 7, cy + sy * 7)
            cv2.line(image, corner, (corner[0] - sx * 5, corner[1]), **line)
            cv2.line(image, corner, (corner[0], corner[1] - sy * 5), **line)


class App:
    def __init__(self, root):
        self.root = root
        families = set(tkfont.families(root))
        self.family = next((f for f in ("Helvetica Neue", "Helvetica", "Segoe UI", "Arial", "DejaVu Sans")
                            if f in families), "TkDefaultFont")
        self.label_font = load_font(14)

        self.engine = FaceEngine()
        self.store = FaceStore()
        self.next_upkeep = 0.0  # history clean-up and automatic backups, checked hourly
        self.events = queue.Queue()
        self.visits = {}
        self.cameras, self.selected = cameras.load()
        self.watchers = [self.start_watcher(c) if c["enabled"] else None for c in self.cameras]

        self.page, self.form = "live", None
        self.person = self.sighting = None
        self.filter, self.offset = "all", 0
        self.message, self.retake, self.show_points = "", False, False
        self.full = False
        self.grid, self.tiles = False, []
        self.groups = {}
        self.locked = bool(settings.get("pin_hash"))
        self.settings_tab = "general"
        self.new_group, self.new_consent = "Member", False
        self.buttons, self.focus_entry = [], None
        self.status_key, self.shown_frame = None, None
        self.dirty, self.built_at, self.next_refresh = False, 0.0, 0.0
        self.size, self.pending_build, self.backdrop = (START_W, START_H), None, None

        root.title("Face Recognizer")
        self.logo = None
        if ICON.exists():
            self.window_icon = tk.PhotoImage(file=str(ICON)).subsample(8)  # 128 px
            root.iconphoto(True, self.window_icon)
            logo = cv2.imread(str(ICON), cv2.IMREAD_UNCHANGED)
            self.logo = cv2.resize(logo, (40, 40), interpolation=cv2.INTER_AREA)
        root.geometry(f"{START_W}x{START_H}")
        root.minsize(MIN_W, MIN_H)
        self.base_size = None
        self.canvas = tk.Canvas(root, highlightthickness=0, bg="#101826")
        self.canvas.pack(fill="both", expand=True)
        self.bg_item = self.canvas.create_image(0, 0, anchor="nw")
        self.video_item = self.canvas.create_image(0, 0, anchor="nw", state="hidden")
        self.name, self.url = tk.StringVar(), tk.StringVar()
        self.user, self.password, self.password2 = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.entries = {"name": self.make_entry(self.name), "url": self.make_entry(self.url),
                        "user": self.make_entry(self.user), "password": self.make_entry(self.password, True),
                        "password2": self.make_entry(self.password2, True)}
        self.found, self.target, self.task, self.stop_task = [], None, None, threading.Event()

        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Double-Button-1>", self.double_click)
        self.canvas.bind("<Motion>", self.motion)
        self.canvas.bind("<Configure>", self.resized)
        root.bind("<Escape>", self.escape)
        root.bind("<KeyPress-f>", lambda e: self.toggle_full() if self.focus_is_canvas() and not self.locked else None)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.tick()

    def start_watcher(self, camera):
        return Watcher(camera, lambda: self.store.gallery, self.events, cameras.open_camera(camera))

    def make_entry(self, variable, secret=False):
        entry = tk.Entry(self.root, textvariable=variable, font=(self.family, -14), bg=ENTRY_BG,
                         show="•" if secret else "",
                         fg=TEXT, insertbackground=TEXT, relief="flat", highlightthickness=1,
                         highlightbackground="#e4e4e7", highlightcolor="#ea580c")
        entry.bind("<Return>", lambda event: self.submit())
        window = self.canvas.create_window(0, 0, anchor="nw", window=entry, height=34, state="hidden")
        return entry, window

    def focus_is_canvas(self):
        return not isinstance(self.root.focus_get(), tk.Entry)

    # ---------- layout ----------
    def layout(self):
        w, h = self.size
        self.L, self.R, self.T, self.B = 96, w - 20, 74, h - 20
        side = 360 if w >= 1200 else 320
        self.sx, self.sw = self.R - side, side
        self.tbl = (self.L, self.T + 48, self.sx - 16 - self.L, self.B - self.T - 48)
        ph = side * 9 // 16
        self.preview = (self.sx, self.T, side, ph)
        self.fbox = (self.sx, self.T + ph + 14, side, self.B - self.T - ph - 14)
        self.fx, self.fw = self.fbox[0] + 18, side - 36
        self.rows = max(3, (self.tbl[3] - 60 - 50) // 50)
        self.rc = 272  # live: right column width
        if self.full:
            self.video_box = (14, 14, w - 28, h - 28)
        elif self.page == "live":
            self.video_box = (self.L, self.T, self.R - self.rc - 14 - self.L, self.B - self.T - 70 - 12)
        elif self.page in ("activity", "settings"):
            self.video_box = None
        else:
            self.video_box = self.preview

    def col(self, fraction):
        x, _, w, _ = self.tbl
        return int(x + 20 + fraction * (w - 40))

    # ---------- drawing helpers ----------
    def text(self, x, y, value, size=13, colour=TEXT, bold=False, anchor="nw", width=0, state="normal"):
        return self.canvas.create_text(x, y, text=value, fill=colour, anchor=anchor, width=width,
                                       font=(self.family, -size, "bold" if bold else "normal"),
                                       tags="ui", state=state)

    def dot(self, x, y, colour, size=8, state="normal"):
        return self.canvas.create_oval(x, y, x + size, y + size, fill=colour, outline="", tags="ui", state=state)

    def panel(self, box, radius=8, strength=0.85):
        glass(self.static, box, radius, strength=strength)

    def button(self, box, label, action, style=PLAIN, size=13, anchor="center"):
        colour, opacity, text_colour = style
        if opacity:
            glass(self.static, box, 10, colour, opacity, border=0.12 if opacity < 1 else 0.05)
        self.buttons.append((box, action))
        if label:
            x, y, w, h = box
            if anchor == "center":
                self.text(x + w // 2, y + h // 2, label, size, text_colour, True, "center")
            else:
                self.text(x + 14, y + h // 2, label, size, text_colour, True, "w")

    def entry_at(self, key, x, y, w):
        _, window = self.entries[key]
        self.canvas.coords(window, x, y)
        self.canvas.itemconfigure(window, width=w)
        self.used_entries.add(key)

    def thumbnail(self, blob, x, y, size):
        if not blob:
            return
        picture = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if picture is not None:
            paste(self.static, cv2.resize(picture, (size, size), interpolation=cv2.INTER_AREA), x, y, max(6, size // 4))

    def heading(self, value, y=None):
        self.text(self.fx, self.fbox[1] + 18 if y is None else y, value, 16, TEXT, True, width=self.fw)

    def camera_status(self, index):
        watcher = self.watchers[index]
        if watcher is None:
            return "Off", GREY_HEX
        if watcher.connected and watcher.frozen:
            return "Picture frozen", AMBER_HEX
        if watcher.connected:
            return "Online", GREEN_HEX
        return ("No access" if self.cameras[index]["url"] is None else "Connecting"), AMBER_HEX

    def to_photo(self, bgr):
        return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    # ---------- build the screen ----------
    def build(self):
        """Redraw everything that does not change from frame to frame."""
        self.pending_build = None
        self.layout()
        w, h = self.size
        self.canvas.delete("ui")
        self.buttons, self.live, self.used_entries, self.overlays = [], {}, set(), []
        if self.base_size != self.size:  # background only changes when the window is resized
            self.base = backdrop(w, h)
            glass(self.base, (6, 6, w - 12, h - 12), 8, NAVY, 0.55, border=0)
            self.base_size = self.size
        self.static = self.base.copy()
        self.groups = self.store.details()
        if self.locked:
            self.video_box = None
            self.build_lock()
        elif self.full:
            self.build_full()
        else:
            self.build_sidebar()
            self.build_header()
            getattr(self, "page_" + self.page)()
        if self.video_box:
            self.build_video_area()

        for key, (entry, window) in self.entries.items():
            self.canvas.itemconfigure(window, state="normal" if key in self.used_entries else "hidden")
        if self.focus_entry in self.used_entries:
            self.entries[self.focus_entry][0].focus_set()
        elif not self.used_entries:
            self.canvas.focus_set()
        self.focus_entry = None

        self.bg_photo = self.to_photo(self.static)
        self.canvas.itemconfigure(self.bg_item, image=self.bg_photo)
        if self.video_box:
            vw, vh = self.video_box[2:]
            self.video_alpha = rounded_mask(vw, vh, 8)
        self.shown_frame, self.dirty, self.built_at = None, False, time.monotonic()
        self.refresh(force=True)

    def build_lock(self):
        w, h = self.size
        box = (w // 2 - 190, h // 2 - 170, 380, 340)
        self.panel(box)
        x, y = box[0] + 30, box[1]
        if self.logo is not None:
            big = cv2.resize(cv2.imread(str(ICON), cv2.IMREAD_UNCHANGED), (64, 64), interpolation=cv2.INTER_AREA)
            region = self.static[y + 28:y + 92, w // 2 - 32:w // 2 + 32]
            alpha = big[:, :, 3:4].astype(np.uint16)
            region[:] = ((big[:, :, :3] * alpha + region * (255 - alpha)) // 255).astype(np.uint8)
        self.text(w // 2, y + 110, "Face Recognizer is locked", 17, TEXT, True, "n")
        self.text(w // 2, y + 138, "Cameras keep watching while locked.", 12, MUTED, anchor="n")
        self.entry_at("password", x, y + 176, 320)
        self.focus_entry = "password"
        self.button((x, y + 224, 320, 38), "Unlock", self.unlock, PRIMARY)
        self.text(w // 2, y + 280, self.message, 12, RED_HEX, anchor="n")

    def unlock(self):
        if settings.check_pin(self.password.get()):
            self.locked, self.message = False, ""
            self.store.audit("Unlocked")
        else:
            self.message = "Wrong PIN."
            self.store.audit("Wrong PIN entered")
        self.password.set("")
        self.build()

    def lock(self):
        if settings.get("pin_hash"):
            self.locked, self.full, self.form, self.message = True, False, None, ""
            self.password.set("")
            try:
                self.root.attributes("-fullscreen", False)
            except tk.TclError:
                pass
            self.build()

    def build_sidebar(self):
        cv2.line(self.static, (88, 18), (88, self.size[1] - 18), (230, 228, 226), 1)
        if self.logo is not None:
            region = self.static[26:66, 28:68]
            alpha = self.logo[:, :, 3:4].astype(np.uint16)
            region[:] = ((self.logo[:, :, :3] * alpha + region * (255 - alpha)) // 255).astype(np.uint8)
        else:
            cv2.circle(self.static, (48, 46), 14, ACCENT, -1, cv2.LINE_AA)
        for index, (key, label, _) in enumerate(PAGES):
            y = 82 + index * 64
            on = key == self.page
            self.button((22, y, 52, 56), "", lambda k=key: self.go(k), NAV_ON if on else NAV)
            draw_icon(self.static, key, 48, y + 22, ACCENT if on else (128, 114, 107))
            self.text(48, y + 45, label, 10, ORANGE_HEX if on else MUTED, on, "center")

    def build_header(self):
        _, title, subtitle = next(p for p in PAGES if p[0] == self.page)
        self.text(self.L, 22, title, 22, TEXT, True)
        self.text(self.L, 50, subtitle, 12, MUTED)
        pill = (self.R - 230, 26, 230, 32)
        self.panel(pill)
        if settings.get("pin_hash"):
            self.button((pill[0] - 78, 26, 68, 32), "Lock", self.lock, PLAIN, 12)
        self.live["status_dot"] = self.dot(pill[0] + 16, 38, GREEN_HEX)
        self.live["status"] = self.text(pill[0] + 32, 42, "", 12, TEXT, True, "w")

    def build_video_area(self):
        x, y, w, h = self.video_box
        glass(self.static, self.video_box, 8, (30, 27, 24), 0.92, border=0)
        if self.page == "live" or self.full:
            size = 32
            if self.full:
                self.overlay((x + w - 150, y + 14, 136, 34), "Exit full screen", self.toggle_full)
                name = short(self.cameras[self.selected]["name"], 24)
                self.overlay((x + 14, y + 14, 34, 34), "‹", lambda: self.step_camera(-1))
                self.overlay((x + 54, y + 14, 220, 34), name, lambda: None)
                self.overlay((x + 280, y + 14, 34, 34), "›", lambda: self.step_camera(1))
                self.overlay((x + 14, y + h - 48, 330, 34), "", lambda: None)
                self.live["full_stats"] = self.text(x + 30, y + h - 31, "", 13, ON_DARK, True, "w")
            else:
                self.overlay((x + w - size - 12, y + 12, size, size), "", self.toggle_full, icon=True)
        watcher = self.watchers[self.selected]
        if watcher and watcher.connected:
            return
        if self.grid and (self.page == "live" or self.full) and any(w and w.connected for w in self.watchers):
            return
        camera = self.cameras[self.selected]
        big = h > 300
        cx, top = x + w // 2, y + h // 2 - (70 if big else 62)
        if watcher is None:
            title, note = f"{short(camera['name'])} is turned off", "Turn it on to watch for faces."
            actions = [("Turn on", self.toggle_enabled, PRIMARY)]
        elif camera["url"] is None:
            title, note = "Camera access is needed", "Allow camera access for this app (or your terminal)."
            actions = [("Allow camera", self.request_camera, PRIMARY)]
            if sys.platform == "darwin":
                actions.append(("Open camera settings", self.open_settings, (WHITE, 0.15, ON_DARK)))
        else:
            title, note = f"Connecting to {short(camera['name'])}…", "Check the address, password and network."
            actions = [("Show another camera", lambda: self.go("cameras"), (WHITE, 0.15, ON_DARK))]
        self.text(cx, top, title, 17 if big else 14, ON_DARK, True, "n")
        self.text(cx, top + (28 if big else 22), note, 12, ON_DARK_MUTED, False, "n")
        for index, (label, action, style) in enumerate(actions):
            self.button((cx - 95, top + (62 if big else 48) + index * 42, 190, 34), label, action, style)

    def overlay(self, box, label, action, icon=False):
        """A control drawn on top of the video (also when there is no picture)."""
        self.overlays.append((box, icon))
        glass(self.static, box, 12, (0, 0, 0), 0.55, border=0.1)
        if icon:
            draw_icon(self.static, "expand", box[0] + box[2] // 2, box[1] + box[3] // 2, WHITE)
        self.buttons.append((box, action))
        if label:
            self.text(box[0] + box[2] // 2, box[1] + box[3] // 2, label, 13, ON_DARK, True, "center")

    def build_full(self):
        self.live["status"] = self.live["status_dot"] = None

    def table(self, *columns):
        self.panel(self.tbl)
        x, y, w, _ = self.tbl
        glass(self.static, (x + 12, y + 12, w - 24, 32), 8, WHITE, 0.06, border=0)
        for title, fraction in columns:
            self.text(self.col(fraction), y + 28, title, 11, MUTED, True, "w")

    def pager(self, count):
        pages = max(1, -(-count // self.rows))
        self.offset = max(0, min(self.offset, pages - 1))
        x, y, w, h = self.tbl
        if pages > 1:
            bottom = y + h - 44
            self.button((x + 12, bottom, 80, 30), "‹ Prev", lambda: self.turn(-1), size=12)
            self.text(x + w // 2, bottom + 15, f"Page {self.offset + 1} of {pages}", 12, MUTED, anchor="center")
            self.button((x + w - 92, bottom, 80, 30), "Next ›", lambda: self.turn(1), size=12)
        return self.offset * self.rows

    def row(self, index, selected, action):
        x, y, w, _ = self.tbl
        top = y + 54 + index * 50
        self.button((x + 12, top, w - 24, 44), "", action, ROW_ON if selected else ROW)
        return top + 22

    def toolbar_count(self, value):
        self.text(self.tbl[0] + self.tbl[2], self.T + 17, value, 12, MUTED, anchor="e")

    # ---------- Live ----------
    def page_live(self):
        camera = self.cameras[self.selected]
        vx, vy, vw, vh = self.video_box
        cards = (("view", "In view"), ("known", "Recognised"), ("unknown", "Unknown"),
                 ("today", "Unknown today"))
        cw = (vw - 3 * 12) // 4
        top = self.B - 70
        for index, (key, label) in enumerate(cards):
            x = vx + index * (cw + 12)
            self.panel((x, top, cw, 70), 14)
            self.text(x + 14, top + 12, label, 11, MUTED, True)
            self.live[key] = self.text(x + 14, top + 30, "0", 24, RED_HEX if key == "today" else TEXT, True)

        rx = self.R - self.rc
        shown = self.cameras[:5]
        cam_h = 46 + 34 * len(shown) + 8
        self.panel((rx, self.T, self.rc, cam_h))
        self.text(rx + 16, self.T + 14, "Cameras", 14, TEXT, True)
        self.button((rx + self.rc - 64, self.T + 10, 50, 24), "All ›", lambda: self.go("cameras"), PLAIN, 11)
        if len(self.cameras) > 1:
            self.button((rx + self.rc - 128, self.T + 10, 58, 24), "Single" if self.grid else "Grid",
                        self.toggle_grid, ROW_ON if self.grid else PLAIN, 11)
        for index, item in enumerate(shown):
            y = self.T + 44 + index * 34
            self.button((rx + 10, y, self.rc - 20, 30), "", lambda n=index: self.select_camera(n, single=True),
                        ROW_ON if index == self.selected and not self.grid else ROW)
            self.dot(rx + 22, y + 11, self.camera_status(index)[1])
            self.text(rx + 38, y + 15, short(item["name"], 26), 12, TEXT, index == self.selected, "w")

        py = self.T + cam_h + 14
        self.panel((rx, py, self.rc, self.B - py))
        self.text(rx + 16, py + 14, "In view now", 14, TEXT, True)
        slots = max(1, (self.B - py - 100) // 46)
        self.live["rows"] = []
        for index in range(slots):
            y = py + 46 + index * 46
            self.live["rows"].append((self.dot(rx + 18, y + 5, GREEN_HEX, state="hidden"),
                                      self.text(rx + 34, y, "", 13, TEXT, True, state="hidden"),
                                      self.text(rx + 34, y + 19, "", 11, MUTED, state="hidden"),
                                      self.text(rx + self.rc - 16, y + 2, "", 13, TEXT, True, "ne", state="hidden")))
        self.live["empty"] = self.text(rx + 16, py + 46, "No faces in view", 12, MUTED)
        self.live["more"] = self.text(rx + 16, self.B - 76, "", 11, MUTED)
        self.button((rx + 14, self.B - 50, self.rc - 104, 36), "+  Register", self.start_register, PRIMARY)
        self.button((self.R - 84, self.B - 50, 70, 36), "Points", self.toggle_points,
                    ROW_ON if self.show_points else PLAIN, 12)

    # ---------- People ----------
    def page_people(self):
        people, last = self.store.people(), self.store.last_seen()
        self.button((self.L, self.T, 180, 34), "+  Register person", self.start_register, PRIMARY)
        self.toolbar_count(f"{len(people)} registered")
        self.table(("Name", 0), ("Group", 0.34), ("Samples", 0.5), ("Last seen", 0.7))
        first = self.pager(len(people))
        for index, (name, count) in enumerate(people[first:first + self.rows]):
            y = self.row(index, self.form and name == self.person, lambda n=name: self.open_person(n))
            ready = count >= GOOD_SAMPLES
            group = self.groups.get(name, ("Member", None, False))[0]
            self.text(self.col(0), y, short(name, 22), 13, TEXT, True, "w")
            self.text(self.col(0.34), y, group, 12, GROUP_COLOUR.get(group, MUTED), group != "Member", "w")
            self.text(self.col(0.5), y, str(count), 13, TEXT, anchor="w")
            self.text(self.col(0.5) + 22, y, "Ready" if ready else "Add more", 11,
                      GREEN_HEX if ready else AMBER_HEX, True, "w")
            seen = f"{ago(last[name][0])} · {short(last[name][1], 12)}" if name in last else "Not seen yet"
            self.text(self.col(0.7), y, seen, 12, MUTED, anchor="w")
            self.text(self.col(1), y, "›", 18, MUTED, anchor="e")
        if not people:
            self.empty("No one is registered yet", "Click Register person to add the first face.")
        self.panel(self.fbox)
        if self.form is None:
            self.heading("Tip")
            self.text(self.fx, self.fbox[1] + 50, "Click a person to add samples, retake, rename or delete them.\n\n"
                      "To register someone, make sure only they are in the preview, then capture 5 to 10 "
                      "samples from slightly different angles.", 12, MUTED, width=self.fw)
        else:
            getattr(self, "form_" + self.form)()

    def empty(self, title, note):
        x, y, w, h = self.tbl
        self.text(x + w // 2, y + h // 2 - 12, title, 14, TEXT, True, "center")
        self.text(x + w // 2, y + h // 2 + 12, note, 12, MUTED, anchor="center")

    def bottom_button(self, label, action):
        self.button((self.fx, self.B - 50, self.fw, 34), label, action)

    def form_capture(self):
        top = self.fbox[1]
        if self.person:
            self.heading("Retake samples" if self.retake else "Add samples")
            self.text(self.fx, top + 48, short(self.person, 26), 18, TEXT, True)
            shift = 0
        else:
            self.heading("Register person")
            self.text(self.fx, top + 46, "Name", 11, MUTED, True)
            self.entry_at("name", self.fx, top + 64, self.fw)
            third = (self.fw - 12) // 3
            for n, group in enumerate(GROUPS):
                self.button((self.fx + n * (third + 6), top + 106, third, 30), group,
                            lambda g=group: self.pick_group(g), PRIMARY if group == self.new_group else PLAIN, 12)
            mark = "☑" if self.new_consent else "☐"
            self.button((self.fx, top + 142, self.fw, 30), f"{mark}  This person agreed to be registered",
                        self.toggle_consent, ROW_ON if self.new_consent else PLAIN, 12, anchor="w")
            shift = 76
        self.button((self.fx, top + 110 + shift, self.fw, 36), "Capture sample", self.capture, PRIMARY)
        count = dict(self.store.people()).get(self.person, 0)
        glass(self.static, (self.fx, top + 158 + shift, self.fw, 6), 3, BLACK, 0.08, border=0)
        filled = self.fw * min(count, GOOD_SAMPLES) // GOOD_SAMPLES
        if filled:
            glass(self.static, (self.fx, top + 158 + shift, filled, 6), 3, GREEN, 1.0, border=0)
        self.text(self.fx, top + 172 + shift, self.message, 12, MUTED, width=self.fw)
        if not shift:
            self.text(self.fx, top + 212, "Look straight, then slightly left, right, up and down.", 11, MUTED,
                      width=self.fw)
        self.sample_strip(top + 240 + shift, self.B - 60)
        self.bottom_button("Done", self.close_form)

    def form_person(self):
        top = self.fbox[1]
        count = dict(self.store.people()).get(self.person, 0)
        last = self.store.last_seen().get(self.person)
        self.heading(short(self.person, 26))
        seen = f"last seen {ago(last[0]).lower()} on {short(last[1], 18)}" if last else "not seen yet"
        group, expires, consent = self.groups.get(self.person, ("Member", None, False))
        extra = f"  ·  pass ends {when(expires).lower()}" if expires else ""
        self.text(self.fx, top + 44, f"{count} samples  ·  {seen}{extra}", 12, MUTED, width=self.fw)
        half = (self.fw - 8) // 2
        self.button((self.fx, top + 74, half, 34), f"Group: {group}  ›", self.cycle_group,
                    (RED, 0.12, RED_HEX) if group == "Blocked" else PLAIN, 12)
        self.button((self.fx + half + 8, top + 74, half, 34), "Consent: yes" if consent else "Consent: not recorded",
                    self.toggle_person_consent, ROW_ON if consent else PLAIN, 12)
        top += 44
        for index, (label, action, style) in enumerate((
                ("Add more samples", lambda: self.start_capture(False), PRIMARY),
                ("Retake all samples", lambda: self.start_capture(True), PLAIN),
                ("Rename", self.start_rename, PLAIN),
                ("Delete person", lambda: self.open_form("delete"), SOFT_DANGER))):
            self.button((self.fx, top + 74 + index * 44, self.fw, 36), label, action, style)
        self.sample_strip(top + 254, self.B - 60, removable=True)
        self.bottom_button("Close", self.close_form)

    def sample_strip(self, y, bottom, removable=False):
        """Photos of the saved samples. Click one to remove it."""
        samples = self.store.samples(self.person) if self.person else []
        if not samples or bottom - y < 70:
            return
        self.text(self.fx, y, "Samples" + ("  ·  click one to remove it" if removable else ""), 11, MUTED, True)
        size, gap = 46, 8
        per_row = max(1, (self.fw + gap) // (size + gap))
        rows = max(1, (bottom - y - 20) // (size + gap))
        for index, (sample_id, photo) in enumerate(samples[:per_row * rows]):
            x = self.fx + (index % per_row) * (size + gap)
            top = y + 20 + (index // per_row) * (size + gap)
            if photo:
                self.thumbnail(photo, x, top, size)
            else:
                glass(self.static, (x, top, size, size), 8, BLACK, 0.08, border=0)
            if removable:
                self.buttons.append(((x, top, size, size), lambda s=sample_id: self.remove_sample(s)))

    def remove_sample(self, sample_id):
        if messagebox.askyesno("Remove sample", "Remove this sample?"):
            self.store.delete_sample(sample_id)
            self.build()

    def form_rename(self):
        top = self.fbox[1]
        self.heading("Rename")
        self.text(self.fx, top + 46, "New name", 11, MUTED, True)
        self.entry_at("name", self.fx, top + 64, self.fw)
        self.button((self.fx, top + 110, self.fw, 36), "Save", self.rename, PRIMARY)
        self.text(self.fx, top + 158, self.message, 12, RED_HEX, width=self.fw)
        self.bottom_button("Cancel", lambda: self.open_form("person"))

    def form_delete(self):
        top = self.fbox[1]
        self.heading("Delete person?")
        self.text(self.fx, top + 48, f"This removes {self.person}, their face samples and their activity "
                  "history. It cannot be undone.", 12, TEXT, width=self.fw)
        self.button((self.fx, top + 112, self.fw, 36), "Yes, delete", self.delete, DANGER)
        self.button((self.fx, top + 156, self.fw, 36), "Cancel", lambda: self.open_form("person"))

    # ---------- Activity ----------
    def page_activity(self):
        for index, (key, label) in enumerate((("all", "All"), ("unknown", "Unknown"), ("known", "Recognised"))):
            self.button((self.L + index * 94, self.T, 88, 34), label, lambda k=key: self.set_filter(k),
                        PRIMARY if key == self.filter else PLAIN, 12)
        x, _, w, _ = self.tbl
        self.button((x + w - 246, self.T, 118, 34), "Export CSV", self.export_attendance, PLAIN, 12)
        self.button((x + w - 120, self.T, 120, 34), "Clear history", lambda: self.open_form("clear"), SOFT_DANGER, 12)
        self.table(("Who", 0), ("Camera", 0.38), ("Seen", 0.62), ("Match", 0.88))
        first = self.pager(self.store.count_sightings(self.filter))
        records = self.store.sightings(self.filter, first, self.rows)
        for index, (sid, camera, person, score, seen, _, thumb) in enumerate(records):
            y = self.row(index, sid == self.sighting, lambda s=sid: self.open_sighting(s))
            self.thumbnail(thumb, self.col(0), y - 16, 32)
            blocked = person and self.groups.get(person, ("",))[0] == "Blocked"
            self.text(self.col(0) + 42, y, (short(person, 14) + (" · Blocked" if blocked else "")) if person
                      else "Unknown", 13, RED_HEX if blocked or not person else TEXT, True, "w")
            self.text(self.col(0.38), y, short(camera, 18), 12, TEXT, anchor="w")
            self.text(self.col(0.62), y, when(seen), 12, MUTED, anchor="w")
            self.text(self.col(0.88), y, f"{to_percent(score)}%" if person else "–", 12, TEXT, anchor="w")
        if not records:
            self.empty("Nothing logged yet", "A face is logged after about a second in view of any camera.")

        unknown, known = self.store.totals(day_start())
        half = (self.sw - 12) // 2
        for index, (label, value, colour) in enumerate((("Unknown today", unknown, RED_HEX),
                                                        ("Recognised today", known, GREEN_HEX))):
            cx = self.sx + index * (half + 12)
            self.panel((cx, self.T, half, 70), 14)
            self.text(cx + 14, self.T + 12, label, 11, MUTED, True)
            self.text(cx + 14, self.T + 30, str(value), 24, colour, True)
        top = self.T + 84
        self.panel((self.sx, top, self.sw, self.B - top))
        if self.form == "clear":
            self.heading("Clear all history?", top + 18)
            self.text(self.fx, top + 52, "This deletes every logged visit, including the face pictures of unknown "
                      "visitors. Registered people are kept.", 12, TEXT, width=self.fw)
            self.button((self.fx, top + 120, self.fw, 36), "Yes, clear history", self.clear_history, DANGER)
            self.button((self.fx, top + 164, self.fw, 36), "Cancel", self.close_form)
        elif self.sighting and self.store.sighting(self.sighting):
            self.activity_detail(top)
        else:
            self.sighting = None
            self.activity_by_camera(top)

    def activity_by_camera(self, top):
        self.heading("Unknown visits by camera", top + 18)
        glass(self.static, (self.sx + 12, top + 50, self.sw - 24, 28), 8, WHITE, 0.06, border=0)
        right = self.sx + self.sw - 24
        for title, x, anchor in (("Camera", self.fx, "w"), ("Today", right - 70, "e"), ("Total", right, "e")):
            self.text(x, top + 64, title, 11, MUTED, True, anchor)
        stats = self.store.camera_stats(day_start())
        names = [c["name"] for c in self.cameras]
        names += [name for name in stats if name not in names]
        for index, name in enumerate(names[:max(1, (self.B - top - 160) // 32)]):
            y = top + 98 + index * 32
            today, total, _ = stats.get(name, (0, 0, 0))
            self.text(self.fx, y, short(name, 24), 12, TEXT, True, "w")
            self.text(right - 70, y, str(today), 13, RED_HEX if today else MUTED, True, "e")
            self.text(right, y, str(total), 12, TEXT, False, "e")
        self.text(self.fx, self.B - 56, f"A visit is the same face on the same camera within {settings.get('visit_minutes')} minutes. " +
                  (f"History older than {settings.get('keep_days')} days is deleted." if settings.get("keep_days")
                   else "History is kept until you clear it."), 11, MUTED, width=self.fw)

    def activity_detail(self, top):
        sid, camera, person, score, first, last, thumb = self.store.sighting(self.sighting)
        self.thumbnail(thumb, self.fx, top + 18, 92)
        tx = self.fx + 106
        self.text(tx, top + 20, person or "Unknown person", 16, TEXT if person else RED_HEX, True, width=self.fw - 106)
        self.text(tx, top + 46, f"Camera: {short(camera, 20)}", 12, MUTED)
        self.text(tx, top + 66, f"First seen: {when(first)}", 12, MUTED)
        self.text(tx, top + 86, f"Last seen: {when(last)}", 12, MUTED)
        if person:
            self.text(self.fx, top + 132, f"Match: {to_percent(score)}%", 13, TEXT, True)
            self.text(self.fx, top + 160, self.message, 12, GREEN_HEX, width=self.fw)
        else:
            self.text(self.fx, top + 126, "Know who this is? Type their name to register them from this face. "
                      "Use an existing name to add it to that person.", 11, MUTED, width=self.fw)
            self.entry_at("name", self.fx, top + 172, self.fw)
            self.button((self.fx, top + 216, self.fw, 36), "Register from this face", self.register_sighting, PRIMARY)
            self.text(self.fx, top + 262, self.message, 12, RED_HEX, width=self.fw)
        clip = self.store.clip(sid)
        if clip:
            self.button((self.fx, self.B - 138, self.fw, 34), "▶  Play video clip", lambda: self.open_path(clip),
                        PLAIN, 12)
        self.button((self.fx, self.B - 94, self.fw, 34), "Delete this record", self.delete_sighting, SOFT_DANGER)
        self.bottom_button("Back", self.close_form)

    # ---------- Cameras ----------
    def page_cameras(self):
        self.button((self.L, self.T, 200, 34), "Find cameras on Wi-Fi", self.start_find, PRIMARY)
        self.button((self.L + 210, self.T, 150, 34), "+  Add by address", self.start_add_camera, PLAIN)
        self.toolbar_count(f"{len(self.cameras)} cameras")
        self.table(("Name", 0), ("Type", 0.36), ("Status", 0.52), ("Unknown today", 0.76))
        stats = self.store.camera_stats(day_start())
        first = self.pager(len(self.cameras))
        for index, camera in enumerate(self.cameras[first:first + self.rows]):
            number = first + index
            y = self.row(index, number == self.selected and self.form is None, lambda n=number: self.select_camera(n))
            status, colour = self.camera_status(number)
            self.text(self.col(0), y, short(camera["name"], 22), 13, TEXT, True, "w")
            self.text(self.col(0.36), y, "Built-in" if camera["url"] is None else "Wi-Fi", 12, TEXT, anchor="w")
            self.dot(self.col(0.52), y - 4, colour)
            self.text(self.col(0.52) + 14, y, status, 12, colour, True, "w")
            today = stats.get(camera["name"], (0, 0, 0))[0]
            self.text(self.col(0.76), y, str(today), 13, RED_HEX if today else MUTED, True, "w")

        self.panel(self.fbox)
        if self.form in ("add_camera", "find", "connect"):
            getattr(self, "form_" + self.form)()
            return
        top, camera = self.fbox[1], self.cameras[self.selected]
        local = camera["url"] is None
        self.heading(short(camera["name"], 26))
        self.text(self.fx, top + 44, "Built-in camera" if local else hide_password(camera["url"]), 11, MUTED, width=self.fw)
        status, colour = self.camera_status(self.selected)
        self.dot(self.fx, top + 78, colour)
        self.text(self.fx + 14, top + 82, status, 12, colour, True, "w")
        self.button((self.fx, top + 104, self.fw, 36), "Show on Live", lambda: self.go("live"), PRIMARY)
        self.button((self.fx, top + 148, self.fw, 36),
                    "Turn camera off" if self.watchers[self.selected] else "Turn camera on", self.toggle_enabled)
        if not local:
            self.button((self.fx, top + 192, self.fw, 36), "Remove camera", self.remove_camera, SOFT_DANGER)
        self.text(self.fx, self.B - 50, "Cameras that are on are watched even when not shown.", 11, MUTED, width=self.fw)

    def form_add_camera(self):
        top = self.fbox[1]
        self.heading("Add Wi-Fi camera")
        self.text(self.fx, top + 46, "Name, for example Front door", 11, MUTED, True)
        self.entry_at("name", self.fx, top + 64, self.fw)
        self.text(self.fx, top + 106, "Stream address", 11, MUTED, True)
        self.entry_at("url", self.fx, top + 124, self.fw)
        self.text(self.fx, top + 164, "rtsp://user:password@192.168.1.50:554/stream1", 10, MUTED)
        self.button((self.fx, top + 186, self.fw, 36), "Save and connect", self.add_camera, PRIMARY)
        self.text(self.fx, top + 232, self.message, 12, RED_HEX, width=self.fw)
        self.bottom_button("Cancel", self.close_form)

    def form_find(self):
        top = self.fbox[1]
        self.heading("Cameras on your Wi-Fi")
        if self.task and self.task[0] == "scan":
            self.text(self.fx, top + 50, "Searching your network…\nThis takes about 5 to 10 seconds.",
                      12, MUTED, width=self.fw)
            self.bottom_button("Cancel", self.close_form)
            return
        added = " ".join(c["url"] or "" for c in self.cameras)
        slots = max(1, (self.B - 50 - top - 120) // 44)
        if self.found:
            self.text(self.fx, top + 44, f"Found {len(self.found)}. Click one to connect.", 12, MUTED)
            for index, item in enumerate(self.found[:slots]):
                y = top + 70 + index * 44
                exists = f"@{item['ip']}:" in added or f"//{item['ip']}:" in added
                label = item["name"] or ("ONVIF camera" if item["onvif"] else "Camera")
                self.button((self.fx, y, self.fw, 38), "", lambda c=item: self.open_target(c),
                            ROW_ON if exists else ROW)
                self.text(self.fx + 12, y + 19, short(label, 20), 13, TEXT, True, "w")
                self.text(self.fx + self.fw - 12, y + 19, "Added" if exists else item["ip"], 11,
                          GREEN_HEX if exists else MUTED, False, "e")
        else:
            self.text(self.fx, top + 44, self.message or "No cameras found. Check that the camera is on, "
                      "on the same Wi-Fi, and has RTSP or ONVIF turned on in its own app.", 12, MUTED, width=self.fw)
        y = self.B - 94
        self.button((self.fx, y, (self.fw - 8) // 2, 34), "Search again", self.start_find)
        self.button((self.fx + (self.fw + 8) // 2, y, (self.fw - 8) // 2, 34), "Enter address",
                    self.start_add_camera)
        self.bottom_button("Close", self.close_form)

    def form_connect(self):
        top, item = self.fbox[1], self.target
        self.heading(short(item["name"] or "Camera", 26))
        self.text(self.fx, top + 42, f"{item['ip']}  ·  port {item['port']}", 11, MUTED)
        fields = (("Name", "name"), ("Username (leave empty if none)", "user"), ("Password", "password"))
        for index, (label, key) in enumerate(fields):
            y = top + 66 + index * 60
            self.text(self.fx, y, label, 11, MUTED, True)
            self.entry_at(key, self.fx, y + 18, self.fw)
        y = top + 252
        if self.task and self.task[0] == "connect":
            self.text(self.fx, y, "Trying common stream addresses… this can take up to a minute.",
                      12, MUTED, width=self.fw)
        else:
            self.button((self.fx, y, self.fw, 36), "Connect", self.connect_target, PRIMARY)
            self.text(self.fx, y + 46, self.message, 12, RED_HEX, width=self.fw)
        self.bottom_button("Back", self.start_find_list)

    # ---------- Settings ----------
    def page_settings(self):
        x, y, w = self.L, self.T, self.sx - 16 - self.L
        pin = bool(settings.get("pin_hash"))
        tabs = {
            "general": (
                ("visit_minutes", "Count as a new visit after",
                 "The same face on the same camera within this time is one visit.", lambda v: f"{v} min"),
                ("keep_days", "Keep activity history for", "Older visits, photos and clips are deleted.",
                 lambda v: "Forever" if v == 0 else f"{v} day{'s' if v != 1 else ''}"),
                ("confirm_seconds", "Log a face after", "How long a face must stay in view before it is logged.",
                 lambda v: f"{v:g} sec"),
                ("strictness", "Match strictness",
                 "Strict: fewer wrong names, more Unknowns. Relaxed: the opposite.", "strict"),
                ("visitor_hours", "Visitor pass lasts", "Visitors are deleted automatically after this.",
                 lambda v: f"{v} hours"),
                ("mirror_local", "Mirror the Mac camera", "Show the built-in camera like a mirror.", "toggle"),
            ),
            "recording": (
                ("record_clips", "Record video clips", "Save a short clip each time a face is logged "
                 "(stored with the data, deleted with history).", "toggle"),
                ("clip_seconds", "Clip length", "Half of the clip is from before the face appeared.",
                 lambda v: f"{v} sec"),
                ("save_unknown_photos", "Save photos of unknown visitors",
                 "Needed to register someone later from Activity.", "toggle"),
            ),
            "security": (
                ("pin", "App lock", "Ask for a PIN to open the app or after clicking Lock.",
                 [("Change PIN" if pin else "Set PIN", self.set_pin, PRIMARY if not pin else PLAIN)]
                 + ([("Remove", self.remove_pin, SOFT_DANGER)] if pin else [])),
                ("start_at_login", "Start when the computer starts", "Opens the app automatically after login.",
                 "toggle"),
                ("sign", "Notice sign", "A printable sign telling people that face recognition is in use.",
                 [("Save sign", self.save_sign, PLAIN)]),
                ("audit", "Activity log of the app", "Who unlocked, registered, deleted or exported, and when.",
                 [("Export CSV", self.export_audit, PLAIN)]),
            ),
        }
        self.panel((x, y, w, self.B - y))
        for n, (key, label) in enumerate((("general", "General"), ("recording", "Recording"),
                                          ("security", "Privacy & security"))):
            self.button((x + 20 + n * 150, y + 16, 142, 32), label, lambda k=key: self.set_tab(k),
                        PRIMARY if key == self.settings_tab else PLAIN, 12)
        if self.settings_tab == "security" and self.form in ("pin", "pin_remove"):
            self.pin_form(x, y, w)
            self.button((x + 20, self.B - 50, 160, 34), "Reset to defaults", self.reset_settings, PLAIN, 12)
            self.settings_data_panel(y)
            return
        for index, (key, label, note, kind) in enumerate(tabs[self.settings_tab]):
            top = y + 68 + index * 66
            if index:
                cv2.line(self.static, (x + 20, top - 8), (x + w - 20, top - 8), (232, 230, 228), 1)
            self.text(x + 20, top + 4, label, 13, TEXT, True)
            self.text(x + 20, top + 25, note, 11, MUTED, width=w - 330)
            right = x + w - 20
            if callable(kind):
                self.button((right - 180, top + 4, 36, 34), "−", lambda k=key: self.change(k, -1), PLAIN, 16)
                self.text(right - 90, top + 21, kind(settings.get(key)), 13, TEXT, True, "center")
                self.button((right - 36, top + 4, 36, 34), "+", lambda k=key: self.change(k, 1), PLAIN, 16)
            elif kind == "strict":
                for n, option in enumerate(("relaxed", "normal", "strict")):
                    self.button((right - 252 + n * 86, top + 4, 80, 34), option.capitalize(),
                                lambda o=option: self.change_value("strictness", o),
                                PRIMARY if settings.get(key) == option else PLAIN, 12)
            elif kind == "toggle":
                value = settings.get(key)
                self.button((right - 80, top + 4, 80, 34), "On" if value else "Off",
                            lambda k=key: self.change_value(k, not settings.get(k)), PRIMARY if value else PLAIN, 12)
            else:
                bx = right
                for text, action, style in reversed(kind):
                    bw = 110
                    bx -= bw
                    self.button((bx, top + 4, bw, 34), text, action, style, 12)
                    bx -= 8
        if self.settings_tab == "security":
            self.text(x + 20, y + 68 + 4 * 66 + 6, self.message, 12,
                      GREEN_HEX if self.message.startswith("Saved") else RED_HEX, width=w - 40)
        self.button((x + 20, self.B - 50, 160, 34), "Reset to defaults", self.reset_settings, PLAIN, 12)

        self.settings_data_panel(y)

    def settings_data_panel(self, y):
        """Right-hand panel on Settings: data counts and backups."""
        self.panel((self.sx, y, self.sw, self.B - y))
        fx, fw = self.sx + 18, self.sw - 36
        self.text(fx, y + 18, "Data and backup", 16, TEXT, True)
        people, samples, visits = self.store.counts()
        self.text(fx, y + 48, f"{people} people  ·  {samples} samples  ·  {visits} logged visits", 12, MUTED)
        self.button((fx, y + 78, fw, 36), "Back up now", lambda: self.backup(ask=True), PRIMARY)
        folder = settings.get("backup_folder")
        self.text(fx, y + 132, "Backup folder", 11, MUTED, True)
        self.text(fx, y + 150, folder or "Not chosen yet", 12, TEXT if folder else MUTED, width=fw)
        self.button((fx, y + 184, fw, 34), "Choose folder", self.choose_backup_folder, PLAIN, 12)
        self.text(fx, y + 236, "Automatic backup", 13, TEXT, True)
        days = settings.get("auto_backup_days")
        self.text(fx, y + 256, "Saves a copy to the backup folder. The last 5 are kept.", 11, MUTED, width=fw - 170)
        self.button((fx + fw - 160, y + 236, 34, 32), "−", lambda: self.change("auto_backup_days", -1), PLAIN, 16)
        self.text(fx + fw - 80, y + 252, "Off" if days == 0 else f"Every {days} d", 12, TEXT, True, "center")
        self.button((fx + fw - 34, y + 236, 34, 32), "+", lambda: self.change("auto_backup_days", 1), PLAIN, 16)
        last = settings.get("last_backup")
        self.text(fx, y + 300, f"Last backup: {when(last)}" if last else "No backup made yet", 12, MUTED)
        if self.message.startswith(("Saved backup", "Backup failed")):
            self.text(fx, y + 324, self.message, 12, GREEN_HEX if self.message.startswith("Saved") else RED_HEX,
                      width=fw)
        self.button((fx, self.B - 50, fw, 34), "Open data folder", self.open_data_folder, PLAIN, 12)

    def set_tab(self, tab):
        self.settings_tab, self.message, self.form = tab, "", None
        self.build()

    def set_pin(self):
        self.password.set("")
        self.password2.set("")
        self.message, self.focus_entry = "", "password"
        self.open_form("pin")

    def remove_pin(self):
        self.password.set("")
        self.message, self.focus_entry = "", "password"
        self.open_form("pin_remove")

    def pin_form(self, x, y, w):
        """PIN fields shown inside the Privacy & security tab (no pop-up windows)."""
        removing = self.form == "pin_remove"
        self.text(x + 20, y + 72, "Remove the app lock" if removing else "Set a PIN for the app lock", 15, TEXT, True)
        self.text(x + 20, y + 104, "Current PIN" if removing else "New PIN (at least 4 characters)", 11, MUTED, True)
        self.entry_at("password", x + 20, y + 122, 280)
        if removing:
            buttons_y = y + 172
        else:
            self.text(x + 20, y + 168, "Type it again", 11, MUTED, True)
            self.entry_at("password2", x + 20, y + 186, 280)
            buttons_y = y + 236
        self.button((x + 20, buttons_y, 136, 36), "Remove lock" if removing else "Save PIN",
                    self.confirm_remove_pin if removing else self.save_pin, DANGER if removing else PRIMARY, 12)
        self.button((x + 164, buttons_y, 136, 36), "Cancel", self.close_form, PLAIN, 12)
        self.text(x + 20, buttons_y + 50, self.message, 12, RED_HEX, width=w - 40)

    def save_pin(self):
        first, second = self.password.get(), self.password2.get()
        if len(first) < 4:
            self.message = "The PIN must be at least 4 characters."
        elif first != second:
            self.message = "The two PINs don't match."
        else:
            settings.set_pin(first)
            self.store.audit("PIN set")
            self.form, self.message = None, "Saved. Click Lock (top right) to lock the app."
        self.password.set("")
        self.password2.set("")
        self.build()

    def confirm_remove_pin(self):
        if settings.check_pin(self.password.get()):
            settings.set_pin("")
            self.store.audit("PIN removed")
            self.form, self.message = None, "Saved. The app lock is off."
        else:
            self.message = "Wrong PIN. The lock was not removed."
            self.store.audit("Wrong PIN entered")
        self.password.set("")
        self.build()

    def save_sign(self):
        path = filedialog.asksaveasfilename(title="Save notice sign", defaultextension=".png",
                                            initialfile="face-recognition-notice.png",
                                            filetypes=[("PNG image", "*.png")])
        if not path:
            return
        W, H = 1240, 1754  # A4 at 150 dpi
        sign = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(sign)
        draw.rectangle([0, 0, W, 360], fill=(234, 88, 12))
        if ICON.exists():
            icon = Image.open(ICON).convert("RGBA").resize((220, 220))
            sign.paste(icon, (W // 2 - 110, 70), icon)
        title = load_font(96)
        body = load_font(46)
        small = load_font(34)
        draw.text((W // 2, 470), "CCTV and face recognition", font=title, fill=(24, 24, 27), anchor="mm")
        draw.text((W // 2, 580), "in use on these premises", font=title, fill=(24, 24, 27), anchor="mm")
        days = settings.get("keep_days")
        lines = ["Cameras here record images and recognise registered people",
                 "to keep this place safe and to log visits.",
                 "",
                 "Images are processed on a computer on this site",
                 "and are not sent to any online service.",
                 f"Visit records are deleted after {days} days." if days else "Visit records are kept by the operator.",
                 "",
                 "To ask about or delete your data, contact:"]
        for n, line in enumerate(lines):
            draw.text((W // 2, 760 + n * 70), line, font=body, fill=(63, 63, 70), anchor="mm")
        draw.line([(260, 1400), (W - 260, 1400)], fill=(161, 161, 170), width=3)
        draw.text((W // 2, 1440), "Name and phone / email", font=small, fill=(113, 113, 122), anchor="mm")
        sign.save(path)
        self.store.audit("Saved notice sign")
        self.message = "Saved the sign. Write your contact details on it before printing."
        self.build()

    def export_audit(self):
        path = filedialog.asksaveasfilename(title="Export app activity log", defaultextension=".csv",
                                            initialfile="face-recognizer-log.csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        self.store.audit("Exported activity log")
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Time", "Action", "Details"])
            for moment, action, detail in self.store.audit_log():
                writer.writerow([datetime.datetime.fromtimestamp(moment).strftime("%Y-%m-%d %H:%M:%S"), action, detail])
        self.message = "Saved the activity log."
        self.build()

    def export_attendance(self):
        path = filedialog.asksaveasfilename(title="Export attendance", defaultextension=".csv",
                                            initialfile=f"attendance-{datetime.date.today()}.csv",
                                            filetypes=[("CSV (opens in Excel)", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Date", "Name", "Group", "First seen", "Last seen", "Hours", "Cameras"])
            for day, name, group, first, last, cams in self.store.attendance(0):
                writer.writerow([day, name, group,
                                 datetime.datetime.fromtimestamp(first).strftime("%H:%M"),
                                 datetime.datetime.fromtimestamp(last).strftime("%H:%M"),
                                 f"{(last - first) / 3600:.1f}", cams])
        self.store.audit("Exported attendance", path)
        messagebox.showinfo("Export", "Attendance saved. It opens in Excel, Numbers or Google Sheets.")

    def change(self, key, direction):
        settings.step(key, direction)
        self.message = ""
        self.after_setting(key)

    def change_value(self, key, value):
        settings.set(key, value)
        self.message = ""
        self.after_setting(key)

    def after_setting(self, key):
        self.store.audit("Changed setting", f"{key} = {settings.get(key)}")
        if key == "start_at_login":
            try:
                autostart.enable(settings.get(key))
            except OSError as error:
                settings.set(key, False)
                self.message = f"Couldn't change start-up: {error}"
        if key == "strictness":
            self.store._reload()  # matching uses the new strictness straight away
        if key == "keep_days":
            self.next_upkeep = 0.0
        self.build()

    def reset_settings(self):
        if messagebox.askyesno("Reset settings", "Put all settings back to their defaults?"):
            settings.reset()
            self.build()

    def choose_backup_folder(self):
        folder = filedialog.askdirectory(title="Choose a folder for backups")
        if folder:
            settings.set("backup_folder", folder)
            self.message = ""
            self.build()

    def backup(self, ask=False):
        folder = settings.get("backup_folder")
        if not folder and ask:
            self.choose_backup_folder()
            folder = settings.get("backup_folder")
        if not folder:
            return
        try:
            target = Path(folder)
            target.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y-%m-%d-%H%M")
            self.store.backup(target / f"FaceRecognizer-backup-{stamp}.db")
            old = sorted(target.glob("FaceRecognizer-backup-*.db"))
            for extra in old[:-5]:
                extra.unlink()
            settings.set("last_backup", time.time())
            self.message = f"Saved backup to {short(folder, 40)}"
        except OSError as error:
            self.message = f"Backup failed: {error}"
        if self.page == "settings":
            self.build()

    def open_data_folder(self):
        self.open_path(str(DATA))

    @staticmethod
    def open_path(path):
        """Open a file or folder with the system's default app."""
        if sys.platform == "darwin":
            subprocess.run(["open", path])
        elif os.name == "nt":
            os.startfile(path)
        else:
            subprocess.run(["xdg-open", path])

    def upkeep(self):
        """Hourly: delete old history and make automatic backups."""
        now = time.time()
        if time.monotonic() < self.next_upkeep:
            return
        self.next_upkeep = time.monotonic() + 300
        for name in self.store.expire_visitors(now):
            self.store.audit("Visitor pass ended", name)
            self.dirty = True
        days = settings.get("keep_days")
        if days:
            self.store.prune(now - days * 86400)
        every = settings.get("auto_backup_days")
        if every and settings.get("backup_folder") and now - settings.get("last_backup") > every * 86400:
            self.backup()

    # ---------- navigation ----------
    def go(self, page):
        self.page, self.form, self.person, self.sighting = page, None, None, None
        self.offset, self.message, self.full = 0, "", False
        self.build()

    def open_form(self, form):
        self.form = form
        self.build()

    def close_form(self):
        self.stop_task.set()
        self.form = self.person = self.sighting = None
        self.message = ""
        self.build()

    def escape(self, event=None):
        if self.locked:
            return
        if self.full:
            self.toggle_full()
        elif self.form or self.person or self.sighting:
            self.close_form()
        else:
            self.go("live")

    def toggle_full(self):
        self.full = not self.full
        if self.full:
            self.page = "live"
        try:
            self.root.attributes("-fullscreen", self.full)
        except tk.TclError:
            pass
        self.build()

    def toggle_grid(self):
        self.grid = not self.grid
        self.build()

    def pick_group(self, group):
        self.new_group = group
        self.build()

    def toggle_consent(self):
        self.new_consent = not self.new_consent
        self.build()

    def group_expiry(self, group):
        return time.time() + settings.get("visitor_hours") * 3600 if group == "Visitor" else None

    def cycle_group(self):
        current = self.groups.get(self.person, ("Member",))[0]
        group = GROUPS[(GROUPS.index(current) + 1) % len(GROUPS)] if current in GROUPS else "Member"
        self.store.set_details(self.person, group=group, expires=self.group_expiry(group))
        self.store.audit("Changed group", f"{self.person}: {group}")
        self.build()

    def toggle_person_consent(self):
        consent = not self.groups.get(self.person, ("", None, False))[2]
        self.store.set_details(self.person, consent=consent)
        self.store.audit("Consent " + ("recorded" if consent else "removed"), self.person)
        self.build()

    def step_camera(self, step):
        self.select_camera((self.selected + step) % len(self.cameras))

    def turn(self, step):
        self.offset += step
        self.build()

    def toggle_points(self):
        self.show_points = not self.show_points
        self.build()

    def set_filter(self, kind):
        self.filter, self.offset, self.sighting, self.form = kind, 0, None, None
        self.build()

    # ---------- people ----------
    def start_register(self):
        self.new_group, self.new_consent = "Member", False
        self.page, self.person, self.retake, self.sighting, self.full = "people", None, False, None, False
        self.name.set("")
        self.message = "Capture 5 to 10 samples."
        self.focus_entry = "name"
        self.open_form("capture")

    def open_person(self, name):
        self.person, self.message = name, ""
        self.open_form("person")

    def start_capture(self, retake):
        self.retake = retake
        self.message = ("Old samples are replaced when you capture the first new one."
                        if retake else "Capture a few more angles.")
        self.open_form("capture")

    def start_rename(self):
        self.name.set(self.person)
        self.message, self.focus_entry = "", "name"
        self.open_form("rename")

    def capture(self):
        latest = self.current()
        views = latest[1] if latest else []
        name = self.person or self.name.get().strip()
        if not name:
            self.message = "Type a name first."
        elif not self.person and not self.new_consent:
            self.message = "Tick the consent box first: register people only with their agreement."
        elif not self.person and name in dict(self.store.people()):
            self.message = f"{name} is already registered. Select them in the list to add samples."
        elif latest is None:
            self.message = "There is no camera picture."
        elif len(views) != 1:
            self.message = f"Exactly one face must be in view ({len(views)} now)."
        elif views[0]["box"][2] < 80:
            self.message = "Move closer to the camera."
        else:
            vector = self.engine.embed(latest[0], views[0]["face"])
            if self.retake:
                self.store.clear_samples(name)
                self.retake = False
            photo = face_photo(latest[0], views[0]["face"])
            jpeg = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes() if photo is not None else None
            new = not self.person
            self.store.add_sample(name, vector, jpeg)
            if new:
                self.store.set_details(name, group=self.new_group, expires=self.group_expiry(self.new_group),
                                       consent=self.new_consent)
                self.store.audit("Registered person", f"{name} ({self.new_group})")
            self.person = name
            count = dict(self.store.people())[name]
            hint = "Good. Add more if you like." if count >= GOOD_SAMPLES else "Turn slightly and capture again."
            self.message = f"Saved sample {count}. {hint}"
        self.build()

    def rename(self):
        new = self.name.get().strip()
        if not new:
            self.message = "Type a name first."
        else:
            try:
                self.store.rename(self.person, new)
                self.person, self.form, self.message = new, "person", ""
            except sqlite3.IntegrityError:
                self.message = f"'{new}' already exists."
        self.build()

    def delete(self):
        self.store.audit("Deleted person", self.person)
        self.store.delete(self.person)
        self.close_form()

    # ---------- activity ----------
    def open_sighting(self, sid):
        self.sighting, self.form, self.message = sid, None, ""
        self.name.set("")
        self.build()

    def register_sighting(self):
        name = self.name.get().strip()
        if not name:
            self.message = "Type a name first."
        else:
            existed = name in dict(self.store.people())
            self.store.register_sighting(self.sighting, name)
            if not existed:
                self.store.set_details(name, group="Member", consent=False)
            self.store.audit("Registered from activity", name)
            self.message = (f"Added this face to {name}." if existed else
                            f"Registered {name}. Add more samples on the People page for better results.")
        self.build()

    def delete_sighting(self):
        self.store.delete_sighting(self.sighting)
        self.close_form()

    def clear_history(self):
        self.store.audit("Cleared history")
        self.store.clear_history()
        self.visits.clear()
        self.close_form()

    # ---------- cameras ----------
    def save_cameras(self):
        cameras.save(self.cameras, self.selected)

    def select_camera(self, index, single=False):
        if single:
            self.grid = False
        if index != self.selected:
            self.selected = index
            self.save_cameras()
        self.form = None
        self.build()

    def toggle_enabled(self):
        index = self.selected
        camera = self.cameras[index]
        if self.watchers[index]:
            self.watchers[index].stop()
            self.watchers[index] = None
        else:
            self.watchers[index] = self.start_watcher(camera)
        camera["enabled"] = self.watchers[index] is not None
        self.save_cameras()
        self.build()

    def run_task(self, kind, work):
        """Run slow network work in the background; finish_task handles the result."""
        self.stop_task = threading.Event()
        holder = {}
        thread = threading.Thread(target=lambda: holder.setdefault("result", work(self.stop_task)), daemon=True)
        self.task = (kind, thread, holder)
        thread.start()

    def finish_task(self):
        kind, thread, holder = self.task
        if thread.is_alive():
            return
        self.task = None
        result = holder.get("result")
        if self.page != "cameras":
            return
        if kind == "scan" and self.form == "find":
            self.found = result or []
            self.message = "" if self.found else "No cameras found. Check that the camera is on, on the same " \
                "Wi-Fi, and has RTSP or ONVIF turned on in its own app."
        elif kind == "connect" and self.form == "connect":
            if result:
                self.url.set(result)
                self.add_camera()
                return
            item = self.target
            self.message = ("Couldn't get a picture. Check the username and password. If they're right, "
                            "find the stream address in the camera's manual and use Enter address.")
            self.url.set(discovery.stream_url(item["ip"], item["port"], "/", self.user.get().strip(),
                                              self.password.get()))
        self.build()

    def start_find(self):
        self.found, self.message = [], ""
        self.run_task("scan", lambda stop: discovery.scan())
        self.open_form("find")

    def start_find_list(self):
        self.message = ""
        self.open_form("find")

    def open_target(self, item):
        self.target, self.message = item, ""
        self.name.set(item["name"] or f"Camera {item['ip'].split('.')[-1]}")
        self.user.set("")
        self.password.set("")
        self.focus_entry = "user"
        self.open_form("connect")

    def connect_target(self):
        name = self.name.get().strip()
        if not name:
            self.message = "Type a name for the camera."
        elif name in [c["name"] for c in self.cameras]:
            self.message = "A camera with this name already exists."
        else:
            item, user, password = self.target, self.user.get().strip(), self.password.get()
            self.message = ""
            self.run_task("connect", lambda stop: discovery.find_stream(item["ip"], item["port"], user, password, stop))
        self.build()

    def start_add_camera(self):
        self.name.set("")
        self.url.set("")
        self.message, self.focus_entry = "", "name"
        self.open_form("add_camera")

    def add_camera(self):
        name, url = self.name.get().strip(), self.url.get().strip()
        if not name:
            self.message = "Type a name for the camera."
        elif name in [c["name"] for c in self.cameras]:
            self.message = "A camera with this name already exists."
        elif not url.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            self.message = "The address must start with rtsp:// or http://"
        else:
            camera = {"name": name, "url": url, "enabled": True}
            self.cameras.append(camera)
            self.watchers.append(self.start_watcher(camera))
            self.selected, self.form = len(self.cameras) - 1, None
            self.save_cameras()
        self.build()

    def remove_camera(self):
        index = self.selected
        if self.cameras[index]["url"] is None:
            return
        if messagebox.askyesno("Remove camera", f"Remove {self.cameras[index]['name']}? Its activity history is kept."):
            if self.watchers[index]:
                self.watchers[index].stop()
            del self.cameras[index], self.watchers[index]
            self.selected = 0
            self.save_cameras()
            self.build()

    def request_camera(self):
        watcher = self.watchers[self.selected]
        if watcher:
            watcher.source.reopen()

    def open_settings(self):
        subprocess.run(["open", CAMERA_SETTINGS])

    # ---------- input ----------
    def submit(self):
        if self.locked:
            self.unlock()
        elif self.page == "activity" and self.sighting:
            self.register_sighting()
        else:
            action = {"capture": self.capture, "rename": self.rename, "add_camera": self.add_camera,
                      "connect": self.connect_target, "pin": self.save_pin,
                      "pin_remove": self.confirm_remove_pin}.get(self.form)
            if action:
                action()

    def box_at(self, x, y):
        for box, action in reversed(self.buttons):
            if box[0] <= x < box[0] + box[2] and box[1] <= y < box[1] + box[3]:
                return box, action
        return None, None

    def motion(self, event):
        self.canvas.configure(cursor="hand2" if self.box_at(event.x, event.y)[0] else "")

    def click(self, event):
        _, action = self.box_at(event.x, event.y)
        if action:
            action()
            return
        for (x, y, w, h), index in self.tiles:  # grid: click a camera to show it alone
            if x <= event.x < x + w and y <= event.y < y + h:
                self.select_camera(index, single=True)
                return

    def double_click(self, event):
        box = self.video_box
        if box and self.page == "live" and box[0] <= event.x < box[0] + box[2] and box[1] <= event.y < box[1] + box[3]:
            self.toggle_full()

    def resized(self, event):
        size = (max(event.width, 200), max(event.height, 200))
        if size != self.size:
            self.size = size
            if self.pending_build:
                self.root.after_cancel(self.pending_build)
            self.pending_build = self.root.after(120, self.build)

    # ---------- every frame ----------
    def tick(self):
        self.handle_events()
        self.upkeep()
        if self.task:
            self.finish_task()
        key = tuple((bool(w and w.connected), bool(w and w.frozen)) for w in self.watchers)
        if key != self.status_key:
            self.status_key = key
            self.build()
        elif self.dirty and self.page != "live" and time.monotonic() - self.built_at > 2:
            self.build()
        self.show_video()
        self.refresh()
        self.job = self.root.after(30, self.tick)

    def handle_events(self):
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                return
            if event[0] == "seen":
                _, camera, track, person, score, vector, thumb, first, clip = event
                sighting = self.store.record(camera, person, score, vector, thumb, first)
                self.visits[(camera, track)] = sighting
                if clip:
                    self.store.set_clip(sighting, clip)
            else:
                _, camera, track, last = event
                sighting = self.visits.pop((camera, track), None)
                if sighting:
                    self.store.touch(sighting, last)
            self.dirty = True

    def current(self):
        watcher = self.watchers[self.selected]
        return watcher.latest if watcher and watcher.connected else None

    def feeds(self):
        """[(camera index, latest or None)] for what the video area shows."""
        if self.grid and (self.page == "live" or self.full):
            return [(i, w.latest if w.connected else None) for i, w in enumerate(self.watchers) if w][:9]
        return [(self.selected, self.current())]

    def show_video(self):
        feeds = self.feeds() if self.video_box and not self.pending_build else []
        if not any(latest for _, latest in feeds):
            self.canvas.itemconfigure(self.video_item, state="hidden")
            self.shown_frame, self.tiles = None, []
            return
        key = tuple(id(latest) for _, latest in feeds)
        if key == self.shown_frame:
            return
        self.shown_frame = key
        x0, y0, w, h = self.video_box
        labels, tiles = [], []
        if len(feeds) == 1:
            picture = self.draw_feed(feeds[0][1], w, h, labels, 0, 0)
        else:
            picture = np.full((h, w, 3), (30, 27, 24), np.uint8)
            cols = math.ceil(math.sqrt(len(feeds)))
            rows = math.ceil(len(feeds) / cols)
            gap = 6
            tw, th = (w - gap * (cols - 1)) // cols, (h - gap * (rows - 1)) // rows
            for n, (index, latest) in enumerate(feeds):
                tx, ty = (n % cols) * (tw + gap), (n // cols) * (th + gap)
                tiles.append(((x0 + tx, y0 + ty, tw, th), index))
                name = short(self.cameras[index]["name"], 22)
                if latest:
                    picture[ty:ty + th, tx:tx + tw] = self.draw_feed(latest, tw, th, labels, tx, ty)
                else:
                    labels.append((tx + tw // 2 - 50, ty + th // 2, "Connecting…"))
                pw = int(self.label_font.getlength(name)) + 20
                tint(picture, (tx + 8, ty + 8, pw, 24), (0, 0, 0), 0.6, 8)
                labels.append((tx + 18, ty + 20, name))
        self.tiles = tiles
        for box, icon in self.overlays:
            local = (box[0] - x0, box[1] - y0, box[2], box[3])
            tint(picture, local, (0, 0, 0), 0.55, 12)
            if icon:
                draw_icon(picture, "expand", local[0] + local[2] // 2, local[1] + local[3] // 2, WHITE)
        rgba = cv2.cvtColor(picture, cv2.COLOR_BGR2RGBA)
        rgba[..., 3] = self.video_alpha
        image = Image.fromarray(rgba, "RGBA")
        draw = ImageDraw.Draw(image)
        for x, y, label in labels:
            try:
                draw.text((x, y), label, font=self.label_font, fill=ON_DARK, anchor="lm")
            except ValueError:
                draw.text((x, y - 7), label, font=self.label_font, fill=ON_DARK)
        self.video_photo = ImageTk.PhotoImage(image)
        self.canvas.coords(self.video_item, x0, y0)
        self.canvas.itemconfigure(self.video_item, image=self.video_photo, state="normal")

    def draw_feed(self, latest, w, h, labels, ox0, oy0):
        """One camera picture filling w x h, with face boxes. Text goes into labels (offset by ox0, oy0)."""
        frame, views = latest
        scale = max(w / FRAME_W, h / FRAME_H)
        sw, sh = max(w, round(FRAME_W * scale)), max(h, round(FRAME_H * scale))
        ox, oy = (sw - w) // 2, (sh - h) // 2
        picture = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        picture = np.ascontiguousarray(picture[oy:oy + h, ox:ox + w])
        for view in views:
            state, colour = view["state"], STATE[view["state"]][0]
            group = self.groups.get(view["name"], ("Member",))[0] if view["name"] else ""
            if group == "Blocked":
                colour = RED
            x, y, fw, fh = (view["box"] * scale).astype(int) - np.array([ox, oy, 0, 0])
            arm = max(8, min(fw, fh) // 4)
            for cx, cy, dx, dy in ((x, y, 1, 1), (x + fw, y, -1, 1), (x, y + fh, 1, -1), (x + fw, y + fh, -1, -1)):
                cv2.line(picture, (cx, cy), (cx + dx * arm, cy), colour, 3, cv2.LINE_AA)
                cv2.line(picture, (cx, cy), (cx, cy + dy * arm), colour, 3, cv2.LINE_AA)
            if self.show_points:
                for px, py in (view["points"] * scale - (ox, oy)).astype(int):
                    cv2.circle(picture, (int(px), int(py)), 3, (0, 200, 255), -1, cv2.LINE_AA)
            if state == "known":
                label = f"{short(view['name'], 16)}  {view['percent']}%" + ("  · Blocked" if group == "Blocked" else "")
            else:
                label = "Unknown" if state == "unknown" else "Checking…"
            pw = int(self.label_font.getlength(label)) + 32
            lx = min(max(x, 4), w - pw - 4)
            ly = y - 34 if y - 34 > 4 else min(y + fh + 6, h - 32)
            tint(picture, (lx, ly, pw, 26), (30, 20, 15), 0.7, 13)
            cv2.circle(picture, (lx + 13, ly + 13), 5, colour, -1, cv2.LINE_AA)
            labels.append((ox0 + lx + 24, oy0 + ly + 13, label))
        return picture

    def refresh(self, force=False):
        """Update the live numbers and lists a few times a second."""
        now = time.monotonic()
        if not force and now < self.next_refresh:
            return
        self.next_refresh = now + 0.25
        if self.live.get("status"):
            enabled = [w for w in self.watchers if w]
            online = sum(1 for w in enabled if w.connected)
            if not enabled:
                status, colour = "All cameras off", GREY_HEX
            elif online == len(enabled):
                status, colour = f"{online} camera{'' if online == 1 else 's'} online", GREEN_HEX
            else:
                status, colour = f"{online} of {len(enabled)} cameras online", AMBER_HEX if online else RED_HEX
            self.canvas.itemconfigure(self.live["status"], text=status)
            self.canvas.itemconfigure(self.live["status_dot"], fill=colour)
        if self.page != "live":
            return
        pairs = [(view, self.cameras[index]["name"]) for index, latest in self.feeds() if latest
                 for view in latest[1]]
        views = [view for view, _ in pairs]
        known = sum(v["state"] == "known" for v in views)
        unknown = sum(v["state"] == "unknown" for v in views)
        if self.grid:
            today = self.store.totals(day_start())[0]
        else:
            today = self.store.unknown_since(self.cameras[self.selected]["name"], day_start())
        if self.full:
            self.canvas.itemconfigure(self.live["full_stats"], text=f"{len(views)} in view  ·  {known} recognised  ·  "
                                      f"{unknown} unknown  ·  {today} today")
            return
        for key, value in (("view", len(views)), ("known", known), ("unknown", unknown), ("today", today)):
            self.canvas.itemconfigure(self.live[key], text=str(value))
        order = {"known": 0, "checking": 1, "unknown": 2}
        pairs = sorted(pairs, key=lambda p: order[p[0]["state"]])
        for index, items in enumerate(self.live["rows"]):
            if index >= len(pairs):
                for item in items:
                    self.canvas.itemconfigure(item, state="hidden")
                continue
            view, camera = pairs[index]
            colour = STATE[view["state"]][1]
            where = f" · {short(camera, 12)}" if self.grid else ""
            if view["state"] == "known":
                group = self.groups.get(view["name"], ("Member",))[0]
                if group == "Blocked":
                    colour = RED_HEX
                status = {"Member": "Recognised", "Visitor": "Visitor", "Blocked": "Blocked"}.get(group, "Recognised")
                values = (short(view["name"], 18), status + where, f"{view['percent']}%")
            elif view["state"] == "unknown":
                values = ("Unknown", "Not registered" + where, "")
            else:
                values = ("Checking…", "Hold still for a moment", "")
            dot, name, info, pct = items
            self.canvas.itemconfigure(dot, fill=colour, state="normal")
            self.canvas.itemconfigure(name, text=values[0], state="normal")
            self.canvas.itemconfigure(info, text=values[1], fill=colour, state="normal")
            self.canvas.itemconfigure(pct, text=values[2], state="normal")
        self.canvas.itemconfigure(self.live["empty"], state="hidden" if views else "normal")
        extra = len(views) - len(self.live["rows"])
        self.canvas.itemconfigure(self.live["more"], text=f"+ {extra} more" if extra > 0 else "")

    def close(self):
        self.root.after_cancel(self.job)
        for watcher in self.watchers:
            if watcher:
                watcher.stop()
        for watcher in self.watchers:
            if watcher:
                watcher.join()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    missing = [p.name for p in (DETECTOR_MODEL, RECOGNIZER_MODEL) if not p.exists()]
    if missing:
        root.withdraw()
        messagebox.showerror("Missing model files", "Not found in models/: " + ", ".join(missing))
    else:
        App(root)
        root.mainloop()
