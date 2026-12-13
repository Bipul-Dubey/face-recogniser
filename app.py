"""Face Recognizer: watches every camera, names registered people and logs unknown visitors."""
import datetime
import os
import queue
import re
import sqlite3
import subprocess
import sys
import time
import tkinter as tk
from tkinter import font as tkfont
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

import cameras
from engine import DETECTOR_MODEL, RECOGNIZER_MODEL, FaceEngine, FaceStore, to_percent
from glass import backdrop, glass, paste, rounded_mask, tint
from paths import BUNDLE
from watcher import FRAME_H, FRAME_W, Watcher

ICON = BUNDLE / "assets" / "icon.png"

START_W, START_H, MIN_W, MIN_H = 1240, 760, 1000, 640
GOOD_SAMPLES = 5
KEEP_DAYS = 30
CAMERA_SETTINGS = "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"

TEXT, MUTED, ENTRY_BG, ORANGE_HEX = "#18181b", "#6b7280", "#ffffff", "#ea580c"
ON_DARK, ON_DARK_MUTED = "#ffffff", "#d4d4d8"
GREEN_HEX, RED_HEX, AMBER_HEX, GREY_HEX = "#16a34a", "#e11d48", "#d97706", "#9ca3af"
WHITE, NAVY, BLACK = (255, 255, 255), (252, 251, 250), (0, 0, 0)
ACCENT, GREEN, RED, AMBER = (26, 106, 255), (128, 222, 74), (133, 113, 251), (36, 191, 251)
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
         ("cameras", "Cameras", "Every camera that is on is watched at the same time"))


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
        self.store.prune(time.time() - KEEP_DAYS * 86400)
        self.events = queue.Queue()
        self.visits = {}
        self.cameras, self.selected = cameras.load()
        self.watchers = [self.start_watcher(c) if c["enabled"] else None for c in self.cameras]

        self.page, self.form = "live", None
        self.person = self.sighting = None
        self.filter, self.offset = "all", 0
        self.message, self.retake, self.show_points = "", False, False
        self.full = False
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
        self.entries = {"name": self.make_entry(self.name), "url": self.make_entry(self.url)}

        self.canvas.bind("<Button-1>", self.click)
        self.canvas.bind("<Double-Button-1>", self.double_click)
        self.canvas.bind("<Motion>", self.motion)
        self.canvas.bind("<Configure>", self.resized)
        root.bind("<Escape>", self.escape)
        root.bind("<KeyPress-f>", lambda e: self.toggle_full() if self.focus_is_canvas() else None)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.tick()

    def start_watcher(self, camera):
        return Watcher(camera, lambda: self.store.gallery, self.events, cameras.open_camera(camera))

    def make_entry(self, variable):
        entry = tk.Entry(self.root, textvariable=variable, font=(self.family, -14), bg=ENTRY_BG,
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
        elif self.page == "activity":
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
        if self.full:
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
        for index, item in enumerate(shown):
            y = self.T + 44 + index * 34
            self.button((rx + 10, y, self.rc - 20, 30), "", lambda n=index: self.select_camera(n),
                        ROW_ON if index == self.selected else ROW)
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
        self.table(("Name", 0), ("Samples", 0.45), ("Last seen", 0.68))
        first = self.pager(len(people))
        for index, (name, count) in enumerate(people[first:first + self.rows]):
            y = self.row(index, self.form and name == self.person, lambda n=name: self.open_person(n))
            ready = count >= GOOD_SAMPLES
            self.text(self.col(0), y, short(name, 28), 13, TEXT, True, "w")
            self.text(self.col(0.45), y, str(count), 13, TEXT, anchor="w")
            self.text(self.col(0.45) + 24, y, "Ready" if ready else "Add more", 11,
                      GREEN_HEX if ready else AMBER_HEX, True, "w")
            self.text(self.col(0.68), y, ago(last[name]) if name in last else "Not seen yet", 12, MUTED, anchor="w")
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
        else:
            self.heading("Register person")
            self.text(self.fx, top + 46, "Name", 11, MUTED, True)
            self.entry_at("name", self.fx, top + 64, self.fw)
        self.button((self.fx, top + 110, self.fw, 36), "Capture sample", self.capture, PRIMARY)
        count = dict(self.store.people()).get(self.person, 0)
        glass(self.static, (self.fx, top + 158, self.fw, 6), 3, WHITE, 0.15, border=0)
        filled = self.fw * min(count, GOOD_SAMPLES) // GOOD_SAMPLES
        if filled:
            glass(self.static, (self.fx, top + 158, filled, 6), 3, GREEN, 1.0, border=0)
        self.text(self.fx, top + 172, self.message, 12, MUTED, width=self.fw)
        self.text(self.fx, top + 212, "Look straight, then slightly left, right, up and down.", 11, MUTED, width=self.fw)
        self.bottom_button("Done", self.close_form)

    def form_person(self):
        top = self.fbox[1]
        count = dict(self.store.people()).get(self.person, 0)
        last = self.store.last_seen().get(self.person)
        self.heading(short(self.person, 26))
        self.text(self.fx, top + 44, f"{count} samples  ·  last seen {ago(last).lower() if last else 'never'}", 12, MUTED)
        for index, (label, action, style) in enumerate((
                ("Add more samples", lambda: self.start_capture(False), PRIMARY),
                ("Retake all samples", lambda: self.start_capture(True), PLAIN),
                ("Rename", self.start_rename, PLAIN),
                ("Delete person", lambda: self.open_form("delete"), SOFT_DANGER))):
            self.button((self.fx, top + 74 + index * 44, self.fw, 36), label, action, style)
        self.bottom_button("Close", self.close_form)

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
            self.button((self.L + index * 104, self.T, 96, 34), label, lambda k=key: self.set_filter(k),
                        PRIMARY if key == self.filter else PLAIN, 12)
        x, _, w, _ = self.tbl
        self.button((x + w - 120, self.T, 120, 34), "Clear history", lambda: self.open_form("clear"), SOFT_DANGER, 12)
        self.table(("Who", 0), ("Camera", 0.38), ("Seen", 0.62), ("Match", 0.88))
        first = self.pager(self.store.count_sightings(self.filter))
        records = self.store.sightings(self.filter, first, self.rows)
        for index, (sid, camera, person, score, seen, _, thumb) in enumerate(records):
            y = self.row(index, sid == self.sighting, lambda s=sid: self.open_sighting(s))
            self.thumbnail(thumb, self.col(0), y - 16, 32)
            self.text(self.col(0) + 42, y, short(person, 18) if person else "Unknown", 13,
                      TEXT if person else RED_HEX, True, "w")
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
        self.text(self.fx, self.B - 56, "A visit is the same face on the same camera within 10 minutes. "
                  f"History older than {KEEP_DAYS} days is deleted.", 11, MUTED, width=self.fw)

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
        self.button((self.fx, self.B - 94, self.fw, 34), "Delete this record", self.delete_sighting, SOFT_DANGER)
        self.bottom_button("Back", self.close_form)

    # ---------- Cameras ----------
    def page_cameras(self):
        self.button((self.L, self.T, 180, 34), "+  Add Wi-Fi camera", self.start_add_camera, PRIMARY)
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
        if self.form == "add_camera":
            self.form_add_camera()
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

    # ---------- navigation ----------
    def go(self, page):
        self.page, self.form, self.person, self.sighting = page, None, None, None
        self.offset, self.message, self.full = 0, "", False
        self.build()

    def open_form(self, form):
        self.form = form
        self.build()

    def close_form(self):
        self.form = self.person = self.sighting = None
        self.message = ""
        self.build()

    def escape(self, event=None):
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
            self.store.add_sample(name, vector)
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
            self.message = (f"Added this face to {name}." if existed else
                            f"Registered {name}. Add more samples on the People page for better results.")
        self.build()

    def delete_sighting(self):
        self.store.delete_sighting(self.sighting)
        self.close_form()

    def clear_history(self):
        self.store.clear_history()
        self.visits.clear()
        self.close_form()

    # ---------- cameras ----------
    def save_cameras(self):
        cameras.save(self.cameras, self.selected)

    def select_camera(self, index):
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
        if self.page == "activity" and self.sighting:
            self.register_sighting()
        else:
            action = {"capture": self.capture, "rename": self.rename, "add_camera": self.add_camera}.get(self.form)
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
        key = tuple(bool(w and w.connected) for w in self.watchers)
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
                _, camera, track, person, score, vector, thumb, first = event
                self.visits[(camera, track)] = self.store.record(camera, person, score, vector, thumb, first)
            else:
                _, camera, track, last = event
                sighting = self.visits.pop((camera, track), None)
                if sighting:
                    self.store.touch(sighting, last)
            self.dirty = True

    def current(self):
        watcher = self.watchers[self.selected]
        return watcher.latest if watcher and watcher.connected else None

    def show_video(self):
        latest = self.current() if self.video_box and not self.pending_build else None
        if latest is None:
            self.canvas.itemconfigure(self.video_item, state="hidden")
            self.shown_frame = None
            return
        if latest is self.shown_frame:
            return
        self.shown_frame = latest
        frame, views = latest
        x0, y0, w, h = self.video_box
        # Fill the box: scale up and crop the edges.
        scale = max(w / FRAME_W, h / FRAME_H)
        sw, sh = max(w, round(FRAME_W * scale)), max(h, round(FRAME_H * scale))
        ox, oy = (sw - w) // 2, (sh - h) // 2
        picture = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        picture = np.ascontiguousarray(picture[oy:oy + h, ox:ox + w])
        labels = []
        for view in views:
            colour = STATE[view["state"]][0]
            x, y, fw, fh = (view["box"] * scale).astype(int) - np.array([ox, oy, 0, 0])
            arm = max(10, min(fw, fh) // 4)
            for cx, cy, dx, dy in ((x, y, 1, 1), (x + fw, y, -1, 1), (x, y + fh, 1, -1), (x + fw, y + fh, -1, -1)):
                cv2.line(picture, (cx, cy), (cx + dx * arm, cy), colour, 3, cv2.LINE_AA)
                cv2.line(picture, (cx, cy), (cx, cy + dy * arm), colour, 3, cv2.LINE_AA)
            if self.show_points:
                for px, py in (view["points"] * scale - (ox, oy)).astype(int):
                    cv2.circle(picture, (int(px), int(py)), 3, (0, 200, 255), -1, cv2.LINE_AA)
            if view["state"] == "known":
                label = f"{short(view['name'], 18)}  {view['percent']}%"
            else:
                label = "Unknown" if view["state"] == "unknown" else "Checking…"
            pw = int(self.label_font.getlength(label)) + 32
            lx = min(max(x, 4), w - pw - 4)
            ly = y - 34 if y - 34 > 4 else min(y + fh + 6, h - 32)
            tint(picture, (lx, ly, pw, 26), (30, 20, 15), 0.7, 13)
            cv2.circle(picture, (lx + 13, ly + 13), 5, colour, -1, cv2.LINE_AA)
            labels.append((lx + 24, ly + 13, label))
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
        latest = self.current()
        views = latest[1] if latest else []
        known = sum(v["state"] == "known" for v in views)
        unknown = sum(v["state"] == "unknown" for v in views)
        today = self.store.unknown_since(self.cameras[self.selected]["name"], day_start())
        if self.full:
            self.canvas.itemconfigure(self.live["full_stats"], text=f"{len(views)} in view  ·  {known} recognised  ·  "
                                      f"{unknown} unknown  ·  {today} today")
            return
        for key, value in (("view", len(views)), ("known", known), ("unknown", unknown), ("today", today)):
            self.canvas.itemconfigure(self.live[key], text=str(value))
        order = {"known": 0, "checking": 1, "unknown": 2}
        views = sorted(views, key=lambda v: order[v["state"]])
        for index, items in enumerate(self.live["rows"]):
            if index >= len(views):
                for item in items:
                    self.canvas.itemconfigure(item, state="hidden")
                continue
            view = views[index]
            colour = STATE[view["state"]][1]
            if view["state"] == "known":
                values = (short(view["name"], 18), "Recognised", f"{view['percent']}%")
            elif view["state"] == "unknown":
                values = ("Unknown", "Not registered", "")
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
