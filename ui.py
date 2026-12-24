"""Ball Bouncer - the two windows of buddy.py: the annotated video and the control panel.

Runs in its own process, so drawing never slows down the control loop. The engine sends pictures
through shared memory and numbers through a queue; key presses and button clicks come back as keys.
"""
import math, multiprocessing as mp, os, queue, time
from collections import deque
from multiprocessing import shared_memory
import numpy as np

W, H = 640, 480
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf"
# colours, BGR
INK, DIM, LINE = (240, 236, 230), (165, 155, 145), (95, 85, 75)
BACK, CARD = (24, 20, 17), (42, 36, 31)
CYAN, AMBER, GREEN, RED, VIOLET = (235, 200, 70), (60, 175, 255), (130, 220, 110), (90, 90, 245), (245, 140, 175)


class Link:
    """The engine's side."""
    def __init__(self):
        ctx = mp.get_context("spawn")
        self.shm = shared_memory.SharedMemory(create=True, size=W * H)
        self.frame = np.ndarray((H, W), np.uint8, self.shm.buf)
        self.states, self.keys = ctx.Queue(maxsize=2), ctx.Queue()
        self.proc = ctx.Process(target=window_process, args=(self.shm.name, self.states, self.keys), daemon=True)
        self.proc.start()
        self.lines, self.last, self.gone = [], 0.0, False

    def send(self, gray, state, every=1 / 30):
        now = time.time()
        if now - self.last < every:
            return
        self.last = now
        if gray is not None:
            self.frame[:] = gray
        try:
            self.states.put_nowait(state)
        except queue.Full:
            pass

    def key(self, *_):
        """Next key as a number, 255 = none (same as cv2.waitKey(1) & 0xFF)."""
        try:
            return self.keys.get_nowait()
        except queue.Empty:
            if self.gone or self.proc.is_alive():
                return 255
            self.gone = True                 # windows closed: quit ONCE, a second q would stop the way down
            print("The windows were closed: going down.")
            return ord('q')

    def close(self):
        try:
            self.states.put({"quit": True}, timeout=0.5)
        except queue.Full:
            pass
        self.proc.join(1.5)
        if self.proc.is_alive():
            self.proc.terminate()
        self.shm.close()
        try:
            self.shm.unlink()
        except FileNotFoundError:
            pass


# ---------------- drawing helpers ----------------
class Pen:
    """Smooth text (cached) and see-through cards on top of OpenCV pictures."""
    def __init__(self):
        from PIL import Image, ImageDraw, ImageFont
        self.pil, self.fonts, self.cache = (Image, ImageDraw, ImageFont), {}, {}

    def sprite(self, s, size, style):
        k = (s, size, style)
        if k not in self.cache:
            if len(self.cache) > 1500:
                self.cache.clear()
            Image, Draw, Font = self.pil
            if (size, style) not in self.fonts:
                self.fonts[size, style] = Font.truetype(FONT % style, size)
            f = self.fonts[size, style]
            x0, _, x1, _ = f.getbbox(s)
            up, down = f.getmetrics()
            im = Image.new("L", (max(1, x1 + 2), up + down), 0)
            Draw.Draw(im).text((0, 0), s, 255, font=f)
            self.cache[k] = np.asarray(im, np.float32)[:, :, None] / 255.0
        return self.cache[k]

    def text(self, img, s, x, y, size=15, color=INK, style="", align="l"):
        """style: "" normal, "-Bold", "Mono", "Mono-Bold". align: l, c, r. Returns the width."""
        a = self.sprite(str(s), size, style)
        h, w = a.shape[:2]
        x = int(x - (w if align == "r" else w / 2 if align == "c" else 0)); y = int(y)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
        if x1 > x0 and y1 > y0:
            a = a[y0 - y:y1 - y, x0 - x:x1 - x]
            p = img[y0:y1, x0:x1]
            p[:] = (p * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)
        return w


def card(img, x, y, w, h, alpha=0.62, color=BACK, edge=LINE):
    import cv2
    p = img[max(0, y):y + h, max(0, x):x + w]
    p[:] = (p * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)
    if edge:
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), edge, 1, cv2.LINE_AA)


def dashed_circle(img, c, r, color, parts=40):
    import cv2
    for k in range(0, parts):
        cv2.ellipse(img, c, (int(r), int(r)), 0, 360 * k / parts, 360 * (k + 0.5) / parts, color, 1, cv2.LINE_AA)


# ---------------- the video window ----------------
S = 1.35                                 # picture scale: 864 x 648, so both windows fit on a 1280 wide screen
VW, VH, BAR = int(W * S), int(H * S), 44


class Video:
    def __init__(self, pen):
        self.pen, self.trail, self.heights = pen, deque(maxlen=45), deque(maxlen=150)
        self.flash, self.hits = 0.0, 0

    def draw(self, gray, s, fps):
        import cv2
        t, pen = time.time(), self.pen
        img = np.empty((VH + BAR, VW, 3), np.uint8)
        big = cv2.resize(gray, (VW, VH), interpolation=cv2.INTER_LINEAR)
        img[:VH] = cv2.applyColorMap(big, self.tint())
        img[VH:] = BACK
        if s.get("lines") is not None:
            self.setup(img, s["lines"])
        else:
            self.science(img[:VH], s, t)
            self.corners(img, s, fps, t)
        self.options(img, s)
        return img

    def tint(self):
        if not hasattr(self, "lut"):     # slightly blue greys, a bit darker, so the drawing stands out
            g = np.arange(256, dtype=np.float32) / 255
            self.lut = np.stack([np.clip(255 * g * k + o, 0, 255) for k, o in ((0.95, 14), (0.86, 6), (0.80, 3))], 1).astype(np.uint8)[:, None, :]
        return self.lut

    def science(self, img, s, t):
        import cv2
        pen, c = self.pen, (VW // 2, VH // 2)
        k = S / s["mmpp"]                                     # picture pixels per mm at the plate
        for mm in (25, 50, 75):
            dashed_circle(img, c, mm * k, (150, 130, 105) if mm != 50 else (190, 165, 130), 24 + mm)
            if mm * k < VW / 2 - 40:
                pen.text(img, f"{mm}", c[0] + mm * k + 4, c[1] + 2, 11, DIM)
        cv2.line(img, (c[0] - 14, c[1]), (c[0] + 14, c[1]), (200, 180, 150), 1, cv2.LINE_AA)
        cv2.line(img, (c[0], c[1] - 14), (c[0], c[1] + 14), (200, 180, 150), 1, cv2.LINE_AA)
        at = {"top": (c[0], 6, "c"), "bottom": (c[0], VH - 24, "c"), "left": (8, c[1] - 9, "l"), "right": (VW - 8, c[1] - 9, "r")}
        opp = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
        f, r = s["edges"]
        for edge, name in ((f, "M1 front"), (opp[f], "M3 back"), (r, "M4 right"), (opp[r], "M2 left")):
            x, y, al = at[edge]
            pen.text(img, name, x, y, 13, AMBER, "-Bold", al)
        bar = 20 * k                                          # scale bar
        x0, y0 = c[0] - bar / 2, VH - 34
        cv2.line(img, (int(x0), y0), (int(x0 + bar), y0), INK, 2, cv2.LINE_AA)
        pen.text(img, "20 mm", c[0], y0 - 18, 11, INK, "", "c")

        if s.get("path"):                                     # the shape it should follow
            cv2.polylines(img, [(np.array(s["path"]) * S).astype(np.int32)], True, (150, 110, 200), 1, cv2.LINE_AA)
        b = s.get("ball")
        if b:
            if not self.trail or self.trail[-1][:2] != b[:2]:
                self.trail.append((b[0], b[1], t))
        while self.trail and t - self.trail[0][2] > 1.5:
            self.trail.popleft()
        p = list(self.trail)
        for i in range(1, len(p)):
            a = i / len(p)
            cv2.line(img, (int(p[i - 1][0] * S), int(p[i - 1][1] * S)), (int(p[i][0] * S), int(p[i][1] * S)),
                     tuple(int(v * (0.25 + 0.75 * a)) for v in CYAN), 1 + int(2 * a), cv2.LINE_AA)
        if s.get("target"):
            q = tuple(int(v * S) for v in s["target"])
            cv2.drawMarker(img, q, VIOLET, cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
        if s.get("land"):                                     # where it will come down
            q = tuple(int(v * S) for v in s["land"])
            cv2.circle(img, q, 13, RED, 2, cv2.LINE_AA)
            cv2.circle(img, q, 3, RED, -1, cv2.LINE_AA)
        if b:
            q, rad = (int(b[0] * S), int(b[1] * S)), int(b[2] * S)
            col = GREEN if b[3] > 0.6 else AMBER
            cv2.circle(img, q, rad, col, 2, cv2.LINE_AA)
            for a in range(0, 360, 30):                       # tick marks like on an instrument
                ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
                cv2.line(img, (int(q[0] + (rad + 4) * ca), int(q[1] + (rad + 4) * sa)),
                         (int(q[0] + (rad + (11 if a % 90 == 0 else 7)) * ca), int(q[1] + (rad + (11 if a % 90 == 0 else 7)) * sa)), col, 1, cv2.LINE_AA)
            cv2.drawMarker(img, q, col, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
            v = s.get("arrow")
            if v and math.hypot(*v) * S > 6:
                cv2.arrowedLine(img, q, (int(q[0] + v[0] * S), int(q[1] + v[1] * S)), CYAN, 2, cv2.LINE_AA, 0, 0.2)
        elif s.get("ghost"):
            g = s["ghost"]
            dashed_circle(img, (int(g[0] * S), int(g[1] * S)), g[2] * S, AMBER)
            pen.text(img, "predicted", g[0] * S, g[1] * S - 8, 13, AMBER, "", "c")

    def corners(self, img, s, fps, t):
        import cv2
        pen = self.pen
        # top left: mode and speed
        card(img, 10, 10, 196, 84)
        pen.text(img, s["mode"], 22, 15, 20, CYAN if s["mode"] == "BALANCE" else AMBER, "-Bold")
        if s.get("land"):
            pen.text(img, f"lands in {max(0, s['land_ms']):.0f} ms", 22, 41, 13, RED, "-Bold")
        else:
            pen.text(img, s["phase"], 22, 41, 13, INK)
        f = s["fps"]
        pen.text(img, f"{f:.0f} fps", 22, 64, 15, GREEN if f > 105 else AMBER if f > 80 else RED, "Mono-Bold")
        pen.text(img, f"screen {fps:.0f}", 104, 67, 12, DIM, "Mono")
        # top right: hits, or tracking error when balancing
        card(img, VW - 176, 10, 166, 100)
        if s["mode"] == "BOUNCE":
            if s["hits"] != self.hits:
                self.hits, self.flash = s["hits"], t
            glow = max(0.0, 1 - (t - self.flash) / 0.35)
            col = tuple(int(a + (b - a) * glow) for a, b in zip(INK, AMBER))
            pen.text(img, s["hits"], VW - 93, 12, 50, col, "-Bold", "c")
            goal = f"of {s['goal']}" if s["goal"] else "hits"
            pen.text(img, f"{goal}    best {s['best']}", VW - 93, 78, 14, DIM, "", "c")
        else:
            pen.text(img, "ERROR", VW - 93, 18, 12, DIM, "-Bold", "c")
            e = s.get("error")
            pen.text(img, "--" if e is None else f"{e:.1f}", VW - 93, 32, 36, INK, "-Bold", "c")
            pen.text(img, "mm from " + ("target" if s.get("target") else "middle"), VW - 93, 80, 13, DIM, "", "c")
        # bottom left: numbers
        rows = [("x", s.get("x"), "mm"), ("y", s.get("y"), "mm"), ("z", s.get("z"), "mm"), ("v", s.get("speed"), "m/s")]
        card(img, 10, VH - 112, 168, 102)
        for i, (n, v, unit) in enumerate(rows):
            y = VH - 107 + 23 * i
            pen.text(img, n, 22, y, 15, CYAN, "Mono-Bold")
            pen.text(img, "--" if v is None else f"{v:+.2f}" if unit == "m/s" else f"{v:+.0f}", 118, y, 15, INK, "Mono-Bold", "r")
            pen.text(img, unit, 126, y + 2, 12, DIM)
        # bottom right: height over time, or the tilt of the plate
        x0, y0, w, h = VW - 246, VH - 112, 236, 102
        card(img, x0, y0, w, h)
        if s["mode"] == "BOUNCE":
            self.heights.append((t, s.get("z")))
            top = max(150.0, s["height"] * 1.35)
            fx = lambda q: int(x0 + w - 8 - (t - q) / 4.0 * (w - 44))
            fy = lambda z: int(y0 + h - 10 - np.clip(z, 0, top) / top * (h - 30))
            for z in (0, s["height"]):
                cv2.line(img, (x0 + 36, fy(z)), (x0 + w - 8, fy(z)), LINE if z == 0 else AMBER, 1, cv2.LINE_AA)
                pen.text(img, f"{z:.0f}", x0 + 32, fy(z) - 8, 11, DIM if z == 0 else AMBER, "Mono", "r")
            pts = [(fx(q), fy(z)) if z is not None and t - q < 4 else None for q, z in self.heights]
            for a, b in zip(pts, pts[1:]):
                if a and b:
                    cv2.line(img, a, b, CYAN, 2, cv2.LINE_AA)
            pen.text(img, "height, mm  (4 s)", x0 + w - 8, y0 + 3, 11, DIM, "", "r")
        else:
            c, r = (x0 + 52, y0 + 51), 40                     # spirit level
            cv2.circle(img, c, r, LINE, 1, cv2.LINE_AA); cv2.circle(img, c, r // 2, LINE, 1, cv2.LINE_AA)
            roll, pitch = s["tilt"]
            cv2.circle(img, (int(c[0] + np.clip(pitch / 6, -1, 1) * r), int(c[1] - np.clip(roll / 6, -1, 1) * r)), 6, GREEN, -1, cv2.LINE_AA)
            pen.text(img, "PLATE TILT", x0 + 106, y0 + 8, 11, DIM, "-Bold")
            pen.text(img, f"back  {roll:+.1f}°", x0 + 106, y0 + 26, 13, INK, "Mono")
            pen.text(img, f"right {pitch:+.1f}°", x0 + 106, y0 + 46, 13, INK, "Mono")
            pen.text(img, f"lift  {s['lift']:+.0f} mm", x0 + 106, y0 + 66, 13, INK, "Mono")
        if s.get("msg"):                                      # one short instruction, out of the middle
            w = pen.sprite(s["msg"], 17, "-Bold").shape[1] + 28
            card(img, (VW - w) // 2, 30, w, 34, 0.75, BACK, AMBER)
            pen.text(img, s["msg"], VW / 2, 36, 17, AMBER, "-Bold", "c")

    def setup(self, img, lines):
        lines = [l for l in lines if l]
        h = 30 + 28 * len(lines)
        y = VH - h - 20
        card(img, 90, y, VW - 180, h, 0.78, BACK, AMBER)
        for i, l in enumerate(lines):
            self.pen.text(img, l, VW / 2, y + 12 + 28 * i, 21 if i == 0 else 16, AMBER if i == 0 else INK, "-Bold" if i == 0 else "", "c")

    def options(self, img, s):
        keys = s.get("keys") or [("Enter", "yes"), ("u / j", "up / down"), ("q", "stop")]
        x = 16
        for k, what in keys:
            w = self.pen.sprite(k, 13, "Mono-Bold").shape[1] + 12
            card(img, x, VH + 10, w, 24, 1.0, CARD, DIM)
            self.pen.text(img, k, x + 6, VH + 14, 13, INK, "Mono-Bold")
            x += w + 6 + self.pen.text(img, what, x + w + 6, VH + 14, 13, DIM) + 16


# ---------------- the control panel ----------------
PW, PH = 390, 764


class Panel:
    def __init__(self, pen):
        self.pen, self.buttons, self.pressed = pen, [], (None, 0.0)

    def button(self, img, x, y, w, h, label, key, on=False, color=CYAN, size=15):
        import cv2
        hot = self.pressed[0] == (x, y) and time.time() - self.pressed[1] < 0.15
        cv2.rectangle(img, (x, y), (x + w, y + h), color if on or hot else CARD, -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), color if on else LINE, 1, cv2.LINE_AA)
        self.pen.text(img, label, x + w / 2, y + h / 2 - size * 0.62, size, BACK if on or hot else INK, "-Bold", "c")
        self.buttons.append((x, y, w, h, key))

    def stepper(self, img, y, label, value, less, more):
        self.pen.text(img, label, 18, y + 6, 14, DIM)
        self.button(img, 186, y, 38, 30, "−", less)
        self.pen.text(img, value, 276, y + 5, 16, INK, "Mono-Bold", "c")
        self.button(img, 332, y, 38, 30, "+", more)

    def title(self, img, y, s):
        import cv2
        w = self.pen.text(img, s, 18, y, 12, AMBER, "-Bold")
        cv2.line(img, (26 + w, y + 8), (PW - 18, y + 8), LINE, 1, cv2.LINE_AA)

    def draw(self, s):
        img = np.full((PH, PW, 3), BACK, np.uint8)
        self.buttons = []
        pen = self.pen
        pen.text(img, "BALL BOUNCING BUDDY", PW / 2, 10, 19, INK, "-Bold", "c")
        if s.get("lines") is not None:
            pen.text(img, "Getting ready: follow the video window", PW / 2, 46, 14, DIM, "", "c")
            self.button(img, 18, 90, 172, 54, "UP 1°", "u")
            self.button(img, 200, 90, 172, 54, "DOWN 1°", "j")
            self.button(img, 18, 156, 354, 60, "YES / NEXT", "\r", True, GREEN, 18)
            self.button(img, 18, 230, 354, 44, "STOP", "q", False, RED)
            return img
        bal = s["mode"] == "BALANCE"
        self.button(img, 18, 44, 172, 46, "BALANCE", "n", bal, CYAN, 17)
        self.button(img, 200, 44, 172, 46, "BOUNCE", "m", not bal, AMBER, 17)
        if bal:
            self.title(img, 104, "SHAPE")
            for i, (k, name) in enumerate((("0", "middle"), ("1", "circle"), ("2", "square"), ("3", "triangle"), ("4", "star"), ("5", "figure 8"))):
                self.button(img, 18 + 120 * (i % 3), 128 + 42 * (i // 3), 112, 34, name, k, s["shape"] == k, VIOLET, 14)
            self.stepper(img, 218, "Size", f"{s['size']:.0f} mm", "[", "]")
            self.stepper(img, 254, "Speed", f"x{s['rate']:.1f}", ",", ".")
            self.stepper(img, 290, "Plate height", f"{s['lift_goal']:.0f}/{s['lift_top']:.0f}", "j", "u")
        else:
            self.title(img, 104, "START")
            go = s["phase_id"] in ("LAUNCH", "AIR")
            self.button(img, 18, 128, 228, 50, "STOP BOUNCING" if go else "START BY ITSELF", "b", go or s["armed"], RED if go else GREEN, 16)
            self.button(img, 254, 128, 118, 50, "REPEAT", "a", s["auto"], GREEN, 14)
            self.title(img, 192, "BOUNCE HEIGHT")
            for i, (k, mm) in enumerate((("6", 120), ("7", 200), ("8", 350), ("9", 500))):
                self.button(img, 18 + 90 * i, 214, 82, 34, f"{mm}", k, abs(s["height"] - mm) < 1, AMBER, 15)
            self.stepper(img, 254, "Fine", f"{s['height']:.0f} mm", "j", "u")
            self.stepper(img, 290, "Stop after", f"{s['goal']} hits" if s["goal"] else "never", "[", "]")
        self.title(img, 334, "TUNING")
        self.stepper(img, 356, "Balance strength", f"{s['gain']:.1f}", "-", "+")
        self.stepper(img, 392, "Ball darkness", f"{s['dark_pct']} %", "<", ">")
        if bal:
            self.stepper(img, 428, "Level back", f"{s['trim'][0]:+.1f}°", "s", "w")
            self.stepper(img, 464, "Level right", f"{s['trim'][1]:+.1f}°", "z", "x")
        else:
            pen.text(img, "Level and punch are learned by themselves:", 18, 432, 13, DIM)
            pen.text(img, f"back {s['level'][0]:+.2f}°   right {s['level'][1]:+.2f}°   punch {s['extra']:+.0f} mm/s", 18, 454, 13, INK, "Mono")
        self.chart(img, s, 508)
        self.button(img, 18, PH - 54, 112, 40, "PAUSED" if s["paused"] else "PAUSE", " ", s["paused"], AMBER, 14)
        self.button(img, 138, PH - 54, 112, 40, "SAVE", "c", False, GREEN, 14)
        self.button(img, 258, PH - 54, 114, 40, "QUIT", "q", False, RED, 14)
        return img

    def chart(self, img, s, y):
        import cv2
        pen, h = self.pen, 150
        self.title(img, y, "LANDINGS AND RISE" if s["mode"] == "BOUNCE" else "MOTORS")
        y += 22
        if s["mode"] == "BOUNCE":
            c, r = (92, y + h // 2), 66                       # target board, 40 mm radius
            for q in (1.0, 0.5, 0.25):
                cv2.circle(img, c, int(r * q), LINE, 1, cv2.LINE_AA)
            pen.text(img, "40 mm", c[0] + r - 6, y + 2, 10, DIM)
            pts = s["landings"]
            for i, (x, yy) in enumerate(pts):
                a = (i + 1) / len(pts)
                q = (int(c[0] + np.clip(x / 40, -1.1, 1.1) * r), int(c[1] - np.clip(yy / 40, -1.1, 1.1) * r))
                cv2.circle(img, q, 4 if i == len(pts) - 1 else 3, RED if i == len(pts) - 1 else tuple(int(v * (0.3 + 0.7 * a)) for v in CYAN), -1, cv2.LINE_AA)
            rise, top = s["rises"][-24:], max(150.0, s["height"] * 1.35)
            x0, x1, y1 = 180, PW - 20, y + h - 8
            cv2.line(img, (x0, y1), (x1, y1), LINE, 1)
            for i, v in enumerate(rise):
                x = int(x0 + i * (x1 - x0) / 24)
                cv2.rectangle(img, (x, int(y1 - min(v, top) / top * (h - 30))), (x + 5, y1), CYAN, -1)
            gy = int(y1 - s["height"] / top * (h - 30))
            cv2.line(img, (x0, gy), (x1, gy), AMBER, 1, cv2.LINE_AA)
            if rise:
                pen.text(img, f"avg {np.mean(rise):.0f} ± {np.std(rise):.0f} mm", x1, y - 2, 12, INK, "Mono", "r")
        else:
            for i, (n, v) in enumerate(zip(("M1 front", "M2 left", "M3 back", "M4 right"), s["motors"])):
                yy = y + 8 + i * 32
                pen.text(img, n, 18, yy, 13, DIM)
                x0, x1 = 100, 300
                cv2.rectangle(img, (x0, yy + 3), (x1, yy + 13), CARD, -1)
                z = x0 + int((0 + 20) / 65 * (x1 - x0))
                e = x0 + int((np.clip(v, -20, 45) + 20) / 65 * (x1 - x0))
                cv2.rectangle(img, (min(z, e), yy + 3), (max(z, e), yy + 13), CYAN, -1)
                cv2.line(img, (z, yy), (z, yy + 16), INK, 1)
                pen.text(img, f"{v:+.1f}°", PW - 20, yy, 14, INK, "Mono", "r")

    def click(self, x, y):
        for bx, by, w, h, key in self.buttons:
            if bx <= x <= bx + w and by <= y <= by + h:
                self.pressed = ((bx, by), time.time())
                return key
        return None


def window_process(shm_name, states, keys):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")          # lets us place the windows
    os.environ.setdefault("QT_LOGGING_RULES", "*=false")
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)             # the engine decides when to stop
    import cv2
    cv2.setNumThreads(1)
    shm = shared_memory.SharedMemory(name=shm_name)
    frame = np.ndarray((H, W), np.uint8, shm.buf)
    pen = Pen(); video, panel = Video(pen), Panel(pen)
    flags = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL
    size = float(os.environ.get("BUDDY_SCALE", "1.0"))
    for name, w, h, x in (("Ball Buddy - camera", VW, VH + BAR, 0), ("Ball Buddy - controls", PW, PH, int(VW * size) + 8)):
        cv2.namedWindow(name, flags)
        cv2.resizeWindow(name, int(w * size), int(h * size))
        cv2.moveWindow(name, x, 0)

    def mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            k = panel.click(x, y)
            if k:
                keys.put(ord(k))
    cv2.setMouseCallback("Ball Buddy - controls", mouse)
    fps, t0, n = 0.0, time.time(), 0
    state, last_panel = None, 0.0
    while True:
        try:
            state = states.get(timeout=0.03)
            if state.get("quit"):
                break
            cv2.imshow("Ball Buddy - camera", video.draw(frame.copy(), state, fps))
            n += 1
            if time.time() - last_panel > 0.09:              # the panel needs only 10 pictures a second
                last_panel = time.time()
                cv2.imshow("Ball Buddy - controls", panel.draw(state))
        except queue.Empty:
            pass
        except Exception as e:                                # a drawing mistake must never stop the machine
            print("Display:", repr(e))
        if time.time() - t0 > 1:
            fps, t0, n = n / (time.time() - t0), time.time(), 0
        k = cv2.waitKey(1) & 0xFF
        if k != 255:
            keys.put(k)
        if n > 2 and cv2.getWindowProperty("Ball Buddy - camera", cv2.WND_PROP_VISIBLE) < 1:
            break                                            # closed with the X button
    cv2.destroyAllWindows()
    del frame, video
    shm.close()
