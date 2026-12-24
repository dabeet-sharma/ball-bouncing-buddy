"""Ball Bouncer - the window of buddy.py: the annotated video with the controls at the bottom.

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
        self.lines, self.last, self.gone, self.on_click = [], 0.0, False, None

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
            k = self.keys.get_nowait()
            if isinstance(k, tuple):         # a click in the picture
                if self.on_click:
                    self.on_click(k[1], k[2])
                return 255
            return k
        except queue.Empty:
            if self.gone or self.proc.is_alive():
                return 255
            self.gone = True                 # windows closed: quit ONCE, a second q would stop the way down
            print("The window was closed: going down.")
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
S = 1.6                                  # picture scale: 1024 x 768
VW, VH, BAR = int(W * S), int(H * S), 104


class Video:
    def __init__(self, pen):
        self.pen, self.bar = pen, Bar(pen)
        self.trail, self.heights = deque(maxlen=45), deque(maxlen=150)
        self.flash, self.hits = 0.0, 0

    def draw(self, gray, s, fps):
        import cv2
        t, pen = time.time(), self.pen
        img = np.empty((VH + BAR, VW, 3), np.uint8)
        big = cv2.resize(gray, (VW, VH), interpolation=cv2.INTER_LINEAR)
        img[:VH] = cv2.applyColorMap(big, self.tint())
        img[VH:] = BACK
        if s.get("lines") is not None:
            self.setup(img, s)
        else:
            self.science(img[:VH], s, t)
            self.corners(img, s, fps, t)
        cv2.line(img, (0, VH), (VW, VH), LINE, 1)
        self.bar.draw(img, s.get("bar") or [])
        if s.get("help"):
            self.help(img, s["help"])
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

        dots = s.get("dots") or []                            # the last landings
        for i, d in enumerate(dots):
            a = 0.35 + 0.65 * (i + 1) / len(dots)
            cv2.circle(img, (int(d[0] * S), int(d[1] * S)), 3, tuple(int(v * a) for v in VIOLET), -1, cv2.LINE_AA)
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
            rise = s["rises"][-10:]
            pen.text(img, "height, mm" + (f"    last 10: {np.mean(rise):.0f} ± {np.std(rise):.0f}" if rise else ""), x0 + w - 8, y0 + 3, 11, INK if rise else DIM, "", "r")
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

    def setup(self, img, s):
        """Start-up and calibration: one card that says what to do now."""
        import cv2
        lines, step = [l for l in s["lines"] if l] or [""], s.get("step")
        w, h = 700, 34 + 40 + 28 * (len(lines) - 1) + (26 if step else 0)
        x, y = (VW - w) // 2, VH - h - 22
        card(img, x, y, w, h, 0.85, BACK, AMBER)
        yy = y + 14
        if step:
            n, total, title = step
            self.pen.text(img, f"CALIBRATION  {n} of {total}   {title}", x + 24, yy, 13, DIM, "-Bold")
            for i in range(total):
                c = (x + w - 24 - 20 * (total - 1 - i), yy + 9)
                cv2.circle(img, c, 6, GREEN if i < n - 1 else AMBER if i == n - 1 else LINE, -1, cv2.LINE_AA)
            yy += 28
        self.pen.text(img, lines[0], VW / 2, yy, 23, AMBER, "-Bold", "c")
        for i, l in enumerate(lines[1:]):
            self.pen.text(img, l, VW / 2, yy + 36 + 28 * i, 16, INK, "", "c")
        self.pen.text(img, "BALL BOUNCING BUDDY", 22, 16, 20, INK, "-Bold")

    def help(self, img, rows):
        """The less used keys, on a card (h shows and hides it)."""
        w, h = 520, 64 + 34 * len(rows)
        x, y = (VW - w) // 2, (VH - h) // 2
        card(img, x, y, w, h, 0.9, BACK, AMBER)
        self.pen.text(img, "MORE CONTROLS", VW / 2, y + 12, 18, AMBER, "-Bold", "c")
        for i, (keys, what, value) in enumerate(rows):
            yy, xx = y + 50 + 34 * i, x + 24
            for k in keys:
                xx = self.bar.cap(img, xx, yy, k) + 6
            self.pen.text(img, what, x + 150, yy + 4, 15, INK)
            self.pen.text(img, value, x + w - 24, yy + 4, 15, CYAN, "Mono-Bold", "r")


UP, DOWN, LEFT, RIGHT = 1, 2, 3, 4                 # our codes for the arrow keys
NAMES = {UP: "↑", DOWN: "↓", LEFT: "←", RIGHT: "→", 13: "Enter", 32: "Space"}


class Bar:
    """The controls at the bottom. Every key drawn here can also be clicked."""
    def __init__(self, pen):
        self.pen, self.spots, self.pressed = pen, [], (None, 0.0)

    def press(self, k):
        self.pressed = (k, time.time())

    def hot(self, k):
        return self.pressed[0] == k and time.time() - self.pressed[1] < 0.18

    def cap(self, img, x, y, k):
        """One key, drawn like a key on a keyboard. -> x where it ends"""
        import cv2
        k = ord(k) if isinstance(k, str) else k
        name = NAMES.get(k, chr(k))
        w = max(28, self.pen.sprite(name, 15, "-Bold").shape[1] + 14)
        cv2.rectangle(img, (x, y + 2), (x + w, y + 28), LINE, -1)
        cv2.rectangle(img, (x, y), (x + w, y + 25), AMBER if self.hot(k) else CARD, -1)
        cv2.rectangle(img, (x, y), (x + w, y + 25), DIM, 1, cv2.LINE_AA)
        self.pen.text(img, name, x + w / 2 + 1, y + 3, 15, BACK if self.hot(k) else INK, "-Bold", "c")
        self.spots.append((x, y, x + w, y + 28, k))
        return x + w

    def key_width(self, k):
        return self.pen.sprite(NAMES.get(ord(k) if isinstance(k, str) else k, k), 12, "Mono-Bold").shape[1]

    def width(self, item):
        kind = item[0]
        if kind == "tab":
            return self.pen.sprite(item[2], 15, "-Bold").shape[1] + self.key_width(item[1]) + 38
        caps = sum(max(28, self.pen.sprite(NAMES.get(ord(k) if isinstance(k, str) else k, k if isinstance(k, str) else ""), 15, "-Bold").shape[1] + 14) + 5 for k in item[1])
        text = self.pen.sprite(item[2], 14, "").shape[1] + 5
        return caps + text + (self.pen.sprite(item[3], 15, "Mono-Bold").shape[1] + 7 if item[3] else 0)

    def draw(self, img, rows):
        """rows of ("tab", key, text, on, colour) or ("keys", (keys...), text, value)"""
        import cv2
        self.spots = []
        for r, items in enumerate(rows):
            y = VH + (12 + 46 * r if len(rows) > 1 else 36)
            w = [self.width(i) for i in items]
            gap = min(26, max(6, (VW - 28 - sum(w)) // max(1, len(items) - 1)))
            x = 14
            for item, wide in zip(items, w):
                if item[0] == "tab":
                    _, k, text, on, col = item
                    code = ord(k) if isinstance(k, str) else k
                    fill = col if on or self.hot(code) else CARD
                    cv2.rectangle(img, (x, y - 2), (x + wide - 10, y + 30), fill, -1)
                    cv2.rectangle(img, (x, y - 2), (x + wide - 10, y + 30), col if on else LINE, 1, cv2.LINE_AA)
                    ink = BACK if on or self.hot(code) else INK
                    self.pen.text(img, NAMES.get(code, k), x + 9, y + 5, 12, ink if on else AMBER, "Mono-Bold")
                    self.pen.text(img, text, x + 9 + self.key_width(k) + 9, y + 4, 15, ink, "-Bold")
                    self.spots.append((x, y - 2, x + wide - 10, y + 30, code))
                else:
                    xx = x
                    for k in item[1]:
                        xx = self.cap(img, xx, y, k) + 5
                    xx += self.pen.text(img, item[2], xx, y + 5, 14, DIM) + 5
                    if item[3]:
                        self.pen.text(img, item[3], xx, y + 4, 15, INK, "Mono-Bold")
                x += wide + gap

    def click(self, x, y):
        for x0, y0, x1, y1, k in reversed(self.spots):
            if x0 <= x <= x1 and y0 <= y <= y1:
                self.press(k)
                return k
        return None


ARROWS = {0xFF52: UP, 0xFF54: DOWN, 0xFF51: LEFT, 0xFF53: RIGHT}


def read_key(cv2):
    """waitKey, with our own codes for the arrow keys. 255 = nothing."""
    k = cv2.waitKeyEx(1)
    if k < 0:
        return 255
    k &= 0xFFFFFF
    if k & 0xFFFF in ARROWS:
        return ARROWS[k & 0xFFFF]
    if k in (0xFF8D, 10):                          # Enter on the number pad
        return 13
    if 0xFFB0 <= k <= 0xFFB9:                      # digits on the number pad
        return k - 0xFFB0 + ord("0")
    if k in (0xFFAB, 0xFFAD):                      # + and - on the number pad
        return ord("+" if k == 0xFFAB else "-")
    if k > 255:                                    # shift, ctrl, F1...: not ours
        return 255
    return ord(chr(k).lower())


def window_process(shm_name, states, keys):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")          # lets us place the windows
    os.environ.setdefault("QT_LOGGING_RULES", "*=false")
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)             # the engine decides when to stop
    import cv2
    cv2.setNumThreads(1)
    shm = shared_memory.SharedMemory(name=shm_name)
    frame = np.ndarray((H, W), np.uint8, shm.buf)
    video = Video(Pen())
    name, size = "Ball Bouncing Buddy", float(os.environ.get("BUDDY_SCALE", "0.95"))
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    # no moveWindow: a fixed place can lie outside the screen (it did, 24 Dec); the desktop finds a visible one
    cv2.resizeWindow(name, int(VW * size), int((VH + BAR) * size))

    def mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            k = video.bar.click(x, y)
            if k:
                keys.put(k)
            elif y < VH:
                keys.put(("click", int(x / S), int(y / S)))
    cv2.setMouseCallback(name, mouse)
    fps, t0, n, shown = 0.0, time.time(), 0, False
    while True:
        try:
            state = states.get(timeout=0.03)
            if state.get("quit"):
                break
            cv2.imshow(name, video.draw(frame.copy(), state, fps))
            n, shown = n + 1, True
        except queue.Empty:
            pass
        except Exception as e:                                # a drawing mistake must never stop the machine
            print("Display:", repr(e))
        if time.time() - t0 > 1:
            fps, t0, n = n / (time.time() - t0), time.time(), 0
        k = read_key(cv2)
        if k != 255:
            video.bar.press(k)
            keys.put(k)
        if shown and cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
            break                                            # closed with the X button
    cv2.destroyAllWindows()
    del frame, video
    shm.close()
