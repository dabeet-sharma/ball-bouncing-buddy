"""Ball Bouncer - the window of buddy.py: the live picture, and sliders, switches and buttons under it.

Runs in its own process, so drawing never slows down the control loop. The engine sends pictures through
shared memory and numbers through a queue. Back come keys (numbers), ("set", name, value) from sliders and
switches, and ("click", x, y) from the picture during the camera setup.

Everything is drawn in "points" on a canvas that is scaled to the window: 1000 x 1180 when the window is
tall (sliders under the picture), 1500 x 860 when it is wide (sliders next to it). The buttons are always one row at the bottom.
"""
import math, multiprocessing as mp, os, queue, time
from collections import deque
from multiprocessing import shared_memory
import numpy as np

W, H = 640, 480
UP, DOWN, LEFT, RIGHT = 1, 2, 3, 4                 # our codes for the arrow keys
GOALS = list(range(1, 20)) + list(range(20, 100, 5)) + list(range(100, 501, 25)) + [0]      # hits, 0 = never stop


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
        self.on_click = self.on_set = None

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
        """Next key as a number, 255 = none (same as cv2.waitKey(1) & 0xFF). Sliders and clicks are handled on the way."""
        while True:
            try:
                k = self.keys.get_nowait()
            except queue.Empty:
                if self.gone or self.proc.is_alive():
                    return 255
                self.gone = True                 # window gone: quit ONCE, a second q would stop the way down
                print("The window was closed: going down.")
                return ord('q')
            if not isinstance(k, tuple):
                return k
            if k[0] == "click" and self.on_click:
                self.on_click(k[1], k[2])
            elif k[0] == "set" and self.on_set:
                self.on_set(k[1], k[2])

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


def window_process(shm_name, states, keys):
    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    os.environ.setdefault("QT_LOGGING_RULES", "*=false")
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)             # the engine decides when to stop
    from PyQt5.QtWidgets import QApplication
    shm = shared_memory.SharedMemory(name=shm_name)
    app = QApplication(["Ball Bouncing Buddy"])
    win = make_window(np.ndarray((H, W), np.uint8, shm.buf), states, keys)
    win.open()
    app.exec_()
    win.frame = None
    shm.close()


def make_window(frame, states, keys):
    """Builds the window. Qt is only loaded here, so the engine never needs it."""
    import cv2
    from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
    from PyQt5.QtGui import (QBrush, QColor, QConicalGradient, QFont, QFontDatabase, QFontMetricsF, QImage, QLinearGradient, QPainter,
                             QPainterPath, QPen, QPixmap, QPolygonF, QRadialGradient)
    from PyQt5.QtWidgets import QApplication, QWidget

    def rgb(h, a=1.0):
        c = QColor(h)
        c.setAlphaF(a)
        return c

    # deep ink blue, and one pair of colours for each mode: sea green to blue for balancing, orange to pink for bouncing
    BACK, CARD, FILL, FILL2 = rgb("#090D14"), rgb("#131A25"), rgb("#1D2634"), rgb("#2B3647")
    WHITE, GRAY, DIM, HAIR = rgb("#F4F7FA"), rgb("#A3B1C2"), rgb("#74859A"), rgb("#FFFFFF", 0.08)
    MINT, SKY, AMBER, PINK = rgb("#5DF2C2"), rgb("#2FB9F2"), rgb("#FFB457"), rgb("#FF5C86")
    GREEN, ORANGE, RED, STOP = rgb("#5DF2C2"), rgb("#FFC658"), rgb("#FF6B7D"), rgb("#E63B57")
    CYAN, VIOLET, INK = rgb("#8AD8FF"), rgb("#C3A6FF"), rgb("#07131B")
    GLASS = rgb("#0B111B", 0.70)
    have = set(QFontDatabase().families())
    FAMILY = next((f for f in ("Inter", "Piboto", "DejaVu Sans") if f in have), "Sans Serif")
    L, C, R = Qt.AlignLeft, Qt.AlignHCenter, Qt.AlignRight
    ARROWS = {Qt.Key_Up: UP, Qt.Key_Down: DOWN, Qt.Key_Left: LEFT, Qt.Key_Right: RIGHT, Qt.Key_Return: 13, Qt.Key_Enter: 13}

    def star_points():
        return [(math.sin(math.radians(36 * k)) * (1 if k % 2 == 0 else 0.42),
                 -math.cos(math.radians(36 * k)) * (1 if k % 2 == 0 else 0.42)) for k in range(10)]
    ring = [2 * math.pi * k / 60 for k in range(60)]
    ICONS = {"1": [(math.cos(a), math.sin(a)) for a in ring], "2": [(-0.85, -0.85), (0.85, -0.85), (0.85, 0.85), (-0.85, 0.85)],
             "3": [(0, -0.95), (0.95, 0.75), (-0.95, 0.75)], "4": star_points(),
             "5": [(1.15 * math.sin(a), 0.6 * math.sin(2 * a)) for a in ring]}
    SHAPES = (("0", "Middle"), ("1", "Circle"), ("2", "Square"), ("3", "Triangle"), ("4", "Star"), ("5", "Figure 8"))

    class Window(QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Ball Bouncing Buddy")
            self.setMouseTracking(True)
            self.setAttribute(Qt.WA_OpaquePaintEvent)
            self.setMinimumSize(480, 420)
            self.frame, self.s, self.picture = frame, {}, None
            self.spots, self.hold, self.mouse = [], None, QPointF(-1, -1)
            self.k, self.ox, self.oy, self.wide = 1.0, 0.0, 0.0, False
            self.local, self.eased, self.flash = {}, {}, {}
            self.sheet, self.moving, self.painted = False, False, time.time()
            self.trail, self.heights, self.hit_at, self.hits = deque(maxlen=60), deque(maxlen=160), 0.0, 0
            self.asked_quit, self.fps_n, self.fps_t, self.screen_fps = 0.0, 0, time.time(), 0.0
            self.tint = np.array([[[24 + 0.90 * g, 15 + 0.83 * g, 10 + 0.74 * g]] for g in range(256)], np.uint8)     # moonlight blue (BGR)
            self.scaled, self.corner = None, []
            self.hot, self.wall, self.dt = (MINT, SKY), None, 0.02      # the two colours of this mode; the background
            self.fonts = {}
            self.poll = QTimer(self); self.poll.timeout.connect(self.listen)
            self.again = QTimer(self); self.again.timeout.connect(self.repeat)

        def open(self):
            a = (self.screen() or QApplication.primaryScreen()).availableGeometry()
            tall = a.width() < 1.15 * a.height()
            w, h = (1000, 1180) if tall else (1500, 860)
            k = min(0.98 * a.width() / w, (a.height() - 84) / h, 1.3) * float(os.environ.get("BUDDY_SCALE", "1"))
            self.resize(int(w * k), int(h * k))              # no move(): the desktop finds a place that is visible
            self.show(); self.raise_(); self.activateWindow()
            self.poll.start(8)

        # ---------------- the link to the engine ----------------
        def listen(self):
            new = None
            try:
                while True:
                    new = states.get_nowait()
                    if new.get("quit"):
                        self.poll.stop()
                        QApplication.quit()
                        return
            except queue.Empty:
                pass
            if new is not None:
                self.take(new)
            elif self.moving and time.time() - self.painted > 0.016:
                self.update()
            parent = mp.parent_process()
            if parent is not None and not parent.is_alive():
                QApplication.quit()

        def take(self, state):
            self.picture = self.frame.copy()
            if ("mode" in state) != ("mode" in self.s):
                self.sheet, self.hold = False, None
                self.again.stop()
            self.s, now = state, time.time()
            b = state.get("ball_px")
            if b and (not self.trail or self.trail[-1][:2] != b[:2]):
                self.trail.append((b[0], b[1], now))
            if state.get("mode") == "BOUNCE":
                self.heights.append((now, state.get("z")))
                if state["hits"] != self.hits:
                    self.hits, self.hit_at = state["hits"], now
            self.update()

        def send_key(self, k):
            k = ord(k) if isinstance(k, str) else k
            now = time.time()
            self.flash[k] = now
            if k == ord('h'):
                self.sheet = not self.sheet and "mode" in self.s
            elif k == ord('q'):
                if not self.s.get("leaving") and now - self.asked_quit > 1.5:    # a second q would stop the way down
                    self.asked_quit = now
                    keys.put(k)
            else:
                keys.put(k)
            self.update()

        def send_value(self, name, value):
            if self.local.get(name, (None,))[0] != value:
                keys.put(("set", name, value))
            self.local[name] = (value, time.time())
            self.update()

        def value(self, name, real):
            """What to show: your finger first, then what the machine says."""
            v = self.local.get(name)
            if v and ((self.hold and self.hold.get("name") == name) or time.time() - v[1] < 0.4):
                return v[0]
            self.local.pop(name, None)
            return real

        # ---------------- mouse and keyboard ----------------
        def at(self, e):
            return QPointF((e.x() - self.ox) / self.k, (e.y() - self.oy) / self.k)

        def spot(self, p):
            return next((s for s in reversed(self.spots) if s["rect"].contains(p)), None)

        def mousePressEvent(self, e):
            if e.button() != Qt.LeftButton:
                return
            p = self.mouse = self.at(e)
            s = self.spot(p)
            self.hold = s
            if s is None:
                if self.sheet:
                    self.sheet = False
            elif s["kind"] == "slider":
                x = s["x0"] + s["pos"] * (s["x1"] - s["x0"])
                s["grab"] = p.x() - x if abs(p.x() - x) < 18 else 0.0
                self.drag(p)
            elif s.get("repeat"):
                self.fire(s)
                self.again.start(380)
            self.update()

        def mouseMoveEvent(self, e):
            self.mouse = self.at(e)
            if self.hold and self.hold["kind"] == "slider":
                self.drag(self.mouse)
            s = self.spot(self.mouse)
            self.setCursor(Qt.PointingHandCursor if s and s["kind"] != "wall" else Qt.ArrowCursor)
            self.update()

        def mouseReleaseEvent(self, e):
            s, self.hold, p = self.hold, None, self.at(e)
            self.again.stop()
            if s and s["kind"] in ("button", "tap") and not s.get("repeat") and s["rect"].contains(p):
                self.fire(s, p)
            self.update()

        def leaveEvent(self, e):
            self.mouse = QPointF(-1, -1)
            self.update()

        def wheelEvent(self, e):
            p = QPointF((e.position().x() - self.ox) / self.k, (e.position().y() - self.oy) / self.k)
            s = self.spot(p)
            if s and s["kind"] == "slider" and e.angleDelta().y():
                self.nudge(s, 1 if e.angleDelta().y() > 0 else -1)

        def repeat(self):
            s = self.hold
            if not s or not s["rect"].contains(self.mouse):
                return
            self.again.setInterval(55 if s["kind"] == "step" else 120)
            self.fire(s)

        def fire(self, s, p=None):
            if s["kind"] == "step":
                self.nudge(s, s["by"])
            elif s["kind"] == "tap":                          # on the picture
                r = s["rect"]
                x, y = (p.x() - r.x()) / r.width() * W, (p.y() - r.y()) / r.height() * H
                keys.put(("click", int(x), int(y)) if s["what"] == "click" else ("set", "spot", (x, y)))
            elif "set" in s:
                self.send_value(*s["set"])
            else:
                self.send_key(s["key"])

        def drag(self, p):
            s = self.hold
            u = (p.x() - s.get("grab", 0.0) - s["x0"]) / (s["x1"] - s["x0"])
            v = s["lo"] + max(0.0, min(1.0, u)) * (s["hi"] - s["lo"])
            self.put(s, v)

        def nudge(self, s, by):
            now = self.local.get(s["name"], (None,))[0]
            now = s["now"] if now is None else s["back"](now)
            self.put(s, now + by * s["step"])

        def put(self, s, v):
            v = max(s["lo"], min(s["hi"], round(v / s["step"]) * s["step"]))
            self.send_value(s["name"], s["real"](round(v, 3)))

        def keyPressEvent(self, e):
            if e.key() == Qt.Key_F11:
                self.showNormal() if self.isFullScreen() else self.showFullScreen()
                return
            if e.key() == Qt.Key_Escape:
                if self.sheet:
                    self.sheet = False
                elif self.isFullScreen():
                    self.showNormal()
                self.update()
                return
            k = ARROWS.get(e.key())
            if k is None:
                t = e.text().lower()
                if len(t) != 1 or not 32 <= ord(t) < 127:
                    return
                k = ord(t)
            if e.isAutoRepeat() and not (k in (UP, DOWN, LEFT, RIGHT) or chr(k) in "+-=_[],.uj"):
                return                                        # holding a key must not start and stop things
            self.send_key(k)

        def closeEvent(self, e):
            """The X button: put the plate down first, the engine closes the window when it is done."""
            e.ignore()
            self.send_key('q')

        # ---------------- drawing tools ----------------
        def font(self, size, weight=QFont.Normal):
            f = self.fonts.get((size, weight))
            if f is None:
                f = QFont(FAMILY)
                f.setPixelSize(size)
                f.setWeight(weight)
                if size >= 24:
                    f.setLetterSpacing(QFont.PercentageSpacing, 97.5)
                self.fonts[size, weight] = f
            return f

        def wide_of(self, s, size, weight=QFont.Normal):
            return QFontMetricsF(self.font(size, weight)).horizontalAdvance(s)

        def text(self, p, s, x, y, size=15, color=WHITE, weight=QFont.Normal, align=L):
            """y is the vertical middle of the text."""
            p.setFont(self.font(size, weight)); p.setPen(color)
            w = 1400
            x0 = x if align == L else x - w if align == R else x - w / 2
            p.drawText(QRectF(x0, y - size, w, 2 * size), int(align | Qt.AlignVCenter), str(s))

        def box(self, p, r, radius, color):
            p.setPen(Qt.NoPen); p.setBrush(color)
            p.drawRoundedRect(r, radius, radius)

        def card(self, p, r, radius=28):
            """A panel: a little lighter at the top, with a fine edge."""
            g = QLinearGradient(r.topLeft(), r.bottomLeft())
            g.setColorAt(0, rgb("#18212E")); g.setColorAt(1, CARD)
            p.setPen(QPen(HAIR, 1.2)); p.setBrush(g)
            p.drawRoundedRect(r, radius, radius)

        def glow(self, r, a=1.0):
            """The two colours of this mode, from left to right."""
            g = QLinearGradient(r.topLeft(), r.bottomRight() if r.height() > 20 else r.topRight())
            for at, c in zip((0, 1), self.hot):
                c = QColor(c); c.setAlphaF(a); g.setColorAt(at, c)
            return g

        def chosen(self, p, r, radius, u):
            """The mark of the thing that is on: tinted glass with a bright edge. u: 0..1"""
            if u > 0.01:
                p.setPen(QPen(QBrush(self.glow(r, 0.95 * u)), 1.8)); p.setBrush(self.glow(r, 0.20 * u))
                p.drawRoundedRect(r.adjusted(1, 1, -1, -1), radius, radius)

        def backdrop(self, p, bounce):
            """Dark ink with a soft light in the colour of the mode. Drawn once, then reused."""
            key = (self.width(), self.height(), bounce)
            if self.wall is None or self.wall[0] != key:
                w, h = key[:2]
                m = QPixmap(w, h); m.fill(BACK); q = QPainter(m)
                for x, y, c, a in ((0.08, 1.0, AMBER if bounce else MINT, 0.20), (0.95, 0.95, PINK if bounce else SKY, 0.20), (0.5, 0.0, PINK if bounce else SKY, 0.09)):
                    g = QRadialGradient(QPointF(x * w, y * h), 0.62 * max(w, h))
                    for at, part in ((0, 1.0), (0.45, 0.35), (1, 0.0)):
                        g.setColorAt(at, rgb(c.name(), a * part))
                    q.fillRect(m.rect(), g)
                q.end()
                self.wall, self.scaled = (key, m), None              # the round corners of the picture show it too
            p.drawPixmap(0, 0, self.wall[1])

        def ease(self, name, goal, speed=14.0):
            """A number that follows its goal smoothly."""
            v = self.eased.get(name, goal)
            v += (goal - v) * (1 - math.exp(-speed * self.dt))
            if abs(goal - v) < 0.002 * max(1.0, abs(goal)):
                v = goal
            else:
                self.moving = True
            self.eased[name] = v
            return v

        def mix(self, a, b, u):
            return QColor(*(int(x + (y - x) * u) for x, y in zip(a.getRgb(), b.getRgb())))

        def over(self, r):
            return r.contains(self.mouse)

        def down(self, r, key=None):
            code = ord(key) if isinstance(key, str) else key
            return (self.hold is not None and self.hold["rect"] == r and self.over(r)) or \
                   (code is not None and time.time() - self.flash.get(code, 0) < 0.13)

        def button(self, p, r, label, key=None, style="plain", icon=None, size=17, repeat=False, **more):
            """style: primary, go, danger, plain, quiet"""
            col = {"primary": self.hot[0], "go": self.hot[0], "danger": STOP, "plain": FILL2, "quiet": rgb("#1D2634", 0.0)}[style]
            hot, press = self.over(r), self.down(r, key)
            if press:
                self.moving = True
            col = self.mix(col, WHITE if style != "quiet" else FILL2, (0.10 if style != "quiet" else 1.0) if hot else 0.0)
            q = r.adjusted(2, 1.5, -2, -1.5) if press else r
            fill = self.mix(col, BACK, 0.18 if press else 0.0)
            if style in ("primary", "go"):
                fill = self.glow(q, 0.80 if press else 1.0 if hot else 0.94)
            self.box(p, q, min(q.height() / 2, 22), fill)
            ink = INK if style in ("primary", "go") else GRAY if style == "quiet" and not hot else WHITE
            weight = QFont.DemiBold if style in ("primary", "go", "danger") else QFont.Medium
            c = q.center()
            w = self.wide_of(label, size, weight) if label else 0
            if icon:
                self.icon(p, icon, c.x() - (w / 2 + 6 if label else 0), c.y(), 9, ink)
            if label:
                self.text(p, label, c.x() + (11 if icon else 0), c.y(), size, ink, weight, C)
            self.spots.append(dict(rect=QRectF(r), kind="button", key=key, repeat=repeat, **more))

        def icon(self, p, name, x, y, r, color):
            p.save(); p.translate(x, y); p.setBrush(Qt.NoBrush)
            pen = QPen(color, 0.22 * r, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin); p.setPen(pen)
            if name in ("play", "stop", "pause"):
                p.setPen(Qt.NoPen); p.setBrush(color)
                if name == "play":
                    path = QPainterPath(QPointF(-0.65 * r, -0.9 * r)); path.lineTo(0.95 * r, 0); path.lineTo(-0.65 * r, 0.9 * r); path.closeSubpath()
                    p.drawPath(path)
                elif name == "stop":
                    p.drawRoundedRect(QRectF(-0.8 * r, -0.8 * r, 1.6 * r, 1.6 * r), 0.25 * r, 0.25 * r)
                else:
                    for x0 in (-0.75, 0.2):
                        p.drawRoundedRect(QRectF(x0 * r, -0.85 * r, 0.55 * r, 1.7 * r), 0.15 * r, 0.15 * r)
            elif name == "power":
                p.drawArc(QRectF(-r, -r, 2 * r, 2 * r), (90 + 38) * 16, (360 - 76) * 16)
                p.drawLine(QPointF(0, -1.15 * r), QPointF(0, -0.1 * r))
            elif name == "settings":                          # two sliders
                for yy, xx in ((-0.55, 0.35), (0.55, -0.35)):
                    p.drawLine(QPointF(-r, yy * r), QPointF(r, yy * r))
                    p.setBrush(FILL); p.drawEllipse(QPointF(xx * r, yy * r), 0.34 * r, 0.34 * r); p.setBrush(Qt.NoBrush)
            elif name == "balance":                           # a ball resting on the plate
                p.drawLine(QPointF(-1.1 * r, 0.85 * r), QPointF(1.1 * r, 0.85 * r)); p.drawEllipse(QPointF(0, 0.02 * r), 0.62 * r, 0.62 * r)
            elif name == "bounce":                            # a ball above the plate, and an arrow up
                p.drawLine(QPointF(-1.1 * r, 0.95 * r), QPointF(1.1 * r, 0.95 * r)); p.drawEllipse(QPointF(-0.35 * r, -0.45 * r), 0.5 * r, 0.5 * r)
                p.drawPolyline(QPolygonF([QPointF(0.42 * r, -0.45 * r), QPointF(0.8 * r, -0.9 * r), QPointF(1.18 * r, -0.45 * r)]))
                p.drawLine(QPointF(0.8 * r, -0.85 * r), QPointF(0.8 * r, 0.45 * r))
            elif name in ("up", "down"):
                d = -1 if name == "up" else 1
                p.drawPolyline(QPolygonF([QPointF(-0.8 * r, -0.4 * d * r), QPointF(0, 0.45 * d * r), QPointF(0.8 * r, -0.4 * d * r)]))
            elif name in ("minus", "plus"):
                p.drawLine(QPointF(-0.75 * r, 0), QPointF(0.75 * r, 0))
                if name == "plus":
                    p.drawLine(QPointF(0, -0.75 * r), QPointF(0, 0.75 * r))
            p.restore()

        def slider(self, p, x, y, w, name, real_now, lo, hi, step=1.0, back=None, real=None, off=False):
            """A track with a round knob and - / + at the ends. y: middle. back / real: value -> place on the track and back."""
            back, real = back or (lambda v: v), real or (lambda v: v)
            now = max(lo, min(hi, back(self.value(name, real_now))))
            held = self.hold is not None and self.hold.get("name") == name and self.hold["kind"] == "slider"
            x0, x1 = x + 54, x + w - 54
            pos = (now - lo) / max(1e-6, hi - lo)
            shown = pos if held else self.ease("slide " + name, pos, 22.0)
            kx = x0 + shown * (x1 - x0)
            common = dict(name=name, lo=lo, hi=hi, step=step, now=now, back=back, real=real)
            for sx, ic, by in ((x + 16, "minus", -1), (x + w - 16, "plus", 1)):
                r = QRectF(sx - 16, y - 16, 32, 32)
                self.box(p, r, 16, rgb("#40506A") if self.over(r) and not off else FILL2 if not off else FILL)
                self.icon(p, ic, sx, y, 8, DIM if off else WHITE)
                if not off:
                    self.spots.append(dict(rect=r.adjusted(-5, -7, 5, 7), kind="step", by=by, repeat=True, **common))
            self.box(p, QRectF(x0, y - 3, x1 - x0, 6), 3, FILL2)
            zero = x0 + (0 - lo) / (hi - lo) * (x1 - x0) if lo < 0 < hi else x0
            self.box(p, QRectF(min(zero, kx), y - 3, max(1.0, abs(kx - zero)), 6), 3, DIM if off else self.glow(QRectF(x0, y - 3, x1 - x0, 6)))
            r = 14 + 2.0 * self.ease("knob " + name, 1.0 if held else 0.0)
            p.setPen(Qt.NoPen); p.setBrush(rgb("#000000", 0.35)); p.drawEllipse(QPointF(kx, y + 2), r + 1, r + 1)
            p.setBrush(DIM if off else WHITE); p.drawEllipse(QPointF(kx, y), r, r)
            if not off:                                           # a dot in the colour of the track
                p.setBrush(self.mix(*self.hot, shown)); p.drawEllipse(QPointF(kx, y), 5, 5)
            if not off:
                self.spots.append(dict(rect=QRectF(x0 - 14, y - 22, x1 - x0 + 28, 44), kind="slider", x0=x0, x1=x1, pos=pos, **common))
            return real(now)

        def switch(self, p, x, y, name, on):
            """x: right end, y: middle"""
            on = bool(self.value(name, on))
            u, r = self.ease("switch " + name, 1.0 if on else 0.0, 18.0), QRectF(x - 52, y - 16, 52, 32)
            self.box(p, r, 16, FILL2)
            self.box(p, r, 16, self.glow(r, u))
            p.setPen(Qt.NoPen); p.setBrush(WHITE); p.drawEllipse(QPointF(x - 36 + 20 * u, y), 13.5, 13.5)
            self.spots.append(dict(rect=r.adjusted(-6, -6, 6, 6), kind="button", key=None, set=(name, not on), name=name))

        def pill(self, p, x, y, s, size=17, color=WHITE):
            """One short line on glass, centred on x."""
            w = self.wide_of(s, size, QFont.DemiBold) + 40
            self.box(p, QRectF(x - w / 2, y - 21, w, 42), 21, rgb("#0B111B", 0.82))
            self.text(p, s, x, y, size, color, QFont.DemiBold, C)

        def split(self, s, size, weight, w):
            """The text in lines that are at most w wide."""
            lines = [""]
            for word in s.split():
                longer = (lines[-1] + " " + word).strip()
                if lines[-1] and self.wide_of(longer, size, weight) > w:
                    lines.append(word)
                else:
                    lines[-1] = longer
            return lines

        def warning(self, p, x, y, s, room):
            """Something you should know, on as many lines as it needs. y: top. -> height"""
            lines = self.split(s, 15, QFont.DemiBold, room - 62)
            w, h = max(self.wide_of(t, 15, QFont.DemiBold) for t in lines) + 58, 22 * len(lines) + 20
            self.box(p, QRectF(x - w / 2, y, w, h), 20, rgb("#0B111B", 0.88))
            p.setPen(Qt.NoPen); p.setBrush(ORANGE); p.drawEllipse(QPointF(x - w / 2 + 22, y + h / 2), 5, 5)
            for i, t in enumerate(lines):
                self.text(p, t, x - w / 2 + 38, y + 21 + 22 * i, 15, WHITE, QFont.DemiBold)
            return h

        # ---------------- the page ----------------
        def paintEvent(self, _):
            now = time.time()
            self.dt, self.painted, self.moving = min(0.1, now - self.painted), now, False
            self.fps_n += 1
            if now - self.fps_t > 1:
                self.screen_fps, self.fps_n, self.fps_t = self.fps_n / (now - self.fps_t), 0, now
            p = QPainter(self)
            self.backdrop(p, self.s.get("mode") == "BOUNCE")
            try:
                self.page(p, now)
            except Exception as e:                            # a drawing mistake must never stop the machine
                print("Display:", repr(e), flush=True)
            p.end()

        def page(self, p, now):
            w, h = self.width(), self.height()
            self.wide = w > 1.2 * h
            pw, ph = (1500, 860) if self.wide else (1000, 1180)
            self.k = min(w / pw, h / ph)
            self.ox, self.oy = (w - pw * self.k) / 2, (h - ph * self.k) / 2
            p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
            p.translate(self.ox, self.oy); p.scale(self.k, self.k)
            self.spots = []
            s = self.s
            video = QRectF(20, 20, 1093, 820) if self.wide else QRectF(20, 76, 960, 720)
            panel = QRectF(1133, 136, 347, 704) if self.wide else QRectF(20, 812, 960, 348)
            running = "mode" in s
            u = self.ease("mode", 1.0 if s.get("mode") == "BOUNCE" else 0.0, 7.0)
            self.hot = self.mix(MINT, AMBER, u), self.mix(SKY, PINK, u)
            if running:                                       # picture, sliders, and one row of buttons at the bottom
                video = QRectF(20, 20, 944, 708) if self.wide else QRectF(20, 52, 960, 720)
                panel = QRectF(980, 64, 500, 664) if self.wide else QRectF(20, 788, 960, 256)
            self.video(p, video, s, now, running)
            if not s:
                self.text(p, "Starting the camera…", video.center().x(), video.center().y(), 20, GRAY, QFont.Medium, C)
                return
            if running:
                self.header(p, s)
                self.card(p, panel)
                (self.balance if s["mode"] == "BALANCE" else self.bounce)(p, panel.adjusted(28, 24, -28, -24), s)
                self.dock(p, QRectF(20, 744, 1460, 96) if self.wide else QRectF(20, 1060, 960, 100), s)
                if self.sheet:
                    self.settings(p, s, pw, ph)
            else:
                if self.wide:
                    panel = QRectF(1133, 20, 347, 820)
                else:
                    self.text(p, "Ball Bouncing Buddy", 500, 42, 20, WHITE, QFont.DemiBold, C)
                self.card(p, panel)
                self.setup(p, panel.adjusted(28, 24, -28, -24), s)

        def header(self, p, s):
            """What it is doing now."""
            good = GRAY if s["paused"] else ORANGE if s["phase"].startswith(("looking", "waiting")) else GREEN
            word = "Paused" if s["paused"] else "Balancing" if s["phase"] == "middle" else s["phase"][:1].upper() + s["phase"][1:]
            x, y = (988, 42) if self.wide else (28, 28)
            p.setPen(Qt.NoPen); p.setBrush(good); p.drawEllipse(QPointF(x + 5, y), 5, 5)
            self.text(p, word, x + 20, y, 17, WHITE, QFont.Medium)

        def dock(self, p, r, s):
            """The dashboard: every main button in one row. The big one in the middle starts and stops."""
            bal, gap = s["mode"] == "BALANCE", 12
            side = (r.width() - 4 * gap) * 0.17
            big = r.width() - 4 * gap - 4 * side
            x = r.x()
            for tile in (("n", "Balance", "balance", bal, True), ("m", "Bounce", "bounce", not bal, s["can_bounce"]), None,
                         ("h", "Settings", "settings", False, True), ("q", "Quit", "power", False, True)):
                q = QRectF(x, r.y(), side if tile else big, r.height())
                x = q.right() + gap
                if tile:
                    self.tile(p, q, *tile)
                elif s["paused"]:
                    self.button(p, q, "Continue", " ", "primary", "play", 22)
                elif bal:
                    self.button(p, q, "Pause", " ", "plain", "pause", 22)
                elif s["phase_id"] == "AIR" or s["armed"]:
                    self.button(p, q, "Stop", "b", "danger", "stop", 22)
                else:
                    self.button(p, q, "Start", "b", "go", "play", 22)

        def tile(self, p, r, key, name, icon, on, ok):
            """A button of the dashboard: a picture with its name under it."""
            u, press = self.ease("tile " + key, 1.0 if on else 0.0, 16.0), self.down(r, key)
            self.moving |= press
            q = r.adjusted(2, 1.5, -2, -1.5) if press else r
            self.card(p, q, 22)
            if self.over(r) or press:
                self.box(p, q, 22, HAIR)
            self.chosen(p, q, 22, u)
            ink = DIM if not ok else self.mix(self.mix(GRAY, WHITE, 0.7 if self.over(r) else 0.0), self.hot[0], u)
            self.icon(p, icon, q.center().x(), q.y() + q.height() * 0.38, 13, ink)
            self.text(p, name, q.center().x(), q.bottom() - q.height() * 0.21, 15, ink, QFont.Medium, C)
            self.spots.append(dict(rect=QRectF(r), kind="button", key=key))

        def bounce(self, p, r, s):
            x, y, w = r.x(), r.y(), r.width()
            lo, hi = s["height_range"]
            v = self.value("height", s["height"])
            rise = s["rises"][-10:]
            real = f"last {len(rise)} bounces: {np.median(rise):.0f} mm" if len(rise) > 2 else ""
            self.text(p, "Height", x, y + 16, 17, GRAY, QFont.Medium)
            self.number(p, x + w, y + 16, f"{v:.0f}", "mm", 38)
            if not self.wide:
                self.text(p, real, x + w / 2, y + 16, 15, DIM, QFont.Normal, C)
            sy = y + 64
            self.slider(p, x, sy, w, "height", s["height"], lo, hi, 1.0)
            for mm in (80, 120, 160, 200, 250, 300):    # a tap jumps there
                tx = x + 54 + (mm - lo) / (hi - lo) * (w - 108)
                q = QRectF(tx - 24, sy + 22, 48, 26)
                self.text(p, mm, tx, sy + 35, 13, WHITE if self.over(q) or abs(v - mm) < 1 else DIM, QFont.Medium, C)
                self.spots.append(dict(rect=q, kind="button", key=None, set=("height", float(mm)), name="height"))
            if self.wide:
                self.text(p, real, x + w / 2, sy + 64, 14, DIM, QFont.Normal, C)
            gy, gw = (y + 170, w) if self.wide else (y + 136, w * 0.60)
            g = self.value("goal", s["goal"])
            self.text(p, "Stop after", x, gy + 10, 17, GRAY, QFont.Medium)
            self.text(p, f"{g} hits" if g > 1 else "1 hit" if g else "Never", x + gw, gy + 10, 20, WHITE, QFont.DemiBold, R)
            place = lambda n: float(min(range(len(GOALS)), key=lambda i: abs((GOALS[i] or 1e6) - (n or 1e6))))
            self.slider(p, x, gy + 48, gw, "goal", s["goal"], 0, len(GOALS) - 1, 1.0, place, lambda i: GOALS[int(round(i))])
            if self.wide:
                self.text(p, "Start again by itself", x, gy + 118, 17, WHITE, QFont.Medium)
                self.switch(p, x + w, gy + 118, "auto", s["auto"])
                self.text(p, "after the ball is back in the middle", x, gy + 140, 13, DIM)
            else:
                xx = x + gw + 50
                self.text(p, "Start again", xx, gy + 20, 17, WHITE, QFont.Medium)
                self.text(p, "by itself after a run", xx, gy + 42, 14, DIM)
                self.switch(p, x + w, gy + 31, "auto", s["auto"])

        def number(self, p, x, y, v, unit, size):
            """A big number with a small unit, right-aligned at x."""
            u = self.wide_of(unit, int(size * 0.46), QFont.Medium)
            self.text(p, unit, x, y + size * 0.16, int(size * 0.46), GRAY, QFont.Medium, R)
            self.text(p, v, x - u - 7, y, size, WHITE, QFont.DemiBold, R)

        def balance(self, p, r, s):
            x, y, w = r.x(), r.y(), r.width()
            cols, tall = (3, 82) if self.wide else (6, 92)
            tw = (w - 12 * (cols - 1)) / cols
            for i, (key, name) in enumerate(SHAPES):
                q = QRectF(x + (i % cols) * (tw + 12), y + (i // cols) * (tall + 12), tw, tall)
                on = s["shape"] == key and not s["spot"]
                u = self.ease("shape " + key, 1.0 if on else 0.0, 16.0)
                self.box(p, q, 18, FILL2 if self.over(q) else FILL)
                self.chosen(p, q, 18, u)
                ink, c = self.mix(self.mix(GRAY, WHITE, 0.6 if self.over(q) else 0.0), self.hot[0], u), QPointF(q.center().x(), q.y() + tall * 0.40)
                p.setBrush(Qt.NoBrush); p.setPen(QPen(ink, 2.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                if key == "0":
                    p.setBrush(ink); p.drawEllipse(c, 5, 5); p.setBrush(Qt.NoBrush)
                    p.setPen(QPen(ink, 1.6)); p.drawEllipse(c, 14, 14)
                else:
                    p.drawPolygon(QPolygonF([QPointF(c.x() + 16 * a, c.y() + 16 * b) for a, b in ICONS[key]]))
                self.text(p, name, c.x(), q.bottom() - 17, 14, ink, QFont.Medium, C)
                self.spots.append(dict(rect=q, kind="button", key=key))
            moving = s["shape"] != "0"
            a, b = s["size_range"], s["speed_range"]
            rows = (("Plate height", "lift", s["lift_goal"], 0.0, max(1.0, s["lift_top"]), 1.0, "{:.0f} mm", s["lift_top"] < 1),
                    ("Shape size", "size", s["size"], a[0], a[1], 1.0, "{:.0f} mm", not moving),
                    ("Speed", "speed", s["rate"], b[0], b[1], 0.1, "{:.1f}×", not moving))
            top = y + (2 * tall + 12 + 30 if self.wide else tall + 26)
            cw = w if self.wide else (w - 2 * 40) / 3
            for i, (name, key, now, lo, hi, step, fmt, off) in enumerate(rows):
                xx, yy = (x, top + 92 * i) if self.wide else (x + i * (cw + 40), top)
                v = self.value(key, now)
                self.text(p, name, xx, yy + 10, 16, DIM if off else GRAY, QFont.Medium)
                self.text(p, fmt.format(v), xx + cw, yy + 10, 18, DIM if off else WHITE, QFont.DemiBold, R)
                self.slider(p, xx, yy + 48, cw, key, now, lo, hi, step, off=off)
            tip = top + 92 * len(rows) + 14 if self.wide else r.bottom() - 6
            self.text(p, "Click on the picture and the ball goes there", x + w / 2, tip, 14, DIM, QFont.Normal, C)

        # ---------------- the picture ----------------
        def video(self, p, r, s, now, running):
            if self.picture is None:
                self.card(p, r)
                return
            p.save()
            self.photo(p, r)
            p.setClipRect(r)
            if running:
                self.spots.append(dict(rect=QRectF(r), kind="tap" if s["mode"] == "BALANCE" and s.get("ball_px") else "wall", what="spot"))
                self.science(p, r, s, now)
                if s["show_data"]:
                    self.data(p, r, s, now)
                self.score(p, r, s, now)
                self.messages(p, r, s, now)
            elif s.get("pick"):
                self.edges(p, r)
            p.restore()

        def photo(self, p, r):
            """The camera picture, scaled to whole screen pixels by OpenCV: many times faster than letting Qt do it."""
            t = p.transform()
            q = t.mapRect(r)
            x, y, w, h = round(q.x()), round(q.y()), round(q.width()), round(q.height())
            if self.scaled is None or self.scaled[0] != (w, h):
                self.scaled = ((w, h), None, None)
                m = QImage(w, h, QImage.Format_ARGB32_Premultiplied); m.fill(Qt.transparent)     # black corners
                c, path, rad = QPainter(m), QPainterPath(), 28 * self.k
                c.setRenderHint(QPainter.Antialiasing)
                path.addRect(QRectF(0, 0, w, h)); path.addRoundedRect(QRectF(0, 0, w, h), rad, rad)
                c.setBrushOrigin(-x, -y); c.fillPath(path, QBrush(self.wall[1])); c.end()
                n = int(rad) + 2
                self.corner = [(a, b, m.copy(a, b, n, n)) for a in (0, w - n) for b in (0, h - n)]
            if self.scaled[1] is not self.picture:
                big = cv2.applyColorMap(cv2.resize(self.picture, (w, h), interpolation=cv2.INTER_LINEAR), self.tint)
                big = cv2.cvtColor(big, cv2.COLOR_BGR2BGRA)
                self.scaled = ((w, h), self.picture, big)
            big = self.scaled[2]
            p.resetTransform()
            p.drawImage(x, y, QImage(big.data, w, h, 4 * w, QImage.Format_RGB32))
            for a, b, c in self.corner:
                p.drawImage(x + a, y + b, c)
            p.setTransform(t)

        def edges(self, p, r):
            """Camera setup: the side of the picture nearest to the mouse lights up."""
            self.spots.append(dict(rect=QRectF(r), kind="tap", what="click"))
            if not self.over(r):
                return
            m, t = self.mouse, 90
            d = {"l": (m.x() - r.x()) / r.width() * W, "r": (r.right() - m.x()) / r.width() * W,
                 "t": (m.y() - r.y()) / r.height() * H, "b": (r.bottom() - m.y()) / r.height() * H}
            e = min(d, key=d.get)
            a, b = {"l": (r.left(), r.left() + t), "r": (r.right(), r.right() - t), "t": (r.top(), r.top() + t), "b": (r.bottom(), r.bottom() - t)}[e]
            g = QLinearGradient(QPointF(a, 0), QPointF(b, 0)) if e in "lr" else QLinearGradient(QPointF(0, a), QPointF(0, b))
            g.setColorAt(0, rgb("#2FB9F2", 0.85)); g.setColorAt(1, rgb("#2FB9F2", 0.0))
            p.fillRect(r, g)

        def science(self, p, r, s, now):
            S, c = r.width() / W, r.center()
            pt = lambda q: QPointF(r.x() + q[0] * S, r.y() + q[1] * S)
            k = S / s["mmpp"]                                     # points per mm at the plate
            p.setBrush(Qt.NoBrush)
            for mm in (25, 50, 75):
                pen = QPen(rgb("#FFFFFF", 0.26 if mm == 50 else 0.16), 1.2, Qt.CustomDashLine); pen.setDashPattern([5, 5])
                p.setPen(pen); p.drawEllipse(c, mm * k, mm * k)
                if mm * k < r.width() / 2 - 120:
                    self.text(p, f"{mm} mm" if mm == 25 else mm, c.x() + mm * k + 6, c.y() + 11, 12, rgb("#FFFFFF", 0.45))
            p.setPen(QPen(rgb("#FFFFFF", 0.45), 1.3))
            p.drawLine(QPointF(c.x() - 11, c.y()), QPointF(c.x() + 11, c.y())); p.drawLine(QPointF(c.x(), c.y() - 11), QPointF(c.x(), c.y() + 11))
            at = {"top": (c.x(), r.y() + 18, C), "bottom": (c.x(), r.bottom() - 18, C), "left": (r.x() + 16, c.y(), L), "right": (r.right() - 16, c.y(), R)}
            opp = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
            f, e = s["edges"]
            for edge, name in ((f, "Front · M1"), (opp[f], "Back · M3"), (e, "Right · M4"), (opp[e], "Left · M2")):
                if edge == "top" and s.get("notice"):
                    continue                                      # the warning is there now
                x, y, al = at[edge]
                self.text(p, name, x, y, 13, rgb("#FFFFFF", 0.62), QFont.Medium, al)
            dots = s.get("dots") or []                            # the last landings
            p.setPen(Qt.NoPen)
            for i, d in enumerate(dots):
                p.setBrush(rgb("#C3A6FF", 0.25 + 0.7 * (i + 1) / len(dots))); p.drawEllipse(pt(d), 4, 4)
            if s.get("path"):                                     # the shape it should follow
                p.setBrush(Qt.NoBrush); p.setPen(QPen(rgb("#C3A6FF", 0.75), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.drawPolygon(QPolygonF([pt(q) for q in s["path"]]))
            while self.trail and now - self.trail[0][2] > 1.5:
                self.trail.popleft()
            t = list(self.trail)
            for i in range(1, len(t)):
                a = i / len(t)
                p.setPen(QPen(rgb("#8AD8FF", 0.9 * a), 1 + 2.5 * a, Qt.SolidLine, Qt.RoundCap)); p.drawLine(pt(t[i - 1]), pt(t[i]))
            p.setBrush(Qt.NoBrush)
            if s.get("target"):
                q = pt(s["target"])
                p.setPen(QPen(VIOLET, 2.4)); p.drawEllipse(q, 9, 9)
                p.setPen(Qt.NoPen); p.setBrush(VIOLET); p.drawEllipse(q, 3, 3); p.setBrush(Qt.NoBrush)
            if s.get("land"):                                     # where it will come down
                q = pt(s["land"])
                p.setPen(QPen(RED, 2.6)); p.drawEllipse(q, 15, 15)
                p.setPen(Qt.NoPen); p.setBrush(RED); p.drawEllipse(q, 4, 4); p.setBrush(Qt.NoBrush)
            b, g = s.get("ball_px"), s.get("ghost")
            if b:
                q, rad, col = pt(b), b[2] * S, GREEN if b[3] > 0.6 else ORANGE
                p.setPen(QPen(rgb(col.name(), 0.25), 8)); p.drawEllipse(q, rad, rad)
                p.setPen(QPen(col, 2.6)); p.drawEllipse(q, rad, rad)
                v = s.get("arrow")
                n = math.hypot(*v) * S if v else 0
                if n > 8:
                    ux, uy = v[0] * S / n, v[1] * S / n
                    e = QPointF(q.x() + ux * n, q.y() + uy * n)
                    p.setPen(QPen(CYAN, 3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)); p.drawLine(q, e)
                    a = min(12.0, 0.4 * n)
                    p.drawPolyline(QPolygonF([QPointF(e.x() - a * (ux * 0.8 + uy * 0.6), e.y() - a * (uy * 0.8 - ux * 0.6)), e,
                                              QPointF(e.x() - a * (ux * 0.8 - uy * 0.6), e.y() - a * (uy * 0.8 + ux * 0.6))]))
            elif g:                                               # hidden for a moment: where physics says it is
                pen = QPen(ORANGE, 2, Qt.DashLine)
                p.setPen(pen); p.drawEllipse(pt(g), g[2] * S, g[2] * S)

        def data(self, p, r, s, now):
            # top left: speed of the camera, or when it lands
            q = QRectF(r.x() + 18, r.y() + 18, 168, 60)
            self.box(p, q, 18, GLASS)
            f = s["fps"]
            self.text(p, f"{f:.0f} fps", q.x() + 18, q.y() + 20, 17, WHITE if f > 100 else ORANGE if f > 70 else RED, QFont.DemiBold)
            low = f"lands in {max(0, s['land_ms']):.0f} ms" if s.get("land") else f"screen {self.screen_fps:.0f} fps"
            self.text(p, low, q.x() + 18, q.y() + 42, 13, RED if s.get("land") else GRAY, QFont.Medium)
            # bottom left: numbers
            q = QRectF(r.x() + 18, r.bottom() - 132, 168, 114)
            self.box(p, q, 18, GLASS)
            for i, (n, v, unit, fmt) in enumerate((("x", s.get("x"), "mm", "{:+.0f}"), ("y", s.get("y"), "mm", "{:+.0f}"),
                                                   ("z", s.get("z"), "mm", "{:.0f}"), ("speed", s.get("speed"), "m/s", "{:.2f}"))):
                y = q.y() + 20 + 25 * i
                self.text(p, n, q.x() + 18, y, 14, GRAY, QFont.Medium)
                self.text(p, "–" if v is None else fmt.format(v), q.x() + 116, y, 15, WHITE, QFont.DemiBold, R)
                self.text(p, unit, q.x() + 123, y + 1, 12, DIM, QFont.Medium)
            # bottom right: height over time, or the tilt of the plate
            q = QRectF(r.right() - 258, r.bottom() - 132, 240, 114)
            self.box(p, q, 18, GLASS)
            if s["mode"] == "BOUNCE":
                top = max(150.0, s["height"] * 1.35)
                fx = lambda t: q.right() - 14 - (now - t) / 4.0 * (q.width() - 62)
                fy = lambda z: q.bottom() - 14 - max(0.0, min(top, z)) / top * (q.height() - 30)
                for z, col in ((0, DIM), (s["height"], AMBER)):
                    p.setPen(QPen(col, 1, Qt.SolidLine if z == 0 else Qt.DashLine)); p.drawLine(QPointF(q.x() + 46, fy(z)), QPointF(q.right() - 14, fy(z)))
                    self.text(p, f"{z:.0f}", q.x() + 39, fy(z), 12, col, QFont.Medium, R)
                line = QPainterPath(); pen_up = True
                for t, z in self.heights:
                    if z is None or now - t > 4:
                        pen_up = True
                        continue
                    a = QPointF(fx(t), fy(z))
                    line.moveTo(a) if pen_up else line.lineTo(a)
                    pen_up = False
                p.setBrush(Qt.NoBrush); p.setPen(QPen(CYAN, 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)); p.drawPath(line)
            else:
                c, rad = QPointF(q.x() + 57, q.center().y()), 40
                p.setBrush(Qt.NoBrush); p.setPen(QPen(rgb("#FFFFFF", 0.22), 1.4)); p.drawEllipse(c, rad, rad); p.drawEllipse(c, rad / 2, rad / 2)
                roll, pitch = s["tilt"]
                lim = lambda v: max(-1.0, min(1.0, v / 6.0)) * (rad - 6)
                p.setPen(Qt.NoPen); p.setBrush(GREEN); p.drawEllipse(QPointF(c.x() + lim(pitch), c.y() - lim(roll)), 7, 7)
                for i, (n, v) in enumerate((("back", f"{roll:+.1f}°"), ("right", f"{pitch:+.1f}°"), ("height", f"{s['lift']:.0f} mm"))):
                    y = q.y() + 28 + 29 * i
                    self.text(p, n, q.x() + 118, y, 14, GRAY, QFont.Medium)
                    self.text(p, v, q.right() - 16, y, 15, WHITE, QFont.DemiBold, R)

        def score(self, p, r, s, now):
            """Top right: the hits in a ring that fills up, or how far the ball is from where it should be."""
            c, rad = QPointF(r.right() - 86, r.y() + 86), 56
            p.setPen(Qt.NoPen); p.setBrush(GLASS); p.drawEllipse(c, rad + 12, rad + 12)
            if s["mode"] == "BOUNCE":
                part, col = (min(1.0, s["hits"] / s["goal"]) if s["goal"] else min(1.0, s["hits"] / max(1, s["best"]))), AMBER
                size = 46 if s["hits"] < 100 else 38 if s["hits"] < 1000 else 28
                glow = max(0.0, 1 - (now - self.hit_at) / 0.35)
                big, ink = str(s["hits"]), self.mix(WHITE, AMBER, glow)
                small = f"of {s['goal']}" if s["goal"] else f"best {s['best']}"
                if s["goal"]:
                    self.text(p, f"Best {s['best']}", c.x(), c.y() + rad + 28, 14, rgb("#FFFFFF", 0.7), QFont.Medium, C)
            else:
                e = s.get("error")
                part, col = (max(0.0, 1 - e / 20.0) if e is not None else 0.0), (GREEN if (e or 0) < 6 else ORANGE)
                size, ink, big, small = 36, WHITE, "–" if e is None else f"{e:.1f}" if e < 99 else "99", "mm off"
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(rgb(col.name(), 0.22), 9)); p.drawEllipse(c, rad, rad)
            part = self.ease("ring", part, 10.0)
            if part > 0.004:
                ring = QBrush(col)
                if col != ORANGE:                                 # from one colour to the other, along the ring
                    g = QConicalGradient(c, 90)
                    for at, k in ((0, 0), (0.02, 0), (0.03, 1), (0.94, 0), (1, 0)):
                        g.setColorAt(at, self.hot[k])
                    ring = QBrush(g)
                p.setPen(QPen(ring, 9, Qt.SolidLine, Qt.RoundCap))
                p.drawArc(QRectF(c.x() - rad, c.y() - rad, 2 * rad, 2 * rad), 90 * 16, int(-360 * 16 * part))
            self.text(p, big, c.x(), c.y() - 6, size, ink, QFont.Bold, C)
            self.text(p, small, c.x(), c.y() + 25, 14, GRAY, QFont.Medium, C)

        def messages(self, p, r, s, now):
            x, y, rep = r.center().x(), r.y() + 62, s.get("report")
            if s.get("notice"):                                   # between the boxes in the corners
                y += self.warning(p, x, r.y() + 18, s["notice"], r.width() - 420) - 12
            if rep and rep["hits"] > 2 and s["phase_id"] == "READY":
                q = QRectF(x - 170, y - 20, 340, 128)
                self.box(p, q, 26, rgb("#0B111B", 0.88))
                self.text(p, "New record!" if rep["record"] else "Nice run" if rep["hits"] >= 10 else "Good try", x, q.y() + 26, 16,
                          ORANGE if rep["record"] else GRAY, QFont.DemiBold, C)
                self.text(p, f"{rep['hits']} hits", x, q.y() + 62, 38, WHITE, QFont.Bold, C)
                low = f"typical height {rep['top']:.0f} mm, asked {rep['goal']:.0f}" if rep.get("top") else rep["why"]
                self.text(p, low, x, q.y() + 101, 15, GRAY, QFont.Medium, C)
            elif s["msg"]:
                self.pill(p, x, y, s["msg"])
            elif s["mode"] == "BOUNCE" and s["phase_id"] == "READY" and s["ready"] and not s["armed"]:
                self.pill(p, x, y, "Press Start, or drop the ball from 15 cm", 15, rgb("#FFFFFF", 0.85))

        # ---------------- start-up and calibration ----------------
        def setup(self, p, r, s):
            lines, step, cx = s.get("lines") or [""], s.get("step"), r.center().x()
            y = r.y() + (40 if self.wide else 4)
            if step:
                n, total, title = step
                for i in range(total):
                    q = QRectF(cx - (total * 34 - 6) / 2 + 34 * i, y - 2, 28, 5)
                    self.box(p, q, 2.5, self.glow(q) if i < n else FILL2)
                self.text(p, f"Step {n} of {total}  ·  {title[:1].upper() + title[1:]}", cx, y + 24, 14, GRAY, QFont.Medium, C)
                y += 46
            size = 26 if self.wide else 32
            y = self.wrap(p, lines[0], cx, y + 22, r.width(), size, WHITE, QFont.Bold) + 14
            for t in lines[1:]:
                if not t.startswith("• "):
                    y = self.wrap(p, t, cx, y + 14, r.width(), 17, GRAY) + 6
            checks = [t[2:] for t in lines[1:] if t.startswith("• ")]
            if checks:
                w = max(self.wide_of(t, 18) for t in checks) + 38
                for i, t in enumerate(checks):                    # numbers, not ticks: the machine can't check these itself
                    y += 34
                    p.setPen(Qt.NoPen); p.setBrush(FILL2); p.drawEllipse(QPointF(cx - w / 2 + 11, y - 8), 12, 12)
                    self.text(p, i + 1, cx - w / 2 + 11, y - 8, 14, WHITE, QFont.DemiBold, C)
                    self.text(p, t, cx - w / 2 + 38, y - 8, 18, WHITE)
            items = [b for b in s.get("bar") or [] if not b[0].startswith("jog")]
            jog = next((b[0] for b in s.get("bar") or [] if b[0].startswith("jog")), None)
            if jog:                                               # hold to move the arms ("jog off": they move by themselves)
                on = jog == "jog"
                yy = r.bottom() - (250 if self.wide else 104)
                for key, ic, xx in ((DOWN, "down", cx - 118), (UP, "up", cx + 118)):
                    q = QRectF(xx - 34, yy - 34, 68, 68)
                    self.box(p, q, 34, FILL if not on else self.mix(FILL2, WHITE, 0.25 if self.down(q, key) else 0.08 if self.over(q) else 0.0))
                    self.icon(p, ic, xx, yy, 15, WHITE if on else DIM)
                    if on:
                        self.spots.append(dict(rect=q, kind="button", key=key, repeat=True))
                num = "".join(ch for ch in s.get("reading", "") if ch in "+-.0123456789°")
                self.text(p, num or "–", cx, yy - 6, 34, WHITE, QFont.DemiBold, C)
                self.text(p, "crank angle", cx, yy + 22, 13, DIM, QFont.Medium, C)
            if self.wide:
                yy = r.bottom()
                for style, key, label in reversed(items):
                    h = 40 if style == "quiet" or label == "Quit" else 56
                    if style != "none":
                        self.button(p, QRectF(r.x(), yy - h, r.width(), h), label, key, style, None, 17)
                    yy -= h + 10
            elif items:
                ws = [max(100 if style == "quiet" or label == "Quit" else 220, self.wide_of(label, 17, QFont.DemiBold) + 56) for style, _, label in items]
                x = cx - (sum(ws) + 12 * (len(ws) - 1)) / 2
                for (style, key, label), w in zip(items, ws):
                    if style != "none":                       # none: an empty place, so nothing else moves
                        self.button(p, QRectF(x, r.bottom() - 54, w, 54), label, key, style, None, 17)
                    x += w + 12

        def wrap(self, p, s, x, y, w, size, color, weight=QFont.Normal):
            """Centred text on as many lines as it needs. -> y of the last line's bottom"""
            for i, line in enumerate(self.split(s, size, weight, w)):
                y += 1.3 * size if i else 0
                self.text(p, line, x, y, size, color, weight, C)
            return y + 0.6 * size

        # ---------------- settings ----------------
        def settings(self, p, s, pw, ph):
            p.fillRect(QRectF(-4000, -4000, 9000, 9000), rgb("#000000", 0.55))
            r = QRectF(pw / 2 - 330, ph / 2 - 334, 660, 668)
            self.spots = [dict(rect=r, kind="wall")]              # nothing behind it can be clicked; a click outside closes it
            self.card(p, r, 30)
            x, w = r.x() + 28, r.width() - 56
            self.text(p, "Settings", r.center().x(), r.y() + 36, 20, WHITE, QFont.DemiBold, C)
            self.button(p, QRectF(r.right() - 104, r.y() + 16, 84, 40), "Done", "h", "quiet", None, 17)
            y, gain, dark = r.y() + 74, self.value("gain", s["gain"]), self.value("dark_pct", s["dark_pct"])
            back, right = (self.value(n, v) for n, v in zip(("trim_roll", "trim_pitch"), s["trim"]))
            for group in ((("Balance strength", "Higher reacts harder, lower is calmer", "gain", s["gain"], 0.1, 3.0, 0.1, f"{gain:.1f}"),
                           ("Ball detection", "Lower it if shadows are taken for the ball", "dark_pct", s["dark_pct"], 40, 97, 1, f"{dark:.0f} %")),
                          (("Raise the back", "Only if the plate is not level", "trim_roll", s["trim"][0], -2.0, 2.0, 0.1, f"{back:+.1f}°"),
                           ("Raise the right side", "Only if the plate is not level", "trim_pitch", s["trim"][1], -2.0, 2.0, 0.1, f"{right:+.1f}°"))):
                self.box(p, QRectF(x, y, w, 164), 20, FILL)
                for i, (name, why, key, now, lo, hi, step, shown) in enumerate(group):
                    yy = y + 82 * i
                    if i:
                        p.fillRect(QRectF(x + 20, yy, w - 20, 1), HAIR)
                    self.text(p, name, x + 20, yy + 30, 17, WHITE, QFont.Medium)
                    self.text(p, why, x + 20, yy + 54, 13, GRAY)
                    self.text(p, shown, x + 346, yy + 41, 17, WHITE, QFont.DemiBold, R)
                    self.slider(p, x + 356, yy + 41, w - 370, key, now, lo, hi, step)
                y += 180
            self.box(p, QRectF(x, y, w, 60), 20, FILL)
            self.text(p, "Show measurements on the picture", x + 20, y + 30, 17, WHITE, QFont.Medium)
            self.switch(p, x + w - 20, y + 30, "show_data", s["show_data"])
            y += 76
            half, busy = (w - 12) / 2, s["phase_id"] == "AIR"
            self.button(p, QRectF(x, y, half, 52), "Stop first to calibrate" if busy else "Calibrate again", "b" if busy else "k", "plain", None, 16)
            done = time.time() - self.flash.get(ord("l"), 0) < 1.5
            self.moving |= done
            self.button(p, QRectF(x + half + 12, y, half, 52), "Forgotten" if done else "Forget learned shapes", "l", "plain", None, 16)
            y += 78
            for i, row in enumerate(("↑ ↓  height      ← →  fine height, or shape speed      + −  shape size, or hits",
                                     "Space  pause      B  start and stop      1–5  shapes or heights      N  balance      M  bounce",
                                     "F11  full screen      Q  quit, and the plate goes down")):
                self.text(p, row, r.center().x(), y + 24 * i, 13, DIM, QFont.Medium, C)

    return Window()
