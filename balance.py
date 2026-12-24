#!/usr/bin/env python3
"""Ball Bouncer - the machine itself (used by buddy.py): settings, plate geometry, the link to the Teensy,
the camera, finding the ball on the plate, and the slow moves up from and down to the towers.
"""
import json, math, os, sys, time
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, "bouncer_config.json")

# ---------------- machine geometry (mm), from the Fusion model ----------------
L1, L2 = 70.0, 65.0          # crank, link
RM, ZM = 55.0, 80.0          # crank pivot: radius from centre, height
RJ, ZJ = 110.0, 143.25       # plate joint: radius, height when level
# Seen from above, standing at the FRONT:  x -> your right (M4),  y -> away from you (M3)
ARM_NAMES = ["M1 front", "M2 left", "M3 back", "M4 right"]
PHI = [math.radians(a) for a in (-90.0, 180.0, 90.0, 0.0)]

# ---------------- safety (the Teensy enforces its own limits too) ----------------
MAX_TILT = 6.0               # degrees, any direction
MAX_TILT_RATE = 120.0        # degrees per second the tilt may change
MOTOR_MIN, MOTOR_MAX = -20.0, 25.0     # MOTOR_MAX is replaced by the measured motor_max (calibration in buddy.py)
TWIST_MAX = 1.9              # degrees, just inside the Teensy's own twist check
UP, DOWN = 1, 2              # codes for the arrow keys (see ui.py)
JOG_ACC = 60.0               # degrees/s^2, moving with the arrows
RAISE_MAX = 75.0             # most the arms may be raised from the resting position, degrees
RAISE_SPEED = 15.0           # top speed of the raise and lower moves, degrees per second
LOWEST = 65.0                # degrees below horizontal, the Teensy goes no lower
REST_GUESS = 45.0            # resting position, degrees below horizontal, until the calibration measures it

# ---------------- extra height (balancing gains, smoothing and shapes are in control.py) ----------------
GLARE = 150                  # brighter than this = the lamp; the ball outline is not trusted next to it
LIFT_SPEED = 15.0            # mm per second
CAM_TO_BALL = 117.0          # mm, lens to ball centre with the plate at level height

DEFAULT_CFG = {
    "front_edge": None,      # which image edge faces the front: "top", "bottom", "left", "right"
    "right_edge": None,      # which image edge faces your right (M4)
    "mm_per_px": 0.213,      # calculated for the stock lens at ball height, 640x480 mode (check with a ruler)
    "dark_pct": 82, "dark": True,   # ball = darker than this % of the ceiling (adapts to the room light)
    "min_r": 6, "max_r": 200,   # ball radius limits, px (about 94 at working height, 165 with the plate down)
    "exposure": 80,          # fixed exposure, 0.1 ms units (80 = 8 ms), so the threshold stays valid
    "trim_roll": 0.0, "trim_pitch": 0.0, "gain": 1.0,
    "parked": None,          # after a clean finish: degrees below zero where the Teensy left the plate
    # measured by the calibration in buddy.py:
    "bottom_seen": False,    # True once you saw the plate rest on the towers at the end of a run
    "down_deg": None,        # from horizontal down to where the plate touches the towers, degrees
    "motor_max": None,       # highest safe crank angle
    "work_lift": 0.0,        # height above level used for balancing, mm
}
EDGE_VEC = {"top": (0, -1), "bottom": (0, 1), "left": (-1, 0), "right": (1, 0)}


def load_cfg():
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(CFG_PATH):
        try:
            with open(CFG_PATH) as f:
                cfg.update(json.load(f))
        except ValueError:                     # damaged file: start with a full calibration, but keep it to look at
            os.replace(CFG_PATH, CFG_PATH + ".damaged")
            print("The settings file was damaged. Please do the camera setup and a full calibration.")
    for old in ("r_rest_px", "bounce_extra", "bounce_extras"):      # from earlier versions
        cfg.pop(old, None)
    return cfg


def write_json(path, data, **how):
    """Write a new file and swap it in: a power cut in the middle can't leave half a file."""
    with open(path + ".new", "w") as f:
        json.dump(data, f, **how)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".new", path)


def save_cfg(cfg):
    write_json(CFG_PATH, cfg, indent=2)


# ---------------- kinematics ----------------
def crank_angle(x, z):
    A, B = x - RM, z - ZM
    R = math.hypot(A, B)
    K = (A * A + B * B + L1 * L1 - L2 * L2) / (2 * L1)
    return math.atan2(B, A) - math.acos(max(-1.0, min(1.0, K / R)))


TH0 = math.degrees(crank_angle(RJ, ZJ))


def plate_to_motors(roll, pitch, lift=0.0):
    """roll > 0 raises the BACK (M3), pitch > 0 raises the RIGHT (M4), lift in mm. -> 4 angles (deg)."""
    r, p = math.radians(roll), math.radians(pitch)
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    out = []
    for phi in PHI:
        x0, y0 = RJ * math.cos(phi), RJ * math.sin(phi)
        y1, z1 = y0 * cr, y0 * sr
        x2, z2 = x0 * cp - z1 * sp, x0 * sp + z1 * cp
        radial = x2 * math.cos(phi) + y1 * math.sin(phi)
        out.append(math.degrees(crank_angle(radial, ZJ + lift + z2)) - TH0)
    return out


def pose_ok(a):
    """Within the motor range and not twisting the plate?"""
    return all(MOTOR_MIN <= v <= MOTOR_MAX for v in a) and abs(a[0] + a[2] - a[1] - a[3]) <= TWIST_MAX


def highest_lift(tilt=MAX_TILT):
    """Highest plate (mm above level) that still leaves room for 'tilt' degrees in every direction."""
    lift = 0
    while lift < 50 and all(pose_ok(plate_to_motors(tilt * math.sin(a), tilt * math.cos(a), lift + 1))
                            for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)):
        lift += 1
    return float(lift)


# ---------------- Teensy link ----------------
class Teensy:
    def __init__(self, port, dry=False):
        self.ser = None
        self.rx = b""                          # unfinished line from the Teensy
        self.last = [0.0] * 4
        self.last_pose = (0.0, 0.0, 0.0)
        self.above_rest = 0.0                  # where all 4 cranks are, degrees above the start position
        self.zero_at = 0.0                     # where the Teensy's zero is, same scale
        self.suspect = False                   # True if the way up did not match the measured way down
        self.sunk = 0.0                        # mm the plate is lower than the motors were told (seen by the camera)
        self.up = False                        # True once you confirmed the cranks are horizontal
        if dry:
            return
        import serial
        try:
            self.ser = serial.Serial(port, 115200, timeout=0)
        except Exception as e:
            sys.exit(f"Could not open {port}: {e}\nIs the Teensy plugged into the Pi?  Try: ls /dev/ttyACM*")
        time.sleep(0.3)
        self.ser.reset_input_buffer()

    def cmd(self, s):
        if self.ser:
            self.ser.write((s + "\n").encode())

    def pose(self, roll, pitch, lift=0.0):
        a = plate_to_motors(roll, pitch, lift)
        if not pose_ok(a):
            return False                       # never send something the Teensy would refuse
        self.last = a
        self.last_pose = (roll, pitch, lift)
        self.cmd("M " + " ".join(f"{v:.3f}" for v in a))
        return True

    def timed(self, ms, roll, pitch, lift=0.0):
        """Queue 'be at this plate pose in exactly ms milliseconds'."""
        a = plate_to_motors(roll, pitch, lift)
        if not pose_ok(a):
            return False
        self.last, self.last_pose = a, (roll, pitch, lift)
        self.cmd(f"T {ms:.1f} " + " ".join(f"{v:.3f}" for v in a))
        return True

    def messages(self):
        if not self.ser or not self.ser.in_waiting:
            return []
        *lines, self.rx = (self.rx + self.ser.read(self.ser.in_waiting)).split(b"\n")
        return [s for s in (ln.decode(errors="ignore").strip() for ln in lines) if s]

    def set_zero(self, start=False):
        """Make the present position the Teensy's zero, but only once it has really arrived.
        start=True: first zero of a run; the Teensy may still hold a position from the last run."""
        rel = self.above_rest - self.zero_at
        if self.ser:
            if not start:
                self._wait(lambda m: self._arrived(m, rel), ask="?")
            self._wait(lambda m: m == "OK zero", ask="Z")
        self.zero_at = self.above_rest
        self.last, self.last_pose = [0.0] * 4, (0.0, 0.0, 0.0)

    def home(self, rest):
        """The plate rests on the towers: tell the Teensy the cranks are 'rest' degrees below horizontal."""
        if self.ser:
            try:
                self._wait(lambda m: m == "OK home 6400", ask=f"H {rest:.2f}", timeout=1.0)
            except RuntimeError:
                sys.exit("The Teensy needs firmware v5, and all 4 drivers need 6400 microsteps.\n"
                         "48 V OFF, then: 1. ./upload_firmware.sh   2. on every driver switch SW6 ON (SW5 off, SW6 on, SW7 off, SW8 on).")
        self.above_rest, self.zero_at = 0.0, rest

    def where(self):
        """The 4 motor angles the Teensy remembers (all 0 after it was restarted), or None."""
        if not self.ser:
            return None
        t0 = time.time()
        self.cmd("?")
        while time.time() - t0 < 1.0:
            for m in self.messages():
                p = m.split()
                if len(p) == 6 and p[0] == "A":
                    return [float(v) for v in p[1:5]]
            time.sleep(0.005)
        return None

    def recall(self, down):
        """The Teensy still knows its zero from the last run, and the plate rests 'down' degrees below it."""
        self.above_rest, self.zero_at, self.up, self.suspect = 0.0, down, True, False
        self.last, self.last_pose = [-down] * 4, (0.0, 0.0, 0.0)

    @staticmethod
    def _arrived(m, rel):
        p = m.split()
        return len(p) == 6 and p[0] == "A" and all(abs(float(v) - rel) < 0.02 for v in p[1:5])

    def _wait(self, good, ask, timeout=2.0):
        t0 = t_ask = time.time()
        self.cmd(ask)
        while time.time() - t0 < timeout:
            for m in self.messages():
                if m.startswith("ERR"):
                    raise RuntimeError(f"Teensy: {m}")
                if good(m):
                    return
            if time.time() - t_ask > 0.05:
                self.cmd(ask); t_ask = time.time()
            time.sleep(0.005)
        raise RuntimeError(f"Teensy did not confirm '{ask}'. Switch the 48 V off.")

    def all_to(self, deg):
        """All 4 cranks together (pure lift, no tilt) to 'deg' above the start position. Small steps only.
        Once you confirmed horizontal, the limits count from there: the start position may have been too high."""
        lo, hi = (self.zero_at - LOWEST, self.zero_at + 44.0) if self.up else (0.0, RAISE_MAX)     # Teensy stops at 45
        deg = max(lo, min(hi, deg))
        self.above_rest = deg
        self.last = [deg - self.zero_at] * 4
        self.cmd("M " + " ".join(f"{v:.3f}" for v in self.last))


# ---------------- camera ----------------
def open_camera(idx, w, h, exposure=None):
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 120)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)         # 1 drops frames: 68 fps instead of 120
    if not cap.isOpened():
        sys.exit(f"Camera {idx} did not open. Try: python3 camera_test.py list")
    if exposure:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # 1 = manual, 3 = automatic
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if got != (w, h):
        print(f"WARNING: asked the camera for {w}x{h} but got {got[0]}x{got[1]}; mm_per_px may be wrong.")
    return cap


def grab_gray(cap):
    ok, frame = cap.read()
    if not ok:
        return None
    return frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def ball_threshold(gray, cfg):
    """Brightness that separates ball and ceiling, from how bright the ceiling is right now."""
    s = gray[::8, ::8]
    s = s[s < GLARE]
    ceiling = float(np.percentile(s, 60)) if len(s) > 100 else 80.0
    f = cfg["dark_pct"] / 100.0
    return ceiling * f if cfg["dark"] else min(250.0, ceiling * (2.0 - f))


def find_ball(gray, thresh, min_r, dark, max_r):
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        (x, y), rad = cv2.minEnclosingCircle(c)
        if rad < min_r or rad > max_r:      # too big = ceiling or shadow, not the ball
            continue
        area = cv2.contourArea(c)
        if area / (math.pi * rad * rad + 1e-6) < 0.55:     # must be roughly round
            continue
        if best is None or area > best[3]:
            best = (x, y, rad, area)
    return best, mask


def expected_radius(lift, cfg):
    """How big a 40 mm ball should look (px) with the plate at this height."""
    d = CAM_TO_BALL + lift
    return CAM_TO_BALL / cfg["mm_per_px"] * 20.0 / math.sqrt(d * d - 400.0)


def edge_points(mask, gray):
    """Outline points of everything dark, without the picture border and without lamp glare."""
    h, w = mask.shape
    cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cnts = [c[:, 0, :] for c in cnts if len(c) > 25]
    if not cnts:
        return np.empty((0, 2))
    p = np.concatenate(cnts)
    p = p[(p[:, 0] > 3) & (p[:, 0] < w - 4) & (p[:, 1] > 3) & (p[:, 1] < h - 4)]
    glare = cv2.dilate((gray[::4, ::4] > GLARE).astype(np.uint8), np.ones((9, 9), np.uint8))
    return p[glare[p[:, 1] // 4, p[:, 0] // 4] == 0].astype(float)


RAYS = np.linspace(0, 2 * math.pi, 180, endpoint=False)
RAY_COS, RAY_SIN = np.cos(RAYS), np.sin(RAYS)


def ring_edges(gray, cx, cy, radius, reach):
    """The strongest brightness step along rays from the centre, within 'reach' px of the expected outline."""
    r = np.arange(radius - reach - 3, radius + reach + 3.1, 1.0)
    px = (cx + np.outer(RAY_COS, r)).astype(np.float32)
    py = (cy + np.outer(RAY_SIN, r)).astype(np.float32)
    h, w = gray.shape
    v = cv2.remap(gray, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    s = cv2.blur(v, (3, 5))                           # along the outline and a little across it
    d = np.abs(s[:, 4:] - s[:, :-4])
    d[(v[:, 4:] > GLARE) | (v[:, :-4] > GLARE)] = 0
    k = np.clip(d.argmax(axis=1), 1, d.shape[1] - 2)
    i = np.arange(len(RAYS))
    a, b, c = d[i, k - 1], d[i, k], d[i, k + 1]
    bend = a - 2 * b + c
    fine = np.where(bend < -1e-3, np.clip((a - c) / (2 * bend - 1e-9), -0.5, 0.5), 0.0)     # between pixels
    rr = r[k + 2] + fine
    x, y = cx + rr * RAY_COS, cy + rr * RAY_SIN
    ok = (b > 5) & (x > 3) & (x < w - 4) & (y > 3) & (y < h - 4)
    return np.stack([x[ok], y[ok]], axis=1)


def track_ball(gray, mask, cx, cy, radius):
    """The ball near (cx, cy), or None. Always the same method, so the answer never flips between two."""
    b = fit_ball(ring_edges(gray, cx, cy, radius, 0.14 * radius), mask, cx, cy, radius, 0.14 * radius, enough=40)
    if b is None or b[3] < 0.5:                       # not where we expected: look wider
        b = (fit_ball(ring_edges(gray, cx, cy, radius, 0.4 * radius), mask, cx, cy, radius, 0.35 * radius, enough=40)
             or fit_ball(edge_points(mask, gray), mask, cx, cy, radius, 0.35 * radius))
    if b is None:
        return None
    c = fit_ball(ring_edges(gray, b[0], b[1], radius, 0.09 * radius), mask, b[0], b[1], radius, 0.09 * radius, enough=40)
    return c or b                                     # second, closer look


def fit_ball(pts, mask, cx, cy, radius, reach, enough=None):
    """Find the ball near (cx, cy): fit a circle of the known radius to the outline points that lie on it.
    Bites taken out by the lamp, a half hidden ball or a dark thing next to it don't move the centre."""
    c = np.array([cx, cy], float)
    band = reach
    for _ in range(14):
        v = pts - c
        dist = np.hypot(v[:, 0], v[:, 1]) + 1e-6
        use = np.abs(dist - radius) < band
        if use.sum() < (enough or 0.5 * radius):
            return None
        n, miss = v[use] / dist[use, None], dist[use] - radius
        k = max(1.5, 0.35 * band)
        wt = np.minimum(1.0, k / (np.abs(miss) + 1e-6))        # far-off points count less
        a = (n * wt[:, None]).T @ n + 1e-3 * np.eye(2)
        step = np.linalg.solve(a, (n * wt[:, None]).T @ miss)
        c += step
        if band <= 0.05 * radius + 1 and np.abs(step).max() < 0.05:
            break
        band = max(0.05 * radius, band * 0.7)
    v = pts - c
    dist = np.hypot(v[:, 0], v[:, 1])
    on = v[np.abs(dist - radius) < 0.05 * radius]
    if len(on) == 0 or math.hypot(c[0] - cx, c[1] - cy) > 1.5 * reach:
        return None
    ang = (np.arctan2(on[:, 1], on[:, 0]) + math.pi) / (2 * math.pi) * 36
    seen = len(np.unique(ang.astype(int) % 36)) / 36.0          # how much of the outline we really see
    if seen < 0.25:
        return None
    real_r = float(np.hypot(on[:, 0], on[:, 1]).mean())
    if seen > 0.45:                                             # nearly half a perfect circle, right where it should
        return float(c[0]), float(c[1]), real_r, seen           # be: that's the ball, even if the lamp shines through it
    h, w = mask.shape                                           # less outline: the inside must be dark too
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    px = np.concatenate([c[0] + f * radius * np.cos(a) for f in (0.3, 0.6, 0.85)]).astype(int)
    py = np.concatenate([c[1] + f * radius * np.sin(a) for f in (0.3, 0.6, 0.85)]).astype(int)
    inn = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    if inn.sum() < 8 or (mask[py[inn], px[inn]] > 0).mean() < 0.6:
        return None
    return float(c[0]), float(c[1]), real_r, seen


class NewBall:
    """No idea where the ball is: try every dark blob and keep the one with the best round outline.
    That takes 50 ms, so it is spread over several pictures: a little in each, and the camera stays at full speed."""
    def __init__(self):
        self.todo, self.best = [], None

    def look(self, gray, mask, r_calc, ratio, budget=0.002):
        """-> the ball in this picture, or None (not there, or still searching)"""
        t0 = time.perf_counter()
        if not self.todo:
            self.best = None
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
                if cv2.contourArea(c) < 0.25 * math.pi * r_calc * r_calc:
                    break
                (bx, by), br = cv2.minEnclosingCircle(c)
                x, y, bw, bh = cv2.boundingRect(c)
                # 1.0 first: that is the usual size
                for f in ([ratio] if ratio else sorted(np.arange(0.80, 1.36, 0.06), key=lambda f: abs(f - 1.0))):
                    self.todo += [(bx, by, r_calc * f), (x + bw / 2, y + bh / 2, r_calc * f)]
        while self.todo:
            b = track_ball(gray, mask, *self.todo.pop(0))
            if b and b[3] >= 0.5 and (self.best is None or b[3] > self.best[3]):
                self.best = b
            if (self.best and self.best[3] > 0.8) or not self.todo:
                b, self.todo, self.best = self.best, [], None
                b = track_ball(gray, mask, *b[:3]) if b else None       # it may be a few pictures old: is it still there?
                return b if b and b[3] >= 0.5 else None
            if time.perf_counter() - t0 > budget:
                break
        return None


def put(vis, lines, y0=20, color=(0, 255, 255)):
    for i, t in enumerate(lines):
        cv2.putText(vis, t, (8, y0 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(vis, t, (8, y0 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def view_scale(cfg, lift):
    """mm per pixel at the ball; a higher plate is further from the camera."""
    return cfg["mm_per_px"] * (CAM_TO_BALL + lift) / CAM_TO_BALL


def plate_mm_to_px(x, y, w, h, cfg, lift=0.0):
    fu, fv = EDGE_VEC[cfg["front_edge"]]
    ru, rv = EDGE_VEC[cfg["right_edge"]]
    s = view_scale(cfg, lift)
    return int(round(w / 2.0 + (x * ru - y * fu) / s)), int(round(h / 2.0 + (x * rv - y * fv) / s))


def ball_to_plate_mm(bx, by, w, h, cfg, lift=0.0):
    """Image pixel -> plate mm: x toward M4 (your right), y toward M3 (back)."""
    du, dv = bx - w / 2.0, by - h / 2.0
    fu, fv = EDGE_VEC[cfg["front_edge"]]
    ru, rv = EDGE_VEC[cfg["right_edge"]]
    s = view_scale(cfg, lift)
    x = (du * ru + dv * rv) * s
    y = -(du * fu + dv * fv) * s
    return x, y


# ---------------- steps ----------------
def camera_setup(cap, cfg):
    """Click the image edge facing the FRONT, then the edge facing your RIGHT."""
    clicks = []

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            h, w = param
            d = {"left": x, "right": w - x, "top": y, "bottom": h - y}
            clicks.append(min(d, key=d.get))

    cv2.setMouseCallback("bouncer", on_mouse, None)
    oops = ""
    steps = [("Where is the front?", "Stand at the cable side and hold your hand over the edge of the plate nearest to you."),
             ("Where is the right?", "Now hold your hand over the edge on your right.")]
    while len(clicks) < 2:
        gray = grab_gray(cap)
        if gray is None:
            continue
        h, w = gray.shape
        cv2.setMouseCallback("bouncer", on_mouse, (h, w))
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        what, how = steps[len(clicks)]
        put(vis, [what, oops + how, "Then click the side of the picture where your hand appears."])
        cv2.imshow("bouncer", vis)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            return False
        if len(clicks) == 2:
            f, r = clicks
            if EDGE_VEC[f][0] * EDGE_VEC[r][0] + EDGE_VEC[f][1] * EDGE_VEC[r][1] != 0:
                oops = "Front and right must be neighbours. Let's try again. "
                clicks.clear()
    cfg["front_edge"], cfg["right_edge"] = clicks
    save_cfg(cfg)
    print(f"Camera setup saved: front = {clicks[0]} edge, right = {clicks[1]} edge of the picture.")
    return True


def move_all(teensy, target, cap=None, note="Press Space to stop at any time"):
    """Raise or lower all 4 arms together along a sine curve: slow start, slow stop.
    Returns False if stopped with q or space."""
    a0, d = teensy.above_rest, target - teensy.above_rest
    secs = max(0.2, math.pi / 2 * abs(d) / RAISE_SPEED)
    t0 = time.time()
    while True:
        u = min(1.0, (time.time() - t0) / secs)
        teensy.all_to(a0 + d * (0.5 - 0.5 * math.cos(math.pi * u)))
        if cap is not None:
            show(cap, ["Going up" if d > 0 else "Going down", note, reading(teensy)])
            if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord(' ')):
                return False
        check_errors(teensy)
        if u >= 1.0:
            return True
        time.sleep(0.005)


def show(cap, lines):
    gray = grab_gray(cap)
    if gray is not None:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        put(vis, lines)
        cv2.imshow("bouncer", vis)


def check_errors(teensy):
    for m in teensy.messages():
        if m.startswith("ERR"):
            raise RuntimeError(f"Teensy: {m}")


def reading(teensy):
    return f"cranks at {teensy.above_rest - teensy.zero_at:+.1f}°" if teensy.up else f"raised {teensy.above_rest:.1f}°"


def jog(teensy, cap, lines, lowest, highest, step=1.0):
    """You move all 4 arms with the up / down arrows (or u / j) until it's right. Enter -> True, q -> False.
    The screen stays the same while the arms move. They never run more than 2 steps behind your presses,
    so they stop almost at once when you let go. Space stops them right there."""
    t_limit, goal, speed, done, last = 0.0, teensy.above_rest, 0.0, False, time.time()
    t_open = last + 0.7                               # a late click on Stop must not count as 'yes'
    while True:
        show(cap, lines + (["This is as far as it may go in this step."] if time.time() - t_limit < 3 else []) + [reading(teensy)])
        now = time.time(); dt = min(0.05, now - last); last = now
        left = goal - teensy.above_rest
        want = math.copysign(min(RAISE_SPEED, math.sqrt(2 * JOG_ACC * abs(left))), left)      # slows down before the goal
        speed += max(-JOG_ACC * dt * 1.5, min(JOG_ACC * dt * 1.5, want - speed))
        if abs(left) <= max(0.02, abs(speed) * dt):
            speed = 0.0
            teensy.all_to(goal)                       # (also keeps talking, so the Teensy knows we're here)
            if done:
                return True
        else:
            teensy.all_to(teensy.above_rest + speed * dt)
        check_errors(teensy)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            return False
        if k in (10, 13):
            done = now > t_open                       # as soon as the arms have arrived
        elif k == ord(' '):
            goal, speed, done = teensy.above_rest, 0.0, False
        elif k in (UP, DOWN, ord('u'), ord('j')):
            done, d = False, step if k in (UP, ord('u')) else -step
            here = teensy.above_rest
            if (goal - here) * d < 0:                 # the other way: turn round now
                goal = here
            goal = max(here - 2 * step, min(here + 2 * step, goal + d))
            if not lowest - 0.01 <= goal <= highest + 0.01:
                t_limit = time.time()
            goal = max(lowest, min(highest, goal))
        time.sleep(0.002)


def raise_to_level(teensy, cap, cfg):
    """From resting on the towers up to cranks horizontal; you confirm, then that is zero."""
    known = cfg["down_deg"]
    teensy.home(min(known or 60.0, 65.0))
    print("Raising the plate...")
    if not move_all(teensy, known or REST_GUESS - 10, cap):
        return False
    while True:
        if not jog(teensy, cap, ["Are all 4 cranks horizontal?", "Look from the side and use the arrows until they are."], 0.0, RAISE_MAX):
            return False
        if teensy.above_rest >= 10.0:
            break
        print("The plate has hardly been raised yet. Press the up arrow until the cranks are horizontal.")
    teensy.set_zero()
    teensy.up = True
    if known and abs(teensy.above_rest - known) > 3.0:
        print(f"NOTE: it took {teensy.above_rest:.0f} degrees up, but the way down is {known:.0f}. "
              "The motors skipped steps, or the plate was not fully down at the start. Staying at level height.")
        teensy.suspect = True
    print("Zero set.")
    return True


def find_touchdown(teensy, cap, cfg):
    """Lower in small steps until you see the plate touch the towers; saves the way down."""
    if not move_all(teensy, teensy.zero_at - (REST_GUESS - 15), cap,
                    "Press Space if the plate touches the towers"):
        pass                                          # stopped by hand: go on from here
    if jog(teensy, cap, ["Is the plate just touching the towers?", "Lower it with the down arrow until it does."],
           teensy.zero_at - LOWEST, teensy.zero_at):
        down = teensy.zero_at - teensy.above_rest
        if down > 15.0:
            cfg["down_deg"], cfg["bottom_seen"] = round(down, 2), False     # looked at once more at the end of the run
            save_cfg(cfg)
            print(f"Saved: the towers are {down:.1f} degrees below horizontal.")
            return True
        print("That is too close to horizontal to be the towers, not saved.")
    return False


def lost_degrees(mm):
    """Crank degrees that belong to a plate that sank this many mm."""
    return plate_to_motors(0, 0, 18.0)[0] - plate_to_motors(0, 0, 18.0 - min(45.0, mm))[0] if mm > 0 else 0.0


def go_down(teensy, cap, cfg, look=False):
    """Finish: back onto the towers. Measured from the horizontal position you confirmed, not from
    the number of steps on the way up, so skipped steps can't push the plate into the towers."""
    if not teensy.up:
        move_all(teensy, 0.0, cap, "Press Space the moment it touches the towers")
    elif teensy.zero_at > 0:
        if cfg["down_deg"]:
            down = max(0.0, min(LOWEST, cfg["down_deg"]) - lost_degrees(teensy.sunk))     # it is part of the way down already
            there = move_all(teensy, teensy.zero_at - down, cap, "Press Space if it already rests on the towers")
            if look and teensy.sunk == 0 and not (there and cfg.get("bottom_seen")):
                confirm_bottom(teensy, cap, cfg)
        else:
            find_touchdown(teensy, cap, cfg)


def smooth_moves(teensy, cap, keyframes, hz=50, can_stop=True, title="Moving", ease=True):
    """Move through (roll, pitch, lift, seconds) keyframes with smooth easing. q/space aborts."""
    cur = teensy.last_pose                      # start from wherever the plate is now
    for (r1, p1, l1, secs) in keyframes:
        n = max(1, int(secs * hz))
        r0, p0, l0 = cur
        for k in range(1, n + 1):
            t0 = time.time()
            u = 0.5 - 0.5 * math.cos(math.pi * k / n) if ease or secs > 0.3 else k / n
            r, p, l = r0 + (r1 - r0) * u, p0 + (p1 - p0) * u, l0 + (l1 - l0) * u
            teensy.pose(r, p, l)
            gray = grab_gray(cap)
            if gray is not None:
                vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                put(vis, [title, "Press Space if anything binds" if can_stop else ""])
                cv2.imshow("bouncer", vis)
            k_ = cv2.waitKey(1) & 0xFF
            if can_stop and k_ in (ord('q'), ord(' ')):
                return False
            for m in teensy.messages():
                if m.startswith("ERR"):
                    print("Teensy:", m)
            time.sleep(max(0.0, 1.0 / hz - (time.time() - t0)))
        cur = (r1, p1, l1)
    return True


def confirm_bottom(teensy, cap, cfg):
    """The saved bottom may be too high or too low: you look, correct it with the arrows, and from then on it is right."""
    if jog(teensy, cap, ["Does the plate rest on the towers?", "Lower it with the down arrow until it just touches."],
           teensy.zero_at - LOWEST, teensy.zero_at):
        down = teensy.zero_at - teensy.above_rest
        if down > 15.0:
            cfg["down_deg"], cfg["bottom_seen"] = round(down, 2), True
            print(f"Saved: the towers are {down:.1f} degrees below horizontal.")


def finish(teensy, cap, cfg, look=False):
    """Always end the same way: level, down onto the towers, stop."""
    try:
        if teensy.up:
            _, _, l = teensy.last_pose
            if teensy.above_rest == teensy.zero_at:                # the last move was a plate pose
                smooth_moves(teensy, cap, [(0, 0, l, 0.7), (0, 0, 0, 0.5 + l / 12)], can_stop=False)
        go_down(teensy, cap, cfg, look)
        time.sleep(0.3)
    except Exception as e:
        print(f"Could not finish the way down ({e}). Hold the plate, then switch the 48 V off.")
    teensy.cmd("S")
    cap.release()
    cv2.destroyAllWindows()


LEARNED = os.path.join(HERE, "learned_shapes.json")


def load_learned(path):
    """Lap corrections from earlier runs, so a shape starts out good."""
    try:
        with open(LEARNED) as f:
            path.learned = {s: {int(k): complex(*v) for k, v in m.items()} for s, m in json.load(f).items()}
    except (OSError, ValueError, TypeError, AttributeError):
        path.learned = {}


def save_learned(path):
    write_json(LEARNED, {s: {k: [round(c.real, 5), round(c.imag, 5)] for k, c in m.items()} for s, m in path.learned.items() if m})


if __name__ == "__main__":
    sys.exit("Everything is in one program now:  python3 buddy.py")
