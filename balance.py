#!/usr/bin/env python3
"""Ball Bouncer - BALANCE program (Pi).

What it does, in order:
  1. Starts with the plate RESTING on the motor towers (arms relaxed), 48 V on.
  2. Raises all 4 arms together, smoothly, until you confirm the cranks are horizontal (u / j, Enter).
     That position becomes zero. On quit the plate is lowered onto the towers again.
     Run range_finder.py once: it measures the way down and how high the machine can go.
  3. Calibration wiggle: small, slow, coordinated moves (lift, tilt each way, a circle)
     so you can see every arm works and in the right direction.
  4. Camera setup (first run, or with --setup): you click which image edge is the
     FRONT of the machine and which is the RIGHT. Saved to bouncer_config.json.
  5. Balances the ball: keeps it in the middle of the plate.

Run:   python3 balance.py              normal run
       python3 balance.py --setup      redo the camera setup
       python3 balance.py --nowiggle   skip the wiggle
       python3 balance.py --dry        no Teensy (camera and maths only)
       python3 balance.py --levelstart cranks already horizontal at the start (cranks-only tests)

Keys (camera window):
  q        quit: plate goes level, then the program stops
  space    pause / resume (paused = level)
  + / -    stronger / gentler balancing
  w / s    trim: raise / lower the BACK (M3) side a little   (to make the plate truly level)
  d / a    trim: raise / lower the RIGHT (M4) side a little
  i        switch dark-ball / bright-ball detection
  c        save trims, threshold and settings
  r        redo the camera setup

Shapes (the ball follows a moving point):
  1 circle   2 square   3 triangle   4 star   5 figure 8       0  stop, back to the middle
  [ / ]    smaller / bigger shape          , / .    slower / faster
  (each lap it learns from its own repeating errors; saved in learned_shapes.json, f = forget)
  u / j    plate higher / lower by 1 mm (works any time, up to the measured range)
"""
import argparse, json, math, os, sys, time
from collections import deque
import cv2
import numpy as np
import control as C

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
MOTOR_MIN, MOTOR_MAX = -20.0, 25.0     # MOTOR_MAX is replaced by the measured motor_max (range_finder.py)
TWIST_MAX = 1.9              # degrees, just inside the Teensy's own twist check
RAISE_MAX = 75.0             # most the arms may be raised from the resting position, degrees
RAISE_SPEED = 15.0           # top speed of the raise and lower moves, degrees per second
REST_GUESS = 45.0            # resting position, degrees below horizontal, until range_finder.py measures it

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
    # measured by range_finder.py:
    "down_deg": None,        # from horizontal down to where the plate touches the towers, degrees
    "motor_max": None,       # highest safe crank angle
    "work_lift": 0.0,        # height above level used for balancing, mm
    "r_rest_px": None,       # ball radius in pixels when resting on the plate (set by bounce_tools.py height)
}
EDGE_VEC = {"top": (0, -1), "bottom": (0, 1), "left": (-1, 0), "right": (1, 0)}


def load_cfg():
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH) as f:
            cfg.update(json.load(f))
    return cfg


def save_cfg(cfg):
    with open(CFG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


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
    def __init__(self, port, dry):
        self.ser = None
        self.rx = b""                          # unfinished line from the Teensy
        self.last = [0.0] * 4
        self.last_pose = (0.0, 0.0, 0.0)
        self.above_rest = 0.0                  # where all 4 cranks are, degrees above the start position
        self.zero_at = 0.0                     # where the Teensy's zero is, same scale
        self.suspect = False                   # True if the way up did not match the measured way down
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
        """All 4 cranks together (pure lift, no tilt) to 'deg' above the start position. Small steps only."""
        deg = max(0.0, min(self.zero_at + 44.0 if self.up else RAISE_MAX, deg))     # Teensy stops at 45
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


def new_ball(gray, mask, r_calc, ratio):
    """No idea where the ball is: try every dark blob and keep the one with the best round outline."""
    best = None
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(c) < 0.25 * math.pi * r_calc * r_calc:
            break
        (bx, by), br = cv2.minEnclosingCircle(c)
        x, y, bw, bh = cv2.boundingRect(c)
        for f in ([ratio] if ratio else np.arange(0.80, 1.36, 0.06)):
            for gx, gy in ((bx, by), (x + bw / 2, y + bh / 2)):
                b = track_ball(gray, mask, gx, gy, r_calc * f)
                if b and b[3] >= 0.5 and (best is None or b[3] > best[3]):
                    best = b
        if best and best[3] > 0.8:
            break
    return best


def put(vis, lines, y0=20, color=(0, 255, 255)):
    for i, t in enumerate(lines):
        cv2.putText(vis, t, (8, y0 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(vis, t, (8, y0 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def draw_arm_labels(vis, cfg):
    """Write M1..M4 on the image edges they face, so you can see what's what."""
    if not cfg["front_edge"]:
        return
    h, w = vis.shape[:2]
    pos = {"top": (w // 2, 18), "bottom": (w // 2, h - 8), "left": (6, h // 2), "right": (w - 80, h // 2)}
    opp = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
    f, r = cfg["front_edge"], cfg["right_edge"]
    labels = {f: "M1 front", opp[f]: "M3 back", r: "M4 right", opp[r]: "M2 left"}
    for edge, txt in labels.items():
        x, y = pos[edge]
        if edge in ("top", "bottom"):
            x -= 30
        cv2.putText(vis, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(vis, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 160, 0), 1)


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
    steps = ["Stand at the FRONT. Put your hand over the FRONT edge of the plate,",
             "Now put your hand over the RIGHT edge of the plate (your right),"]
    while len(clicks) < 2:
        gray = grab_gray(cap)
        if gray is None:
            continue
        h, w = gray.shape
        cv2.setMouseCallback("bouncer", on_mouse, (h, w))
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        put(vis, ["CAMERA SETUP", steps[len(clicks)], "then CLICK the edge of this picture where your hand appears.",
                  "(q = quit)"])
        if clicks:
            put(vis, [f"front = {clicks[0]} edge"], y0=h - 30, color=(0, 255, 0))
        cv2.imshow("bouncer", vis)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            return False
        if len(clicks) == 2:
            f, r = clicks
            if EDGE_VEC[f][0] * EDGE_VEC[r][0] + EDGE_VEC[f][1] * EDGE_VEC[r][1] != 0:
                print("Front and right must be neighbouring edges, not the same or opposite. Try again.")
                clicks.clear()
    cfg["front_edge"], cfg["right_edge"] = clicks
    save_cfg(cfg)
    print(f"Camera setup saved: front = {clicks[0]} edge, right = {clicks[1]} edge of the picture.")
    return True


def move_all(teensy, target, cap=None, note="(q or space = stop)"):
    """Raise or lower all 4 arms together along a sine curve: slow start, slow stop.
    Returns False if stopped with q or space."""
    a0, d = teensy.above_rest, target - teensy.above_rest
    secs = max(0.2, math.pi / 2 * abs(d) / RAISE_SPEED)
    t0 = time.time()
    while True:
        u = min(1.0, (time.time() - t0) / secs)
        teensy.all_to(a0 + d * (0.5 - 0.5 * math.cos(math.pi * u)))
        if cap is not None:
            show(cap, [f"{'RAISING' if d > 0 else 'LOWERING'}   {teensy.above_rest:.1f} deg", note])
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


def jog(teensy, cap, lines, lowest, highest, step=1.0):
    """You move all 4 arms with u / j until it's right. Enter -> True, q -> False."""
    while True:
        show(cap, lines + [f"u = up {step:g} deg    j = down {step:g} deg", "Enter = yes, here    q = cancel",
                           f"{teensy.above_rest - teensy.zero_at:+.1f} deg" if teensy.up else
                           f"{teensy.above_rest:.1f} deg above the start"])
        teensy.all_to(teensy.above_rest)              # keep talking so the Teensy knows we're here
        check_errors(teensy)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            return False
        if k in (10, 13):
            return True
        if k in (ord('u'), ord('j')):
            goal = teensy.above_rest + (step if k == ord('u') else -step)
            if not move_all(teensy, max(lowest, min(highest, goal)), cap):
                return False


def raise_to_level(teensy, cap, cfg):
    """From resting on the towers up to cranks horizontal; you confirm, then that is zero."""
    known = cfg["down_deg"]
    teensy.home(min(known or 60.0, 65.0))
    print("Raising the plate...")
    if not move_all(teensy, known or REST_GUESS - 10, cap):
        return False
    print("Click the camera window. u / j until all 4 cranks are horizontal, then Enter. q = cancel.")
    while True:
        if not jog(teensy, cap, ["ARE ALL 4 CRANKS HORIZONTAL?"], 0.0, RAISE_MAX):
            return False
        if teensy.above_rest >= 10.0:
            break
        print("The plate has hardly been raised yet. Press u until the cranks are horizontal.")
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
    if not move_all(teensy, teensy.zero_at - (REST_GUESS - 15), cap, "(space = stop, if it touches the towers)"):
        pass                                          # stopped by hand: go on from here
    print("Press j until the plate JUST touches the towers, then Enter.")
    if jog(teensy, cap, ["HAS THE PLATE JUST TOUCHED THE TOWERS?"],
           max(0.0, teensy.zero_at - 65.0), teensy.zero_at):
        down = teensy.zero_at - teensy.above_rest
        if down > 15.0:
            cfg["down_deg"] = round(down, 2)
            save_cfg(cfg)
            print(f"Saved: the towers are {down:.1f} degrees below horizontal.")
            return True
        print("That is too close to horizontal to be the towers, not saved.")
    return False


def go_down(teensy, cap, cfg):
    """Finish: back onto the towers. Measured from the horizontal position you confirmed, not from
    the number of steps on the way up, so skipped steps can't push the plate into the towers."""
    if not teensy.up:
        move_all(teensy, 0.0, cap, "PRESS SPACE THE MOMENT IT TOUCHES THE TOWERS")
    elif teensy.zero_at > 0:                          # (0 = --levelstart or --dry: nothing to lower)
        if cfg["down_deg"]:
            move_all(teensy, max(0.0, teensy.zero_at - cfg["down_deg"]), cap, "(space = stop here)")
        else:
            find_touchdown(teensy, cap, cfg)


def smooth_moves(teensy, cap, keyframes, hz=50, can_stop=True, title="CALIBRATION WIGGLE", ease=True):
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
                put(vis, [f"{title}  (q or space = stop)" if can_stop else title,
                          f"roll {r:+.1f}  pitch {p:+.1f}  lift {l:+.1f} mm",
                          "M1 {:+.1f}  M2 {:+.1f}  M3 {:+.1f}  M4 {:+.1f}".format(*teensy.last)])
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


def finish(teensy, cap, cfg):
    """Always end the same way: level, down onto the towers, stop."""
    try:
        if teensy.up:
            _, _, l = teensy.last_pose
            if teensy.above_rest == teensy.zero_at:                # the last move was a plate pose
                smooth_moves(teensy, cap, [(0, 0, l, 0.7), (0, 0, 0, 0.5 + l / 12)], can_stop=False)
        go_down(teensy, cap, cfg)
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
    with open(LEARNED, "w") as f:
        json.dump({s: {k: [round(c.real, 5), round(c.imag, 5)] for k, c in m.items()}
                   for s, m in path.learned.items() if m}, f)


def open_log():
    """One line per camera frame in logs/, to tune the physics from real runs. Keeps the last 20."""
    try:
        d = os.path.join(HERE, "logs")
        os.makedirs(d, exist_ok=True)
        for old in sorted(f for f in os.listdir(d) if f.startswith("run_") and f.endswith(".csv"))[:-19]:
            os.remove(os.path.join(d, old))
        f = open(os.path.join(d, time.strftime("run_%Y%m%d_%H%M%S.csv")), "w")
        f.write("time,seen_x,seen_y,x,y,vx,vy,roll,pitch,lift,target_x,target_y,shape,rejected,radius,visible\n")
        return f
    except OSError as e:
        print("No log file:", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--h", type=int, default=480)
    ap.add_argument("--setup", action="store_true", help="redo the camera setup")
    ap.add_argument("--nowiggle", action="store_true")
    ap.add_argument("--dry", action="store_true", help="no Teensy")
    ap.add_argument("--levelstart", action="store_true", help="cranks are already horizontal")
    args = ap.parse_args()
    cfg = load_cfg()
    global MOTOR_MAX
    MOTOR_MAX = cfg["motor_max"] or MOTOR_MAX

    print("\nSTART POSITION CHECK")
    if args.levelstart:
        print("  - all 4 cranks horizontal")
    else:
        print("  - plate resting flat on all 4 motor towers, arms relaxed")
    print("  - arms and plate free to move, nothing on the plate")
    print("  - 48 V power supply switched ON (motors feel stiff)")
    input("Press Enter when ready (Ctrl+C to cancel) ")

    teensy = Teensy(args.port, args.dry)
    cap = open_camera(args.cam, args.w, args.h, cfg["exposure"])
    cv2.namedWindow("bouncer")

    try:
        if args.levelstart or args.dry:
            teensy.set_zero(start=True)
            teensy.up = True
        elif not raise_to_level(teensy, cap, cfg):
            print("Cancelled, going back down.")
            return
        if not args.nowiggle:
            wig = [(0, 0, 5, 1.5), (0, 0, 0, 1.5),            # lift 5 mm and back
                   (3, 0, 0, 1.0), (-3, 0, 0, 1.5), (0, 0, 0, 1.0),   # back side up, then front
                   (0, 3, 0, 1.0), (0, -3, 0, 1.5), (0, 0, 0, 1.0)]   # right side up, then left
            circ = [(3 * math.sin(a), 3 * math.cos(a), 0, 0.15) for a in np.linspace(0, 2 * math.pi, 25)[1:]]
            print("Wiggle: lift, back up, front up, right up, left up, a circle. Watch each arm.")
            if not (smooth_moves(teensy, cap, wig + [(0, 3, 0, 0.8)]) and smooth_moves(teensy, cap, circ, ease=False)
                    and smooth_moves(teensy, cap, [(0, 0, 0, 1.0)])):
                print("Wiggle stopped.")
                return

        if args.setup or not cfg["front_edge"]:
            if not camera_setup(cap, cfg):
                return

        # ---------------- balance loop ----------------
        cv2.createTrackbar("ball darkness %", "bouncer", int(cfg["dark_pct"]), 100, lambda v: None)
        paused = False
        ctl, path = C.Controller(), C.ShapePath()
        load_learned(path)
        lift_top = highest_lift()
        lift = C.Glide(teensy.last_pose[2], LIFT_SPEED)     # mm above level, glides to lift.goal
        lift.goal = 0.0 if teensy.suspect else min(cfg["work_lift"], lift_top)
        ball_r = None                       # real / calculated ball size, learned when it is in full view
        frame_no = 0
        trail = deque(maxlen=1500)          # where the ball has been (mm), drawn on the picture
        tilt = [0.0, 0.0]                   # roll, pitch actually sent
        log = open_log()
        t_prev = time.time()
        fps_t, fps_n, fps = time.time(), 0, 0.0
        lost = 0
        while True:
            gray = grab_gray(cap)
            if gray is None:
                print("camera read failed"); break
            now = time.time(); dt = max(1e-3, min(0.05, now - t_prev)); t_prev = now
            h, w = gray.shape
            lift.step(dt)
            r_calc = expected_radius(lift.x, cfg)
            r_now = r_calc * (ball_r or 1.0)
            cfg["dark_pct"] = max(40, min(97, cv2.getTrackbarPos("ball darkness %", "bouncer")))
            _, mask = find_ball(gray, ball_threshold(gray, cfg), cfg["min_r"], cfg["dark"], cfg["max_r"])
            ball = None
            if ctl.est:                                 # look where physics says the ball must be
                gx, gy = plate_mm_to_px(*ctl.est[:2], w, h, cfg, lift.x)
                ball = track_ball(gray, mask, gx, gy, r_now)
            if ball is None:                            # new ball, or it was moved
                ball = new_ball(gray, mask, r_calc, ball_r if ctl.est else None)
            if ball and ball[3] > 0.6:                  # learn how big the ball really looks
                q = ball[2] / r_calc
                ball_r = q if ball_r is None or ctl.est is None else ball_r + 0.05 * (q - ball_r)
            seen = ball_to_plate_mm(ball[0], ball[1], w, h, cfg, lift.x) if ball else None
            want = [0.0, 0.0]
            if paused:
                ctl.reset(); path.reset()
            elif ctl.advance(dt, seen, min(1.0, max(0.0, (ball[3] - 0.4) / 0.4)) if ball else 1.0):         # physics + camera; physics alone if the ball is hidden
                path.step(dt)
                want = ctl.tilt(dt, cfg["gain"], path)
                if seen and not ctl.rejected:
                    path.learn(ctl.est[0], ctl.est[1], dt)
                if path.active:
                    trail.append(ctl.est[:2])
            else:
                path.reset(); trail.clear()

            n = math.hypot(*want)
            if n > MAX_TILT:
                want = [want[0] * MAX_TILT / n, want[1] * MAX_TILT / n]
            step = MAX_TILT_RATE * dt
            for k in range(2):
                tilt[k] += max(-step, min(step, want[k] - tilt[k]))
            for part in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):         # less tilt if this pose is past the motor limits
                if teensy.pose(part * tilt[0] + cfg["trim_roll"], part * tilt[1] + cfg["trim_pitch"], lift.x):
                    break
            tilt = [part * tilt[0], part * tilt[1]]
            ctl.applied(tilt[0], tilt[1], dt)
            if log:
                est = ctl.est or ("",) * 4
                log.write(",".join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in
                                   (now, *(seen or ("", "")), *est, *tilt, lift.x, *path.target(plain=True)[0], path.name,
                                    int(ctl.rejected), *((ball[2], min(1.0, ball[3])) if ball else ("", "")))) + "\n")
            for m in teensy.messages():
                if m.startswith("ERR") or m.startswith("HOLD"):
                    print("Teensy:", m)

            fps_n += 1
            if now - fps_t >= 1.0:
                fps = fps_n / (now - fps_t); fps_t, fps_n = now, 0

            frame_no += 1
            if frame_no % 4:                    # draw and read keys 30 times a second, control 120 times
                continue
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.drawMarker(vis, (w // 2, h // 2), (90, 90, 90), cv2.MARKER_CROSS, 30, 1)
            draw_arm_labels(vis, cfg)
            if ball:
                cv2.circle(vis, (int(ball[0]), int(ball[1])), int(ball[2]), (0, 255, 0), 2)
            if path.active:
                if len(trail) > 1:
                    pts = np.array([plate_mm_to_px(px, py, w, h, cfg, lift.x) for px, py in trail], np.int32)
                    cv2.polylines(vis, [pts], False, (255, 200, 0), 2)
                cv2.drawMarker(vis, plate_mm_to_px(*path.target(plain=True)[0], w, h, cfg, lift.x), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            if ctl.est and (not ball or ctl.rejected):                 # hidden: draw where physics says it is
                cv2.circle(vis, plate_mm_to_px(*ctl.est[:2], w, h, cfg, lift.x), int(r_calc), (0, 165, 255), 2)
            pos = f"ball x {ctl.est[0]:+.0f} y {ctl.est[1]:+.0f} mm" if ctl.est else "no ball"
            pos += f"   {'HOLDING STILL' if ctl.resting else path.name}"
            put(vis, [f"BALANCE{'  PAUSED' if paused else ''}  {fps:.0f} fps  gain {cfg['gain']:.2f}  "
                      f"{'dark' if cfg['dark'] else 'bright'} ball", pos,
                      f"tilt: back {tilt[0]:+.1f}  right {tilt[1]:+.1f}   trim {cfg['trim_roll']:+.1f} {cfg['trim_pitch']:+.1f}",
                      "M1 {:+.1f}  M2 {:+.1f}  M3 {:+.1f}  M4 {:+.1f}".format(*teensy.last),
                      f"height {lift.x:+.0f} of {lift_top:.0f} mm (u/j)   shapes 1-5, 0 = stop",
                      f"size {path.size:.0f} mm ([ ])   speed {path.speed:.1f} (, .)"],
                y0=40)
            sm = cv2.resize(mask, (w // 4, h // 4))
            vis[h - h // 4:, w - w // 4:] = cv2.cvtColor(sm, cv2.COLOR_GRAY2BGR)
            cv2.imshow("bouncer", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                save_learned(path)
                break
            elif k == ord('f'): path.learned = {}; print("Forgot the learned shape corrections.")
            elif k == ord(' '): paused = not paused
            elif k in (ord('+'), ord('=')): cfg["gain"] = round(min(3.0, cfg["gain"] + 0.1), 2)
            elif k == ord('-'): cfg["gain"] = round(max(0.1, cfg["gain"] - 0.1), 2)
            elif k == ord('w'): cfg["trim_roll"] = round(cfg["trim_roll"] + 0.1, 2)
            elif k == ord('s'): cfg["trim_roll"] = round(cfg["trim_roll"] - 0.1, 2)
            elif k == ord('d'): cfg["trim_pitch"] = round(cfg["trim_pitch"] + 0.1, 2)
            elif k == ord('a'): cfg["trim_pitch"] = round(cfg["trim_pitch"] - 0.1, 2)
            elif k != 255 and chr(k) in C.SHAPES:
                path.choose(chr(k)); trail.clear()
            elif k == ord('0'): path.choose(None)
            elif k == ord('u'): lift.goal = min(lift_top, lift.goal + 1.0)
            elif k == ord('j'): lift.goal = max(0.0, lift.goal - 1.0)
            elif k == ord(']'): path.size = min(C.SIZE_MAX, 0.9 * h / 2 * view_scale(cfg, lift.x), path.size + 2.0)
            elif k == ord('['): path.size = max(C.SIZE_MIN, path.size - 2.0)
            elif k == ord('.'): path.speed = round(min(C.SPEED_MAX, path.speed + 0.1), 1)
            elif k == ord(','): path.speed = round(max(C.SPEED_MIN, path.speed - 0.1), 1)
            elif k == ord('i'): cfg["dark"] = not cfg["dark"]
            elif k == ord('c'): save_cfg(cfg); print("Settings saved.")
            elif k == ord('r'):
                teensy.pose(cfg["trim_roll"], cfg["trim_pitch"], lift.x)
                camera_setup(cap, cfg)
    except KeyboardInterrupt:
        pass
    finally:
        finish(teensy, cap, cfg)


if __name__ == "__main__":
    main()
