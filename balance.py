#!/usr/bin/env python3
"""Ball Bouncer - BALANCE program (Pi).

What it does, in order:
  1. Starts with the plate RESTING on the motor towers (arms relaxed), 48 V on.
  2. Raises all 4 arms together until the cranks are horizontal. The first time you do this
     with the u / j keys and press Enter; the angle is saved and later runs do it for you.
     That position becomes zero. On quit the plate is lowered back onto the towers.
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
"""
import argparse, json, math, os, sys, time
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
MOTOR_MIN, MOTOR_MAX = -20.0, 25.0
RAISE_MAX = 60.0             # most the arms may be raised from the resting position, degrees
RAISE_SPEED = 10.0           # degrees per second
RAISE_CHUNK = 18.0           # re-zero the Teensy this often on the way, to stay inside its limits

# ---------------- balancing (PID) ----------------
KP = 0.070                   # degrees of tilt per mm of ball offset
KD = 0.035                   # degrees per (mm/s) of ball speed
KI = 0.010                   # degrees per (mm*s), slowly removes a steady offset
I_MAX = 2.0                  # integral limit, degrees

DEFAULT_CFG = {
    "front_edge": None,      # which image edge faces the front: "top", "bottom", "left", "right"
    "right_edge": None,      # which image edge faces your right (M4)
    "mm_per_px": 0.213,      # calculated for the stock lens at ball height, 640x480 mode (check with a ruler)
    "thresh": 65, "dark": True,
    "min_r": 6, "max_r": 200,   # ball radius limits, px (about 94 at working height, 165 with the plate down)
    "exposure": 80,          # fixed exposure, 0.1 ms units (80 = 8 ms), so the threshold stays valid
    "trim_roll": 0.0, "trim_pitch": 0.0, "gain": 1.0,
    "rest_deg": None,        # crank angle from resting on the towers up to horizontal (set on the first run)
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


# ---------------- Teensy link ----------------
class Teensy:
    def __init__(self, port, dry):
        self.ser = None
        self.rx = b""                          # unfinished line from the Teensy
        self.last = [0.0] * 4
        self.last_pose = (0.0, 0.0, 0.0)
        self.above_rest = 0.0                  # where all 4 cranks are, degrees above the start position
        self.zero_at = 0.0                     # where the Teensy's zero is, same scale
        self.up = False                        # True once the plate is at working height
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
        if any(v < MOTOR_MIN or v > MOTOR_MAX for v in a):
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
            self._wait(lambda m: m == "OK zero", ask="Z", once=True)
        self.zero_at = self.above_rest
        self.last, self.last_pose = [0.0] * 4, (0.0, 0.0, 0.0)

    @staticmethod
    def _arrived(m, rel):
        p = m.split()
        return len(p) == 6 and p[0] == "A" and all(abs(float(v) - rel) < 0.02 for v in p[1:5])

    def _wait(self, good, ask, once=False, timeout=2.0):
        t0 = t_ask = time.time()
        self.cmd(ask)
        while time.time() - t0 < timeout:
            for m in self.messages():
                if m.startswith("ERR"):
                    raise RuntimeError(f"Teensy: {m}")
                if good(m):
                    return
            if not once and time.time() - t_ask > 0.05:
                self.cmd(ask); t_ask = time.time()
            time.sleep(0.005)
        raise RuntimeError(f"Teensy did not confirm '{ask}'. Switch the 48 V off.")

    def all_to(self, deg):
        """All 4 cranks together (pure lift, no tilt) to 'deg' above the start position. Small steps only."""
        deg = max(0.0, min(RAISE_MAX, deg))
        if abs(deg - self.zero_at) > RAISE_CHUNK:
            self.set_zero()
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


def ball_to_plate_mm(bx, by, w, h, cfg):
    """Image pixel -> plate mm: x toward M4 (your right), y toward M3 (back)."""
    du, dv = bx - w / 2.0, by - h / 2.0
    fu, fv = EDGE_VEC[cfg["front_edge"]]
    ru, rv = EDGE_VEC[cfg["right_edge"]]
    s = cfg["mm_per_px"]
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


def move_all(teensy, target, cap=None, can_stop=True):
    """Raise or lower all 4 arms together, slowly. Returns False if stopped with q or space."""
    while abs(target - teensy.above_rest) > 1e-6:
        step = RAISE_SPEED * 0.02
        d = target - teensy.above_rest
        teensy.all_to(teensy.above_rest + max(-step, min(step, d)))
        t0 = time.time()
        if cap is not None:
            gray = grab_gray(cap)
            if gray is not None:
                vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                put(vis, [f"{'RAISING' if d > 0 else 'LOWERING'}  {teensy.above_rest:.1f} deg above rest",
                          "(q or space = stop)" if can_stop else ""])
                cv2.imshow("bouncer", vis)
            if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord(' ')) and can_stop:
                return False
        for m in teensy.messages():
            if m.startswith("ERR"):
                raise RuntimeError(f"Teensy: {m}")
        time.sleep(max(0.0, 0.02 - (time.time() - t0)))
    return True


def raise_to_level(teensy, cap, cfg):
    """From resting on the towers up to cranks horizontal; you confirm, then that is zero."""
    teensy.set_zero(start=True)                       # resting = start position
    saved = cfg["rest_deg"]
    if saved:
        print(f"Raising the plate {saved:.1f} degrees...")
        if not move_all(teensy, saved, cap):
            return False
    print("Click the camera window. u / j = up / down 1 degree, Enter = cranks are horizontal, q = cancel.")
    while True:
        gray = grab_gray(cap)
        if gray is not None:
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            put(vis, ["ARE ALL 4 CRANKS HORIZONTAL?", "u = up 1 deg    j = down 1 deg",
                      "Enter = yes, they are horizontal    q = go back down",
                      f"{teensy.above_rest:.1f} deg above rest"])
            cv2.imshow("bouncer", vis)
        teensy.all_to(teensy.above_rest)              # keep talking so the Teensy knows we're here
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            return False
        if k in (ord('u'), ord('j')):
            goal = max(0.0, min(RAISE_MAX, teensy.above_rest + (1.0 if k == ord('u') else -1.0)))
            if not move_all(teensy, goal, cap):
                return False
        if k in (10, 13):
            if teensy.above_rest < 10.0:
                print("The plate has hardly been raised yet. Press u until the cranks are horizontal.")
                continue
            teensy.set_zero()
            teensy.up = True
            cfg["rest_deg"] = round(teensy.above_rest, 2)
            save_cfg(cfg)
            print(f"Zero set, {cfg['rest_deg']:.1f} degrees above rest (saved).")
            return True


def smooth_moves(teensy, cap, keyframes, hz=50, can_stop=True):
    """Move through (roll, pitch, lift, seconds) keyframes with smooth easing. q/space aborts."""
    cur = teensy.last_pose                      # start from wherever the plate is now
    for (r1, p1, l1, secs) in keyframes:
        n = max(1, int(secs * hz))
        r0, p0, l0 = cur
        for k in range(1, n + 1):
            t0 = time.time()
            u = 0.5 - 0.5 * math.cos(math.pi * k / n)          # ease in / ease out
            r, p, l = r0 + (r1 - r0) * u, p0 + (p1 - p0) * u, l0 + (l1 - l0) * u
            teensy.pose(r, p, l)
            gray = grab_gray(cap)
            if gray is not None:
                vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                put(vis, ["CALIBRATION WIGGLE  (q or space = stop)",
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
            circ = [(3 * math.sin(a), 3 * math.cos(a), 0, 0.15) for a in np.linspace(0, 2 * math.pi, 25)]
            wig += [(0, 3, 0, 0.8)] + circ + [(0, 0, 0, 1.0)]
            print("Wiggle: lift, back up, front up, right up, left up, a circle. Watch each arm.")
            if not smooth_moves(teensy, cap, wig):
                print("Wiggle stopped.")
                smooth_moves(teensy, cap, [(0, 0, 0, 1.0)])
                return

        if args.setup or not cfg["front_edge"]:
            if not camera_setup(cap, cfg):
                return

        # ---------------- balance loop ----------------
        cv2.createTrackbar("threshold", "bouncer", int(cfg["thresh"]), 255, lambda v: None)
        paused = False
        est = None                          # (x, y, vx, vy) mm, mm/s
        integ = [0.0, 0.0]
        tilt = [0.0, 0.0]                   # roll, pitch actually sent
        t_prev = time.time()
        fps_t, fps_n, fps = time.time(), 0, 0.0
        lost = 0
        while True:
            gray = grab_gray(cap)
            if gray is None:
                print("camera read failed"); break
            now = time.time(); dt = max(1e-3, min(0.05, now - t_prev)); t_prev = now
            h, w = gray.shape
            cfg["thresh"] = cv2.getTrackbarPos("threshold", "bouncer")
            ball, mask = find_ball(gray, cfg["thresh"], cfg["min_r"], cfg["dark"], cfg["max_r"])

            want = [0.0, 0.0]
            if ball and not paused:
                lost = 0
                x, y = ball_to_plate_mm(ball[0], ball[1], w, h, cfg)
                if est is None:
                    est = [x, y, 0.0, 0.0]
                else:                           # alpha-beta filter: smooth position, estimate speed
                    px, py = est[0] + est[2] * dt, est[1] + est[3] * dt
                    rx, ry = x - px, y - py
                    est = [px + 0.6 * rx, py + 0.6 * ry, est[2] + 0.3 * rx / dt, est[3] + 0.3 * ry / dt]
                g = cfg["gain"]
                for k, (p, v) in enumerate(((est[1], est[3]), (est[0], est[2]))):   # k=0 roll<-y, k=1 pitch<-x
                    integ[k] = max(-I_MAX, min(I_MAX, integ[k] + KI * g * p * dt))
                    want[k] = g * (KP * p + KD * v) + integ[k]       # raise the side the ball is on
            else:
                lost += 1
                if lost > 5:
                    est = None; integ = [0.0, 0.0]

            n = math.hypot(*want)
            if n > MAX_TILT:
                want = [want[0] * MAX_TILT / n, want[1] * MAX_TILT / n]
            step = MAX_TILT_RATE * dt
            for k in range(2):
                tilt[k] += max(-step, min(step, want[k] - tilt[k]))
            teensy.pose(tilt[0] + cfg["trim_roll"], tilt[1] + cfg["trim_pitch"])
            for m in teensy.messages():
                if m.startswith("ERR") or m.startswith("HOLD"):
                    print("Teensy:", m)

            fps_n += 1
            if now - fps_t >= 1.0:
                fps = fps_n / (now - fps_t); fps_t, fps_n = now, 0

            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.drawMarker(vis, (w // 2, h // 2), (90, 90, 90), cv2.MARKER_CROSS, 30, 1)
            draw_arm_labels(vis, cfg)
            if ball:
                cv2.circle(vis, (int(ball[0]), int(ball[1])), int(ball[2]), (0, 255, 0), 2)
            pos = f"ball x {est[0]:+.0f} y {est[1]:+.0f} mm" if est else "no ball"
            put(vis, [f"BALANCE{'  PAUSED' if paused else ''}  {fps:.0f} fps  gain {cfg['gain']:.2f}  "
                      f"{'dark' if cfg['dark'] else 'bright'} ball", pos,
                      f"tilt: back {tilt[0]:+.1f}  right {tilt[1]:+.1f}   trim {cfg['trim_roll']:+.1f} {cfg['trim_pitch']:+.1f}",
                      "M1 {:+.1f}  M2 {:+.1f}  M3 {:+.1f}  M4 {:+.1f}".format(*teensy.last)], y0=40)
            sm = cv2.resize(mask, (w // 4, h // 4))
            vis[h - h // 4:, w - w // 4:] = cv2.cvtColor(sm, cv2.COLOR_GRAY2BGR)
            cv2.imshow("bouncer", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'): break
            elif k == ord(' '): paused = not paused; integ = [0.0, 0.0]
            elif k in (ord('+'), ord('=')): cfg["gain"] = round(min(3.0, cfg["gain"] + 0.1), 2)
            elif k == ord('-'): cfg["gain"] = round(max(0.1, cfg["gain"] - 0.1), 2)
            elif k == ord('w'): cfg["trim_roll"] = round(cfg["trim_roll"] + 0.1, 2)
            elif k == ord('s'): cfg["trim_roll"] = round(cfg["trim_roll"] - 0.1, 2)
            elif k == ord('d'): cfg["trim_pitch"] = round(cfg["trim_pitch"] + 0.1, 2)
            elif k == ord('a'): cfg["trim_pitch"] = round(cfg["trim_pitch"] - 0.1, 2)
            elif k == ord('i'): cfg["dark"] = not cfg["dark"]
            elif k == ord('c'): save_cfg(cfg); print("Settings saved.")
            elif k == ord('r'):
                teensy.pose(cfg["trim_roll"], cfg["trim_pitch"])
                camera_setup(cap, cfg)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if teensy.up:
                smooth_moves(teensy, cap, [(0, 0, 0, 1.0)], can_stop=False)       # always finish level
            move_all(teensy, 0.0, cap, can_stop=False)        # then down onto the towers
            time.sleep(0.3)
        except Exception as e:
            print(f"Could not finish the way down ({e}). Hold the plate, then switch the 48 V off.")
        teensy.cmd("S")
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
