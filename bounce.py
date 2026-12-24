#!/usr/bin/env python3
"""Ball Bouncer - BOUNCE program (Pi).

  1. Raises the plate, you confirm horizontal (same as balance.py).
  2. A few gentle test taps without the ball.
  3. Put the ball on the plate: it balances it for a moment to learn how big the ball looks at rest.
  4. Pick the ball up, hold it 15-20 cm above the MIDDLE with two fingertips from the side, wait for
     "LET GO", and drop it. The plate meets it on the way up and tilts to send it back to the middle.

Run:  python3 bounce.py               one hit, then the plate stays flat (first tries)
      python3 bounce.py --hits 5      keep it going for 5 hits    (--hits 0 = until it's lost)
      python3 bounce.py --height 150  how high it should bounce, mm (default 120)
Keys: q = quit (plate goes down)      space = start again from step 3

How it works: from the size of the ball the camera knows its height. In the air only gravity acts, so a
few pictures are enough to know when and where it lands. The hit is a cosine move that is fastest
exactly at the moment of contact.
"""
import argparse, math, os, sys, time
from collections import deque
import cv2
import numpy as np
import balance as B
import control as C
from bounce_tools import TimedTeensy

G = 9810.0                   # mm/s^2
BASE_LIFT = 18.0             # mm above level: where the plate waits
UP_MS, DOWN_MS = 80.0, 110.0 # the hit: up, and back down
CAM_LATENCY = 0.025          # s from the picture being taken to having it here
SEND_LATENCY = -0.004        # s, start of the hit (measured 24 Dec: contact came 8 ms after the fastest moment)
PLATE_SPEED_MAX = 250.0      # mm/s at contact
HEIGHT_SCALE = 1.055         # heights looked this much too big (gravity measured 10350 instead of 9810, 218 flights)
DRAG = 0.131e-3              # air drag on a 40 mm, 2.7 g ball: slows it by DRAG * speed^2 (1/mm)
TILT_MAX = 4.0               # degrees, to steer the ball
BOUNCINESS = 0.79            # speed out / speed in on a still plate (first guess, then measured)
# Steering. 315 hits (24 Dec) show that sideways speed mostly dies or even turns round in a bounce, and that a tilt
# acts at only a third. The old gains (1.3 and 1.1) over-corrected: the ball zig-zagged. These stay calm for every
# behaviour that fits the logs, not only the most likely one.
GRIP = 0.10                  # sideways speed that survives a bounce
TILT_WORKS = 0.35            # part of the asked tilt that really acts on the ball
STEER_SPEED, STEER_POS = 0.6, 2.1   # tilt per sideways speed, and per distance from the middle / flight time
LEARN_LEVEL = 0.06           # how fast the true level is learned from the bounces
LEAN_X, LEAN_Y = -0.0105, -0.0264   # the camera leans: mm sideways per mm of height (measured from 27 flights)


# ---------------- seeing the ball in 3D ----------------
def fit_circle(gray, mask, cx, cy, r, reach):
    """Like balance.fit_ball, but the size is unknown too. -> (cx, cy, radius, part of the outline seen)"""
    c = np.array([cx, cy, r], float)
    for band in (reach, 0.6 * reach, max(2.0, 0.04 * r)):
        pts = B.ring_edges(gray, c[0], c[1], c[2], band)
        if len(pts) < 45:
            return None
        for _ in range(6):
            v = pts - c[:2]
            d = np.hypot(v[:, 0], v[:, 1]) + 1e-6
            miss = d - c[2]
            wt = np.minimum(1.0, max(0.7, 0.2 * band) / (np.abs(miss) + 1e-6))
            a = np.column_stack([v / d[:, None], np.ones(len(d))])
            step = np.linalg.solve((a * wt[:, None]).T @ a + 1e-3 * np.eye(3), (a * wt[:, None]).T @ miss)
            c += step
            if np.abs(step).max() < 0.02:
                break
        if not 10 < c[2] < 200:
            return None
    v = pts - c[:2]
    d = np.hypot(v[:, 0], v[:, 1])
    on = v[np.abs(d - c[2]) < max(1.2, 0.025 * c[2])]
    if len(on) < 45:
        return None
    ang = ((np.arctan2(on[:, 1], on[:, 0]) + math.pi) / (2 * math.pi) * 36).astype(int) % 36
    seen = len(np.unique(ang)) / 36.0
    h, w = gray.shape
    x, y = int(np.clip(c[0], 0, w - 1)), int(np.clip(c[1], 0, h - 1))
    if seen < 0.45 or mask[y, x] == 0 and seen < 0.7:
        return None
    return float(c[0]), float(c[1]), float(c[2]), seen


def search(gray, mask):
    """No idea where it is: round things of ball size, the best one that is dark inside."""
    small = cv2.GaussianBlur(cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (5, 5), 0)
    found = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, 1.5, 20, param1=40, param2=22, minRadius=12, maxRadius=62)
    best = None
    if found is not None:
        for x, y, r in found[0][:6]:
            b = fit_circle(gray, mask, 2 * x, 2 * y, 2 * r, 0.12 * 2 * r + 3)
            if b and b[3] > 0.55 and mask[int(np.clip(b[1], 0, 479)), int(np.clip(b[0], 0, 639))] and (best is None or b[3] > best[3]):
                best = b
    return best


class Eye:
    """Follows the ball in the picture, whatever its size, and turns it into x, y, distance (mm)."""
    def __init__(self, cfg):
        self.cfg, self.last, self.move, self.misses = cfg, None, np.zeros(3), 0
        self.f20 = B.CAM_TO_BALL / cfg["mm_per_px"] * 20.0          # focal length (px) x ball radius (mm)

    def look(self, gray):
        cfg = self.cfg
        _, mask = B.find_ball(gray, B.ball_threshold(gray, cfg), cfg["min_r"], cfg["dark"], cfg["max_r"])
        b = None
        if self.last is not None:
            g = self.last + self.move * (self.misses + 1)
            b = fit_circle(gray, mask, g[0], g[1], g[2], 0.16 * g[2] + 2)
            if b is None and self.move.any():
                b = fit_circle(gray, mask, *self.last, 0.16 * self.last[2] + 2)
        if b is None:
            self.misses += 1
            if self.last is None or self.misses > 6:
                b = search(gray, mask)
                if b is None:
                    self.last = None
                self.move = np.zeros(3)
        if b is None:
            return None
        now = np.array(b[:3])
        if self.last is not None and np.abs(now - self.last).max() < 60:
            self.move = 0.5 * self.move + 0.5 * (now - self.last) / (self.misses + 1)
        self.last, self.misses = now, 0
        seen = math.sqrt((self.f20 / b[2]) ** 2 + 400.0)            # distance as calibrated for x and y
        dist = seen / HEIGHT_SCALE
        h, w = gray.shape
        x, y = B.ball_to_plate_mm(b[0], b[1], w, h, cfg, seen - B.CAM_TO_BALL)
        return x, y, dist, b


# ---------------- physics in the air ----------------
class Flight:
    """The last few sightings of a flying ball -> its curve. Height z is above the waiting plate."""
    def __init__(self):
        self.p = deque(maxlen=16)

    def add(self, t, x, y, z):
        self.p.append((t, x, y, z))

    def clear(self):
        self.p.clear()

    def curve(self, n=16):
        """-> (t0, z, vz, x, vx, y, vy, typical miss in mm) at the newest sighting, or None."""
        p = np.array(list(self.p)[-n:])
        if len(p) < 5 or p[-1, 0] - p[0, 0] < 0.025:
            return None
        t0 = p[-1, 0]
        t = p[:, 0] - t0
        a = np.column_stack([np.ones_like(t), t])
        v = (p[-1, 3] - p[0, 3]) / (t[-1] - t[0])
        g = G + DRAG * v * abs(v)                             # air drag: slows it on the way up and on the way down
        rhs = np.column_stack([p[:, 3] + g * t * t / 2, p[:, 1], p[:, 2]])
        s, *_ = np.linalg.lstsq(a, rhs, rcond=None)
        miss = float(np.sqrt(np.mean((a @ s[:, 0] - rhs[:, 0]) ** 2)))
        return t0, s[0, 0], s[1, 0], s[0, 1], s[1, 1], s[0, 2], s[1, 2], miss

    def pull(self, n=8):
        """Measured downward acceleration: tells falling (about G) from being held or carried."""
        p = np.array(list(self.p)[-n:])
        if len(p) < n:
            return 0.0
        return -2.0 * float(np.polyfit(p[:, 0] - p[-1, 0], p[:, 3], 2)[0])


def landing(curve, z):
    """When (absolute time) and where the ball comes down to height z. -> t, x, y, speed in, vx, vy"""
    t0, z0, vz, x, vx, y, vy, _ = curve
    q = vz * vz + 2 * G * (z0 - z)
    if q < 0:
        return None
    dt = (vz + math.sqrt(q)) / G
    return t0 + dt, x + vx * dt, y + vy * dt, math.sqrt(q), vx, vy


def speed_for(height):
    """Speed (mm/s) at which the ball must leave to rise 'height' mm through the air."""
    return math.sqrt(G / DRAG * (math.exp(2 * DRAG * height) - 1.0))


def plan_hit(land, height, bounce, level=(0.0, 0.0), extra=0.0, top_speed=PLATE_SPEED_MAX):
    """extra: plate speed added because earlier bounces came out too low (mm/s, learned).
    level: how far the plate is off true level (roll, pitch in degrees), learned from earlier bounces.
    -> plate speed at contact, stroke, roll, pitch to send the ball 'height' mm up and back to the middle."""
    _, x, y, v_in, vx, vy = land
    v_out = speed_for(height)
    v_plate = max(20.0, min(top_speed, (v_out - bounce * v_in) / (1 + bounce) + extra))
    stroke = 2 * v_plate * UP_MS * 1e-3 / math.pi
    t_up = 2 * (bounce * v_in + (1 + bounce) * v_plate) / G
    push = (1 + bounce) * (v_in + v_plate)
    lim = math.radians(TILT_MAX)
    tilt = [(STEER_SPEED * v + STEER_POS * p / t_up) / push - math.radians(o)
            for p, v, o in ((y, vy, level[0]), (x, vx, level[1]))]
    n = math.hypot(*tilt)
    k = min(1.0, lim / n) if n > 0 else 1.0
    return v_plate, stroke, math.degrees(tilt[0] * k), math.degrees(tilt[1] * k)


# ---------------- the program ----------------
def open_log():
    d = os.path.join(B.HERE, "logs")
    os.makedirs(d, exist_ok=True)
    for old in sorted(f for f in os.listdir(d) if f.startswith("bounce_"))[:-19]:
        os.remove(os.path.join(d, old))
    f = open(os.path.join(d, time.strftime("bounce_%Y%m%d_%H%M%S.csv")), "w")
    f.write("time,x,y,z,radius,visible,phase,roll,pitch,note\n")
    return f


def test_taps(t, cap):
    print("Test taps (no ball): the plate should jump up and settle, without clicks or grinding.")
    for stroke in (4.0, 8.0, 12.0):
        t.timed(UP_MS, 0, 0, BASE_LIFT + stroke)
        t.timed(DOWN_MS, 0, 0, BASE_LIFT)
        end = time.time() + 0.9
        while time.time() < end:
            B.show(cap, [f"TEST TAP {stroke:.0f} mm   (q = stop)"])
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                return False
            B.check_errors(t)
    return True


def run(t, cap, cfg, args, log):
    eye, ctl, path, fly = Eye(cfg), C.Controller(), C.ShapePath(), Flight()
    phase, rest, sizes = "REST", None, []
    tilt, t_prev = [0.0, 0.0], time.time()
    hits, busy_until, contact, bounce, planned, count = 0, 0.0, None, BOUNCINESS, None, 0
    steady_since, note, msg = None, "", ""
    level, dropped = list(cfg.get("bounce_level", (-0.39, -0.23))), 0.0
    extra = float(cfg.get("bounce_extra", 0.0))
    while True:
        gray = B.grab_gray(cap)
        if gray is None:
            print("camera read failed"); return
        now = time.time(); dt = max(1e-3, min(0.05, now - t_prev)); t_prev = now
        t_img = now - CAM_LATENCY
        ball = eye.look(gray)
        z = ball[2] - rest if ball and rest else None
        if z is not None:                                     # straighten out the camera's lean
            ball = (ball[0] - LEAN_X * z, ball[1] - LEAN_Y * z, ball[2], ball[3])
        pose, note = (0.0, 0.0), ""

        if phase == "REST":                                   # balance it and learn its size at rest
            seen = ball[:2] if ball and ball[2] < B.CAM_TO_BALL + BASE_LIFT + 25 else None
            if ctl.advance(dt, seen):
                want = ctl.tilt(dt, cfg["gain"], path)
                n = math.hypot(*want); k = min(1.0, TILT_MAX / n) if n else 1.0
                step = B.MAX_TILT_RATE * dt
                tilt = [a + max(-step, min(step, k * w - a)) for a, w in zip(tilt, want)]
                e = ctl.est
                sizes = sizes + [ball[2]] if ball and math.hypot(e[0], e[1]) < 15 and math.hypot(e[2], e[3]) < 40 else []
                if len(sizes) >= 100 and np.std(sizes[-100:]) < 1.5:
                    rest = float(np.median(sizes[-100:]))
                    eye.last, phase, steady_since = None, "HAND", None
                    fly.clear()
                    note = f"rest {rest:.1f}"
                    print(f"Ball at rest measured ({rest:.0f} mm from the camera). Now pick it up.")
            else:
                tilt, sizes = [0.0, 0.0], []
            ctl.applied(*tilt, dt)
            pose = tuple(tilt)
            msg = "PUT THE BALL ON THE PLATE, near the middle"

        elif phase == "HAND":                                 # held up, waiting for the drop
            msg = "HOLD THE BALL 15-20 cm ABOVE THE MIDDLE, fingertips from the side"
            if ball:
                fly.add(t_img, ball[0], ball[1], z)
                c = fly.curve(8)
                if z > 90 and math.hypot(ball[0], ball[1]) < 45:
                    steady_since = steady_since or now
                    if now - steady_since > 0.4:
                        msg = f"LET GO!   (height {z / 10:.0f} cm)"
                elif z < 60 or math.hypot(ball[0], ball[1]) > 70:
                    steady_since = None
                if c and steady_since and c[2] < -250 and z > 60 and 0.6 * G < fly.pull(7) < 1.5 * G:
                    phase, hits, contact, planned, note, dropped = "AIR", 0, None, None, "drop", now
                    while len(fly.p) > 7:
                        fly.p.popleft()

        elif phase == "AIR":
            msg = f"IN THE AIR   hit {hits}" + (f" of {args.hits}" if args.hits else "")
            if ball and (contact is None or t_img > contact + 0.015):
                fly.add(t_img, ball[0], ball[1], z)
            c = fly.curve()
            if c and c[7] < 8.0:
                if contact and planned and len(fly.p) >= 8:   # how well did the last hit go?
                    v0 = c[2] + G * (c[0] - contact)
                    top = c[1] + c[2] ** 2 / (2 * G) if c[2] > 0 else 0.0
                    got = (v0 - planned[0]) / (planned[1] + planned[0])
                    print(f"  hit {hits}: ball came in at {planned[1] / 1000:.2f} m/s, left at {v0 / 1000:.2f} m/s, "
                          f"will rise to {top:.0f} mm")
                    if 0.5 < got < 1.0:
                        bounce += 0.4 * (got - bounce)
                    want = speed_for(args.height)
                    if 20.0 < planned[0] < PLATE_SPEED_MAX:             # too low or too high? punch harder or softer
                        extra = max(-60.0, min(90.0, extra + 0.25 * max(-150.0, min(150.0, want - v0)) / (1 + bounce)))
                        cfg["bounce_extra"] = round(extra, 1)
                    push = (1 + bounce) * (planned[1] + planned[0])     # and how did it steer?
                    for k, (v_in, v_now, asked) in enumerate(((planned[3], c[6], planned[4]), (planned[2], c[4], planned[5]))):
                        off = math.degrees((GRIP * v_in - v_now) / push) - TILT_WORKS * asked
                        level[k] += LEARN_LEVEL * (max(-3.0, min(3.0, off / TILT_WORKS)) - level[k])
                    cfg["bounce_level"] = [round(v, 3) for v in level]
                    note, planned = f"out {v0:.0f} e {got:.2f} level {level[0]:+.2f} {level[1]:+.2f}", None
                land = landing(c, 0.0)
                more = args.hits == 0 or hits < args.hits
                if land and more and now > busy_until:
                    v_plate, stroke, roll, pitch = plan_hit(land, args.height, bounce, level, extra)
                    land = landing(c, stroke / 2) or land     # contact happens halfway up the stroke
                    go = land[0] - UP_MS / 2000.0 - SEND_LATENCY
                    pose = (roll, pitch)
                    if math.hypot(land[1], land[2]) > 75:
                        pose = (0.0, 0.0)
                    elif now >= go - 0.004 and now < go + 0.030:
                        time.sleep(max(0.0, go - time.time()))
                        t.timed(UP_MS, roll, pitch, BASE_LIFT + stroke)
                        t.timed(DOWN_MS, 0, 0, BASE_LIFT)
                        busy_until = go + (UP_MS + DOWN_MS) / 1000.0 + 0.01
                        hits += 1; count += 1
                        contact, planned = land[0], (v_plate, land[3], land[4], land[5], roll, pitch)
                        fly.clear()                           # after contact it is a new flight
                        note = f"hit x {land[1]:.0f} y {land[2]:.0f} vin {land[3]:.0f} vplate {v_plate:.0f}"
                        print(f"HIT {hits}: landing at x {land[1]:+.0f} y {land[2]:+.0f} mm, plate {v_plate:.0f} mm/s, "
                              f"tilt back {roll:+.1f} right {pitch:+.1f}")
            if hits == 0 and now - dropped > 0.45:            # that wasn't a drop, you just moved it
                phase, steady_since, note = "HAND", None, "not a drop"
                fly.clear()
                continue
            newest = fly.p[-1][0] if fly.p else (contact or now)
            if now - max(newest, contact or 0.0) > 0.6 or (ball and len(fly.p) > 8 and now > busy_until + 0.4 and z < 12
                                                          and (args.hits and hits >= args.hits)):
                print(f"Finished: {hits} hit{'s' if hits != 1 else ''}. Pick the ball up for another go, or press q.")
                phase, steady_since, note = "HAND", None, "end"
                fly.clear(); eye.last = None

        if now > busy_until:
            t.pose(pose[0], pose[1], BASE_LIFT)
        for m in t.messages():
            if m.startswith("ERR"):
                print("Teensy:", m); note += " " + m
        b = ball[3] if ball else None
        log.write(f"{now:.4f}," + (f"{ball[0]:.2f},{ball[1]:.2f},{z if z is None else round(z, 2)},{b[2]:.2f},{b[3]:.2f}" if ball else ",,,,")
                  + f",{phase},{pose[0]:.2f},{pose[1]:.2f},{note}\n")

        count_draw = int(now * 30) != int((now - dt) * 30)
        if count_draw:
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if b:
                cv2.circle(vis, (int(b[0]), int(b[1])), int(b[2]), (0, 255, 0), 2)
            B.put(vis, ["BOUNCE   (q = quit, space = start again)", msg,
                        f"height {z / 10:.1f} cm" if z is not None else ("ball seen" if ball else "no ball")])
            cv2.imshow("bouncer", vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                return
            if k == ord(' ') and now > busy_until:
                phase, rest, sizes = "REST", None, []
                ctl.reset(); fly.clear(); eye.last = None; tilt = [0.0, 0.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--hits", type=int, default=1, help="hits per drop, 0 = no limit")
    ap.add_argument("--height", type=float, default=120.0, help="bounce height, mm")
    ap.add_argument("--notaps", action="store_true")
    args = ap.parse_args()
    args.height = max(80.0, min(200.0, args.height))
    cfg = B.load_cfg()
    if not cfg["front_edge"]:
        sys.exit("Run balance.py once first (camera setup).")
    B.MOTOR_MAX = cfg["motor_max"] or B.MOTOR_MAX
    if not all(B.pose_ok(B.plate_to_motors(TILT_MAX * math.sin(a), TILT_MAX * math.cos(a), BASE_LIFT + 13))
               for a in np.linspace(0, 6.3, 24)):
        sys.exit("Not enough range for bouncing. Run range_finder.py first.")
    print(__doc__)
    print("START: plate resting on the towers, NO ball, 48 V ON.")
    input("Press Enter when ready (Ctrl+C to cancel) ")
    t = TimedTeensy(args.port, False)
    cap = B.open_camera(args.cam, 640, 480, cfg["exposure"])
    cv2.namedWindow("bouncer")
    log = open_log()
    try:
        if B.raise_to_level(t, cap, cfg):
            if t.suspect:
                print("Not bouncing until the way up and down agree. Run range_finder.py again.")
            elif (B.smooth_moves(t, cap, [(0, 0, BASE_LIFT, 1.5)], title="GOING UP")
                  and (args.notaps or test_taps(t, cap))):
                run(t, cap, cfg, args, log)
    except KeyboardInterrupt:
        pass
    finally:
        log.close()
        B.save_cfg(cfg)                      # remembers the learned level
        t.cmd("X"); time.sleep(0.05)
        B.finish(t, cap, cfg)


if __name__ == "__main__":
    main()
