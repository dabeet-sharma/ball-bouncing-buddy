#!/usr/bin/env python3
"""Ball Bouncer - seeing the ball in 3D and the physics of a bounce (used by buddy.py; no motors in here).

From the size of the ball the camera knows its height. In the air only gravity and a little drag act, so a few
pictures are enough to know when and where it lands. The hit is a cosine move that is fastest exactly at contact.
"""
import math
from collections import deque
import cv2
import numpy as np
import balance as B

G = 9810.0                   # mm/s^2
BASE_LIFT = 18.0             # mm above level: where the plate waits
UP_MS, DOWN_MS = 80.0, 110.0 # the hit: up, and back down
CAM_LATENCY = 0.025          # s from the picture being taken to having it here
SEND_LATENCY = -0.004        # s, start of the hit (measured 24 Dec: contact came 8 ms after the fastest moment)
HEIGHT_SCALE = 1.055         # heights looked this much too big (gravity measured 10350 instead of 9810, 218 flights)
DRAG = 0.131e-3              # air drag on a 40 mm, 2.7 g ball: slows it by DRAG * speed^2 (1/mm)
TILT_MAX = 4.0               # degrees, to steer the ball
TILT_TOTAL = 6.0             # degrees, steering and correcting a crooked plate together
BOUNCINESS = 0.79            # speed out / speed in on a still plate (first guess, then measured)
# Steering. 315 hits (24 Dec) show that sideways speed mostly dies or even turns round in a bounce, and that a tilt
# acts at only a third. The old gains (1.3 and 1.1) over-corrected: the ball zig-zagged. These stay calm for every
# behaviour that fits the logs, not only the most likely one.
GRIP = 0.10                  # sideways speed that survives a bounce
TILT_WORKS = 0.35            # part of the asked tilt that really acts on the ball
STEER_SPEED, STEER_POS = 0.6, 1.8   # tilt per sideways speed, and per distance from the middle / flight time (2.1 zig-zagged a little)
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

    def spot(self, x, y, dist, shape):
        """Where a ball at this place is in the picture: the reverse of look(). -> cx, cy, radius (px)"""
        seen = max(60.0, dist * HEIGHT_SCALE)
        px, py = B.plate_mm_to_px(x, y, shape[1], shape[0], self.cfg, seen - B.CAM_TO_BALL)
        return np.array([px, py, self.f20 / math.sqrt(seen * seen - 400.0)], float)

    @staticmethod
    def fits(b, near):
        """Can this be the ball, if physics expects it at 'near'? Generous: only the impossible is refused."""
        return 0.6 < b[2] / near[2] < 1.65 and math.hypot(b[0] - near[0], b[1] - near[1]) < 60 + 1.5 * near[2]

    def look(self, gray, guess=None):
        """guess: (x, y, distance) where physics says the ball must be now, if that is known."""
        cfg = self.cfg
        near = self.spot(*guess, gray.shape) if guess else None
        _, mask = B.find_ball(gray, B.ball_threshold(gray, cfg), cfg["min_r"], cfg["dark"], cfg["max_r"])
        b = None
        if self.last is not None:
            g = self.last + self.move * (self.misses + 1)
            b = fit_circle(gray, mask, g[0], g[1], g[2], 0.16 * g[2] + 2)
            if b is None and self.move.any():
                b = fit_circle(gray, mask, *self.last, 0.16 * self.last[2] + 2)
        if near is not None:
            if b and not self.fits(b, near):                        # that is something else
                b = None
            if b is None:
                for f in (1.0, 0.82, 1.22):
                    b = fit_circle(gray, mask, near[0], near[1], f * near[2], 0.2 * near[2] + 3)
                    if b and self.fits(b, near) and b[3] > 0.55 and mask[int(np.clip(b[1], 0, 479)), int(np.clip(b[0], 0, 639))]:
                        self.last, self.move, self.misses = np.array(b[:3]), np.zeros(3), 0
                        break
                    b = None
        if b is None:
            self.misses += 1
            if self.last is None or self.misses > 6:                # everywhere: slow, so not in every picture if there is a guess
                b = search(gray, mask) if near is None or self.misses % 4 == 3 else None
                if b and near is not None and not self.fits(b, near):
                    b = None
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


def where(curve, t):
    """Where the ball is at time t on this curve. -> x, y, z"""
    t0, z, vz, x, vx, y, vy = curve[:7]
    d = t - t0
    return x + vx * d, y + vy * d, z + vz * d - G * d * d / 2


def landing(curve, z):
    """When (absolute time) and where the ball comes down to height z. -> t, x, y, speed in, vx, vy"""
    t0, z0, vz, x, vx, y, vy, _ = curve
    q = vz * vz + 2 * G * (z0 - z)
    if q < 0:
        return None
    dt = (vz + math.sqrt(q)) / G
    return t0 + dt, x + vx * dt, y + vy * dt, math.sqrt(q), vx, vy


def speed_in(air):
    """Speed (mm/s) at which the ball lands after 'air' seconds in the air. High up the ball is small in the picture, so
    its measured speed is 100 to 300 mm/s off; the time between two contacts is good to a few ms (1823 hits, 24 Dec)."""
    return G * air / 2 * (1 - 0.08 * air * air)             # the last part is the drag


def speed_out(air):
    """Speed (mm/s) at which it left the plate, to stay in the air this long."""
    return G * air / 2 * (1 + 0.08 * air * air)


def speed_for(height):
    """Speed (mm/s) at which the ball must leave to rise 'height' mm through the air."""
    return math.sqrt(G / DRAG * (math.exp(2 * DRAG * height) - 1.0))


def plan_hit(land, height, bounce, level, extra, top_speed):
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
    steer = [(STEER_SPEED * v + STEER_POS * p / t_up) / push for p, v in ((y, vy), (x, vx))]
    n = math.hypot(*steer)
    k = min(1.0, lim / n) if n > 0 else 1.0
    tilt = [math.degrees(s * k) - o for s, o in zip(steer, level)]    # a crooked plate must not use up the steering
    n = math.hypot(*tilt)
    k = min(1.0, TILT_TOTAL / n) if n > 0 else 1.0
    return v_plate, stroke, tilt[0] * k, tilt[1] * k
