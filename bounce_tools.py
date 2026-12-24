#!/usr/bin/env python3
"""Ball Bouncer - groundwork for BOUNCING (Pi). Uses balance.py for the shared parts.

Three tools:

  python3 bounce_tools.py height
      Camera only, motors not used. Teaches the program how big the ball looks
      when it rests on the plate (press k), then shows the ball's HEIGHT in mm.
      Drop the ball and it predicts WHEN and WHERE it will land.

  python3 bounce_tools.py taps
      Motors only. The plate does gentle timed "hits" (up 4 mm in 80 ms, down in
      160 ms) once a second, so you can watch the timed moves work. No ball needed.

  python3 bounce_tools.py taps --lift 8 --up 60
      Stronger, faster taps (the Teensy refuses anything too fast).

How the height works: the camera looks up at the ball. The higher the ball, the
smaller it looks. Distance from the lens = (distance when resting) x (radius when
resting) / (radius now). Height above the plate = that distance - resting distance.
"""
import argparse, math, sys, time
from collections import deque
import cv2
import numpy as np
import balance as B

G = 9810.0                   # gravity, mm/s^2
CAM_TO_BALL_REST = 117.0     # mm, lens to ball centre with the ball resting on the level plate
                             # (stock 70 deg lens: plate surface ~97 mm from the lens + 20 mm ball radius)


# ---------------- Teensy with timed moves ----------------
class TimedTeensy(B.Teensy):
    def timed(self, ms, roll, pitch, lift=0.0):
        """Queue 'be at this plate pose in exactly ms milliseconds'."""
        a = B.plate_to_motors(roll, pitch, lift)
        if not B.pose_ok(a):
            return False
        self.last, self.last_pose = a, (roll, pitch, lift)
        self.cmd(f"T {ms:.1f} " + " ".join(f"{v:.3f}" for v in a))
        return True

    def hit(self, lift, up_ms, down_ms, roll=0.0, pitch=0.0):
        """One hit: rise 'lift' mm in up_ms, come back down in down_ms.
        The plate moves fastest halfway through the rise: up_ms/2 after sending."""
        ok = self.timed(up_ms, roll, pitch, lift)
        return ok and self.timed(down_ms, roll, pitch, 0.0)


# ---------------- ball in 3D ----------------
class Ball3D:
    """Pixel position + apparent size -> x, y, height (mm) relative to the plate centre."""
    def __init__(self, cfg):
        self.cfg = cfg

    def ready(self):
        return bool(self.cfg.get("r_rest_px"))

    def teach_rest(self, radius_px):
        self.cfg["r_rest_px"] = float(radius_px)
        B.save_cfg(self.cfg)

    def locate(self, bx, by, r, w, h):
        dist = CAM_TO_BALL_REST * self.cfg["r_rest_px"] / max(r, 1e-3)
        scale = dist / CAM_TO_BALL_REST                   # further away = more mm per pixel
        x, y = B.ball_to_plate_mm(bx, by, w, h, self.cfg)
        return x * scale, y * scale, dist - CAM_TO_BALL_REST


class LandingPredictor:
    """Fits a falling-ball curve to recent heights and predicts landing time and place."""
    def __init__(self, keep=12):
        self.pts = deque(maxlen=keep)

    def add(self, t, x, y, z):
        if self.pts and z < 3.0:          # back on the plate: start a new flight
            self.pts.clear()
        if z >= 3.0:
            self.pts.append((t, x, y, z))

    def predict(self):
        """Returns (seconds until landing, x, y, current upward speed mm/s) or None."""
        if len(self.pts) < 5:
            return None
        t0 = self.pts[-1][0]
        T = np.array([p[0] - t0 for p in self.pts])
        Z = np.array([p[3] for p in self.pts]) + 0.5 * G * T * T     # remove gravity: z + g t^2/2 = z0 + v t
        A = np.vstack([np.ones_like(T), T]).T
        (z0, v), *_ = np.linalg.lstsq(A, Z, rcond=None)
        # solve z0 + v t - g t^2 / 2 = 0 for the next landing
        disc = v * v + 2 * G * z0
        if disc < 0:
            return None
        t_land = (v + math.sqrt(disc)) / G
        X = np.array([p[1] for p in self.pts]); Y = np.array([p[2] for p in self.pts])
        (x0, vx), *_ = np.linalg.lstsq(A, X, rcond=None)
        (y0, vy), *_ = np.linalg.lstsq(A, Y, rcond=None)
        return t_land, x0 + vx * t_land, y0 + vy * t_land, v


# ---------------- tools ----------------
def tool_height(args):
    cfg = B.load_cfg()
    if not cfg["front_edge"]:
        sys.exit("Run balance.py once first (it does the camera setup).")
    cap = B.open_camera(args.cam, args.w, args.h, cfg["exposure"])
    cv2.namedWindow("bouncer")
    cv2.createTrackbar("ball darkness %", "bouncer", int(cfg["dark_pct"]), 100, lambda v: None)
    ball3d, pred = Ball3D(cfg), LandingPredictor()
    last_pred = None
    while True:
        gray = B.grab_gray(cap)
        if gray is None:
            break
        now = time.time(); h, w = gray.shape
        cfg["dark_pct"] = max(40, min(97, cv2.getTrackbarPos("ball darkness %", "bouncer")))
        ball, mask = B.find_ball(gray, B.ball_threshold(gray, cfg), cfg["min_r"], cfg["dark"], cfg["max_r"])
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        B.draw_arm_labels(vis, cfg)
        lines = ["HEIGHT TEST (motors not used)",
                 "Put the ball in the MIDDLE of the plate, resting, and press k" if not ball3d.ready()
                 else "k = re-teach resting size   q = quit"]
        if ball:
            cv2.circle(vis, (int(ball[0]), int(ball[1])), int(ball[2]), (0, 255, 0), 2)
            lines.append(f"ball radius {ball[2]:.1f} px")
            if ball3d.ready():
                x, y, z = ball3d.locate(ball[0], ball[1], ball[2], w, h)
                pred.add(now, x, y, z)
                lines.append(f"x {x:+.0f}  y {y:+.0f}  height {z:+.0f} mm")
                p = pred.predict()
                if p:
                    last_pred = (now + p[0], p[1], p[2])
                    lines.append(f"lands in {p[0]*1000:.0f} ms at x {p[1]:+.0f} y {p[2]:+.0f}   (speed up {p[3]:+.0f} mm/s)")
        if last_pred and now < last_pred[0] + 1.0:
            lines.append(f"last prediction: x {last_pred[1]:+.0f} y {last_pred[2]:+.0f}")
        B.put(vis, lines, y0=40)
        sm = cv2.resize(mask, (w // 4, h // 4))
        vis[h - h // 4:, w - w // 4:] = cv2.cvtColor(sm, cv2.COLOR_GRAY2BGR)
        cv2.imshow("bouncer", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord('k') and ball:
            ball3d.teach_rest(ball[2]); print(f"Resting radius saved: {ball[2]:.1f} px")
    B.save_cfg(cfg)
    cap.release(); cv2.destroyAllWindows()


def tool_taps(args):
    cfg = B.load_cfg()
    rest = cfg["down_deg"]
    if not rest and not args.dry:
        sys.exit("Run range_finder.py once first (it measures how far to raise the plate).")
    B.MOTOR_MAX = cfg["motor_max"] or B.MOTOR_MAX
    print("\nSTART POSITION CHECK: plate resting on the motor towers, nothing on it, 48 V ON.")
    input("Press Enter when ready (Ctrl+C to stop at any time) ")
    t = TimedTeensy(args.port, args.dry)
    try:
        t.home(rest or 0.0)
        B.move_all(t, rest or 0.0)
        t.set_zero()
        if input("Are all 4 cranks horizontal? Type y to start tapping: ").strip().lower() != "y":
            raise KeyboardInterrupt
    except (KeyboardInterrupt, EOFError):
        print("Going back down.")
        B.move_all(t, 0.0); time.sleep(0.3); t.cmd("S")
        return
    print(f"Tapping: up {args.lift} mm in {args.up} ms, down in {args.down} ms, every {args.every} s. Ctrl+C to stop.")
    try:
        n = 0
        while True:
            t0 = time.time()
            if not t.hit(args.lift, args.up, args.down):
                sys.exit("That tap goes past the motor limits. Use a smaller --lift.")
            n += 1
            time.sleep(0.05)
            for m in t.messages():
                if m.startswith("ERR"):
                    print("Teensy refused it:", m, "(too fast? use a bigger --up / --down)")
                    raise KeyboardInterrupt
            print(f"tap {n}")
            time.sleep(max(0.0, args.every - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        t.cmd("X"); time.sleep(0.1)
        t.timed(500, 0, 0, 0)          # settle back to level
        time.sleep(0.6)
        B.move_all(t, 0.0)             # down onto the towers
        time.sleep(0.3); t.cmd("S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tool", choices=["height", "taps"])
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--h", type=int, default=480)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--lift", type=float, default=4.0, help="tap height, mm")
    ap.add_argument("--up", type=float, default=80.0, help="rise time, ms")
    ap.add_argument("--down", type=float, default=160.0, help="fall time, ms")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between taps")
    args = ap.parse_args()
    tool_height(args) if args.tool == "height" else tool_taps(args)


if __name__ == "__main__":
    main()
