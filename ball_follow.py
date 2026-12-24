#!/usr/bin/env python3
"""Ball Bouncer - Pi program: camera -> ball position -> plate tilt -> 4 motor angles -> Teensy.

Run:  python3 ball_follow.py                 (camera 0, Teensy on /dev/ttyACM0)
      python3 ball_follow.py --cam 1         (other camera number)
      python3 ball_follow.py --dry           (no Teensy: just shows what it would send)
      python3 ball_follow.py --nogui         (no window, e.g. over SSH)
      python3 ball_follow.py --bright        (look for a BRIGHT ball instead of a dark one)

Default: the ball is DARKER than what's behind it (coloured ball against a white ceiling).

Keys in the window:
  q  quit (plate goes back to level)      space  pause / resume (pause = level)
  m  switch mode: FOLLOW (bench test: plate tilts toward the ball)
                  BALANCE (tilts to roll the ball back to the middle)
  x / y / s   flip camera left-right / up-down / swap axes (to match the arms)
  + / -       more / less tilt per unit of ball offset
  i           switch between dark-ball and bright-ball detection

Before powering on: cranks horizontal (or no cranks fitted). That is 0 degrees.
"""
import argparse, math, sys, time
import cv2
import numpy as np

# ---------------- machine geometry (mm) - matches the Fusion model ----------------
L1, L2 = 70.0, 65.0          # crank, link
RM, ZM = 55.0, 80.0          # crank pivot: radius from centre, height
RJ, ZJ = 110.0, 143.25       # plate joint: radius, height at level
# arm directions seen from above, x = toward M4 (right), y = toward M3 (back)
ARMS = {"M1 front": -90.0, "M2 left": 180.0, "M3 back": 90.0, "M4 right": 0.0}
PHI = [math.radians(a) for a in ARMS.values()]

MAX_TILT_DEG = 5.0           # safety cap for any tilt this program asks for
MAX_MOTOR_DEG = 25.0         # Teensy also clamps at 25


def crank_angle(x, z):
    """Crank angle (rad, 0 = horizontal, + = up) that puts the joint at (x, z) in the arm's plane."""
    A, B = x - RM, z - ZM
    R = math.hypot(A, B)
    K = (A * A + B * B + L1 * L1 - L2 * L2) / (2 * L1)
    c = max(-1.0, min(1.0, K / R))
    return math.atan2(B, A) - math.acos(c)


def plate_to_motors(roll_deg, pitch_deg, lift_mm=0.0):
    """Plate tilt -> 4 motor angles in degrees (0 = level start position).
    roll  > 0 raises the M3 (back) side,  pitch > 0 raises the M4 (right) side"""
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    out = []
    for phi in PHI:
        x0, y0 = RJ * math.cos(phi), RJ * math.sin(phi)
        # rotate about x (roll) then about y (pitch)
        y1, z1 = y0 * cr, y0 * sr
        x2, z2 = x0 * cp - z1 * sp, x0 * sp + z1 * cp
        radial = x2 * math.cos(phi) + y1 * math.sin(phi)
        th = crank_angle(radial, ZJ + lift_mm + z2)
        out.append(math.degrees(th) - math.degrees(crank_angle(RJ, ZJ)))
    return out


def find_ball(gray, thresh, min_r, dark=True):
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    kind = cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY
    _, mask = cv2.threshold(blur, thresh, 255, kind)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        (x, y), rad = cv2.minEnclosingCircle(c)
        if rad < min_r:
            continue
        area = cv2.contourArea(c)
        roundness = area / (math.pi * rad * rad + 1e-6)
        if roundness < 0.5:
            continue
        if best is None or area > best[3]:
            best = (x, y, rad, area)
    return best, mask


def open_camera(idx, w, h):
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 120)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit(f"Camera {idx} did not open. Try: python3 camera_test.py list")
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--w", type=int, default=640)
    ap.add_argument("--h", type=int, default=400)
    ap.add_argument("--dry", action="store_true", help="don't talk to the Teensy")
    ap.add_argument("--nogui", action="store_true")
    ap.add_argument("--bright", action="store_true", help="ball brighter than the background")
    ap.add_argument("--thresh", type=int, default=None, help="starting threshold (0-255)")
    args = ap.parse_args()

    ser = None
    if not args.dry:
        import serial
        try:
            ser = serial.Serial(args.port, 115200, timeout=0)
        except Exception as e:
            sys.exit(f"Could not open {args.port}: {e}\n(Is the Teensy plugged into the Pi? Try: ls /dev/ttyACM*)")
        time.sleep(0.3)
        ser.write(b"Z\n")          # current position = 0

    cap = open_camera(args.cam, args.w, args.h)

    dark = not args.bright
    gui = not args.nogui
    if gui:
        cv2.namedWindow("ball")
        cv2.createTrackbar("threshold", "ball", args.thresh if args.thresh is not None else (120 if dark else 200), 255, lambda v: None)
        cv2.createTrackbar("min radius", "ball", 6, 60, lambda v: None)

    mode = "FOLLOW"
    paused = False
    flip_x = flip_y = swap = False
    gain = 5.0                      # degrees of tilt for a ball at the image edge
    kd = 0.15                       # BALANCE damping (degrees per (offset/s))
    prev = None; prev_t = time.time()
    fps_t, fps_n, fps = time.time(), 0, 0.0
    vx = vy = 0.0
    thresh = args.thresh if args.thresh is not None else (120 if dark else 200)
    min_r = 6

    def send(a):
        line = "M " + " ".join(f"{v:.3f}" for v in a) + "\n"
        if ser:
            ser.write(line.encode())
            ser.read(ser.in_waiting or 0)   # drain replies
        return line.strip()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("camera read failed"); break
            now = time.time()
            gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if gui:
                thresh = cv2.getTrackbarPos("threshold", "ball")
                min_r = max(1, cv2.getTrackbarPos("min radius", "ball"))
            ball, mask = find_ball(gray, thresh, min_r, dark)

            roll = pitch = 0.0
            ox = oy = None
            if ball and not paused:
                h, w = gray.shape
                ox = (ball[0] - w / 2) / (w / 2)       # -1 .. 1, + = right in the image
                oy = -(ball[1] - h / 2) / (h / 2)      # + = up in the image
                if swap: ox, oy = oy, ox
                if flip_x: ox = -ox
                if flip_y: oy = -oy
                dt = max(1e-3, now - prev_t)
                if prev is not None:
                    vx = 0.7 * vx + 0.3 * (ox - prev[0]) / dt
                    vy = 0.7 * vy + 0.3 * (oy - prev[1]) / dt
                prev = (ox, oy)
                # Raise the side the ball is on, so it rolls back toward the middle.
                # FOLLOW = position only (bench test). BALANCE adds damping from the ball's speed.
                tx, ty = gain * ox, gain * oy
                if mode == "BALANCE":
                    tx += kd * vx; ty += kd * vy
                pitch, roll = tx, ty      # +x (M4) side up, +y (M3) side up
                n = math.hypot(roll, pitch)
                if n > MAX_TILT_DEG:
                    roll, pitch = roll * MAX_TILT_DEG / n, pitch * MAX_TILT_DEG / n
            else:
                prev = None
            prev_t = now

            angles = [max(-MAX_MOTOR_DEG, min(MAX_MOTOR_DEG, a)) for a in plate_to_motors(roll, pitch)]
            sent = send(angles)

            fps_n += 1
            if now - fps_t >= 1.0:
                fps = fps_n / (now - fps_t); fps_t, fps_n = now, 0
                if not gui:
                    print(f"{fps:5.1f} fps  ball={'-' if ox is None else f'{ox:+.2f},{oy:+.2f}'}  {sent}")

            if gui:
                vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                h, w = gray.shape
                cv2.line(vis, (w // 2, 0), (w // 2, h), (80, 80, 80), 1)
                cv2.line(vis, (0, h // 2), (w, h // 2), (80, 80, 80), 1)
                if ball:
                    cv2.circle(vis, (int(ball[0]), int(ball[1])), int(ball[2]), (0, 255, 0), 2)
                txt = [f"{mode}{'  PAUSED' if paused else ''}   {fps:.0f} fps   gain {gain:.1f}   {'dark' if dark else 'bright'} ball",
                       f"roll {roll:+.1f}  pitch {pitch:+.1f} deg   flips x:{int(flip_x)} y:{int(flip_y)} swap:{int(swap)}",
                       "M1 {:+.1f}  M2 {:+.1f}  M3 {:+.1f}  M4 {:+.1f}".format(*angles)]
                for i, t in enumerate(txt):
                    cv2.putText(vis, t, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                small = cv2.resize(mask, (w // 4, h // 4))
                vis[h - h // 4:, w - w // 4:] = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
                cv2.imshow("ball", vis)
                k = cv2.waitKey(1) & 0xFF
                if k == ord('q'): break
                elif k == ord(' '): paused = not paused
                elif k == ord('m'): mode = "BALANCE" if mode == "FOLLOW" else "FOLLOW"
                elif k == ord('x'): flip_x = not flip_x
                elif k == ord('y'): flip_y = not flip_y
                elif k == ord('s'): swap = not swap
                elif k == ord('i'): dark = not dark
                elif k in (ord('+'), ord('=')): gain = min(10.0, gain + 0.5)
                elif k == ord('-'): gain = max(0.5, gain - 0.5)
    except KeyboardInterrupt:
        pass
    finally:
        send([0, 0, 0, 0])               # back to level
        time.sleep(0.5)
        cap.release()
        if ser: ser.close()
        if gui: cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
