"""Track a moving ball with the monochrome Arducam OV9281.

The camera has no colour, so the ball is found by motion and roundness.
Keep the camera still. A ball that stops moving fades into the background.
Press q in the video window to quit.
"""
import argparse
import glob
import math
import time

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 640, 480, 120
MIRROR = True            # flip left and right, since the camera faces you

# Finding ball-like shapes
DIFF_THRESHOLD = 9       # brightness change that counts as motion
MIN_RADIUS = 5           # pixels
MAX_RADIUS = 35
START_ROUNDNESS = 0.58   # needed to start a track
KEEP_ROUNDNESS = 0.45    # enough to continue one
LEARN_RATE = 0.01        # how fast the background adapts
MOVING_LEARN_RATE = 0.001  # same, where something is moving
WARMUP_FRAMES = 60       # lets auto exposure settle
MAX_CHANGED = 0.6        # above this, the light changed or the camera moved

# Following them
MIN_HITS = 5             # detections before a track is reported
MIN_TRAVEL = 25          # pixels it must have moved by then
MIN_STRAIGHTNESS = 0.85  # 1.0 is a perfectly straight path
MAX_MISSES = 10          # frames to predict through when the ball is lost
START_JUMP = 30          # furthest a new ball can move between frames
GATE = 14                # allowed error around the predicted position

SHOW_EVERY = 4           # draw every 4th frame (about 30 FPS)

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def open_camera():
    # The by-id name stays the same if the camera reconnects
    paths = glob.glob("/dev/v4l/by-id/*OV9281*-video-index0")
    cap = cv2.VideoCapture(paths[0] if paths else "/dev/video0", cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    return cap


class BallDetector:
    """Find round things that differ from the still background."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.background = None
        self.seen = 0

    def detect(self, frame):
        """Return (list of (x, y, radius, roundness), motion mask)."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(
            frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.background is None:
            self.background = gray.astype(np.float32)

        # Cancel overall brightness shifts from auto exposure
        shift = float(np.median(
            gray[::16, ::16] - self.background[::16, ::16]))
        diff = cv2.absdiff(
            gray, cv2.convertScaleAbs(self.background, beta=shift))
        _, mask = cv2.threshold(diff, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_KERNEL)

        self.seen += 1
        if self.seen <= WARMUP_FRAMES:
            cv2.accumulateWeighted(gray, self.background, 0.2)
            return [], mask
        if cv2.countNonZero(mask) > MAX_CHANGED * mask.size:
            self.reset()
            return [], mask
        cv2.accumulateWeighted(gray, self.background, MOVING_LEARN_RATE)
        cv2.accumulateWeighted(
            gray, self.background, LEARN_RATE, cv2.bitwise_not(mask))

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found = []
        for contour in contours:
            (x, y), radius = cv2.minEnclosingCircle(contour)
            if MIN_RADIUS <= radius <= MAX_RADIUS:
                # The hull fills in parts that match the ceiling
                area = cv2.contourArea(cv2.convexHull(contour))
                roundness = area / (math.pi * radius ** 2)
                if roundness >= KEEP_ROUNDNESS:
                    found.append((x, y, radius, roundness))
        return found, mask


class Track:
    def __init__(self, x, y, radius):
        self.x, self.y, self.radius = x, y, radius
        self.vx = self.vy = 0.0
        self.start = (x, y)
        self.length = 0.0
        self.hits, self.misses = 1, 0
        self.confirmed = False

    def cost(self, ball):
        """Distance from the predicted position, or None if it can't match."""
        x, y, radius, roundness = ball
        if not 0.5 < radius / self.radius < 2:
            return None
        if self.hits == 1:
            gate = START_JUMP
            if roundness < START_ROUNDNESS:
                return None
        else:
            gate = GATE + 2 * self.misses
        steps = self.misses + 1
        distance = math.hypot(x - self.x - self.vx * steps,
                              y - self.y - self.vy * steps)
        return distance if distance <= gate else None

    def match(self, ball):
        x, y, radius, _ = ball
        steps = self.misses + 1
        vx, vy = (x - self.x) / steps, (y - self.y) / steps
        blend = 1.0 if self.hits == 1 else 0.4
        self.vx += blend * (vx - self.vx)
        self.vy += blend * (vy - self.vy)
        self.length += math.hypot(x - self.x, y - self.y)
        self.x, self.y = x, y
        self.radius += 0.3 * (radius - self.radius)
        self.hits += 1
        self.misses = 0
        travel = math.dist((x, y), self.start)
        if (self.hits >= MIN_HITS and travel >= MIN_TRAVEL
                and travel >= MIN_STRAIGHTNESS * self.length):
            self.confirmed = True

    def position(self):
        return (self.x + self.vx * self.misses,
                self.y + self.vy * self.misses, self.radius)

    def alive(self):
        x, y, _ = self.position()
        limit = MAX_MISSES if self.confirmed else 2
        return self.misses <= limit and 0 <= x < WIDTH and 0 <= y < HEIGHT


class BallTracker:
    """Follow every candidate and report the one that flies like a ball."""

    def __init__(self):
        self.tracks = []

    def update(self, balls):
        """Return (x, y, radius, predicted) or None."""
        pairs = []
        for t, track in enumerate(self.tracks):
            for b, ball in enumerate(balls):
                cost = track.cost(ball)
                if cost is not None:
                    pairs.append((not track.confirmed, cost, t, b))
        used_tracks, used_balls = set(), set()
        for _, _, t, b in sorted(pairs):
            if t not in used_tracks and b not in used_balls:
                self.tracks[t].match(balls[b])
                used_tracks.add(t)
                used_balls.add(b)
        for t, track in enumerate(self.tracks):
            if t not in used_tracks:
                track.misses += 1
        self.tracks = [t for t in self.tracks if t.alive()]
        self.tracks += [Track(*ball[:3]) for b, ball in enumerate(balls)
                        if b not in used_balls and ball[3] >= START_ROUNDNESS]

        confirmed = [t for t in self.tracks if t.confirmed]
        if not confirmed:
            return None
        best = max(confirmed, key=lambda t: (t.misses == 0, t.hits))
        return (*best.position(), best.misses > 0)


def draw_labels(frame):
    """Mark the edges of the picture, as seen in the video window."""
    height, width = frame.shape[:2]
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.7
    for text in ("TOP", "BOTTOM", "LEFT", "RIGHT"):
        (w, h), _ = cv2.getTextSize(text, font, scale, 2)
        x, y = {
            "TOP": ((width - w) // 2, h + 10),
            "BOTTOM": ((width - w) // 2, height - 10),
            "LEFT": (10, (height + h) // 2),
            "RIGHT": (width - w - 10, (height + h) // 2),
        }[text]
        # Dark outline keeps the text readable over the ceiling light
        cv2.putText(frame, text, (x, y), font, scale, (0, 0, 0), 5)
        cv2.putText(frame, text, (x, y), font, scale, (0, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser(description="Track a moving ball")
    parser.add_argument("--seconds", type=float, help="stop after this long")
    args = parser.parse_args()

    detector = BallDetector()
    tracker = BallTracker()
    cap = open_camera()
    start = time.monotonic()
    frames = hits = drops = 0

    try:
        while args.seconds is None or time.monotonic() - start < args.seconds:
            ok, frame = cap.read()
            if not ok:
                drops += 1
                print("Camera not responding, reconnecting...", flush=True)
                cap.release()
                time.sleep(1)
                cap = open_camera()
                detector.reset()
                tracker = BallTracker()
                continue

            if MIRROR:
                frame = cv2.flip(frame, 1)
            frames += 1
            candidates, mask = detector.detect(frame)
            ball = tracker.update(candidates)
            if ball:
                hits += 1
                x, y, radius = (int(v) for v in ball[:3])
                note = " (predicted)" if ball[3] else ""
                print(f"Ball position: X={x}, Y={y}, radius={radius}{note}",
                      flush=True)

            if frames % SHOW_EVERY == 0:
                if ball:
                    cv2.circle(frame, (x, y), radius,
                               (0, 165, 255) if ball[3] else (0, 255, 0), 2)
                    cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
                draw_labels(frame)
                cv2.imshow("Ball Detection", frame)
                cv2.imshow("Detection Mask", mask)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.monotonic() - start
        cap.release()
        cv2.destroyAllWindows()
        print(f"{frames} frames in {elapsed:.1f}s ({frames / elapsed:.0f} FPS), "
              f"ball in {hits}, camera errors: {drops}")


if __name__ == "__main__":
    main()
