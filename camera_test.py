"""
Ball Bouncer - camera test (works on Mac now, and on the Raspberry Pi later).

  python3 camera_test.py list          -> find which number your Arducam is
  python3 camera_test.py 1             -> open camera 1 and track a bright ball
  python3 camera_test.py 1 640 400     -> try a smaller, faster mode

Keys in the window:  q = quit   s = save a snapshot
Sliders: "threshold" (how bright counts as ball), "min radius" (ignore specks).
"""
import sys, time
import cv2
import numpy as np

BACKEND = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_V4L2


def open_cam(idx, w, h, fps=100):
    cap = cv2.VideoCapture(idx, BACKEND)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def list_cams():
    for i in range(6):
        cap = cv2.VideoCapture(i, BACKEND)
        if not cap.isOpened():
            continue
        ok, frame = cap.read()
        if ok:
            print(f"camera {i}: {frame.shape[1]}x{frame.shape[0]}")
        cap.release()
    print("The Arducam is usually the one that is NOT your FaceTime camera (often 1).")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        return list_cams()
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 1280
    h = int(sys.argv[3]) if len(sys.argv) > 3 else 800

    cap = open_cam(idx, w, h)
    if cap is None:
        sys.exit(f"Could not open camera {idx}. Run 'python3 camera_test.py list'.")
    ok, frame = cap.read()
    if not ok:
        sys.exit("Camera opened but gave no image (on Mac: allow camera access for Terminal).")
    print(f"Got {frame.shape[1]}x{frame.shape[0]}  (asked for {w}x{h})")

    win = "Ball Bouncer camera test"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("threshold", win, 200, 255, lambda v: None)
    cv2.createTrackbar("min radius", win, 6, 100, lambda v: None)

    times = []
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed")
            break
        now = time.perf_counter()
        times = [t for t in times if now - t < 1.0] + [now]

        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        thr = cv2.getTrackbarPos("threshold", win)
        rmin = cv2.getTrackbarPos("min radius", win)
        _, mask = cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        best = None
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            (x, y), r = cv2.minEnclosingCircle(c)
            if r < rmin:
                continue
            roundness = cv2.contourArea(c) / (np.pi * r * r + 1e-6)
            if roundness > 0.6 and (best is None or r > best[2]):
                best = (x, y, r)
        if best:
            x, y, r = best
            cv2.circle(view, (int(x), int(y)), int(r), (0, 255, 0), 2)
            cv2.circle(view, (int(x), int(y)), 3, (0, 0, 255), -1)
            label = f"ball x={x:.0f} y={y:.0f} r={r:.0f}px"
        else:
            label = "no ball found - adjust threshold"

        cv2.putText(view, f"{len(times)} fps   {label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        small = cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), (view.shape[1] // 3, view.shape[0] // 3))
        view[-small.shape[0]:, -small.shape[1]:] = small  # mask preview, bottom right
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            name = f"snapshot_{int(time.time())}.png"
            cv2.imwrite(name, frame)
            print("saved", name)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
