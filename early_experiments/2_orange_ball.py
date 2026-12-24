
import cv2
import numpy as np
import time

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

# Configure camera
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*'MJPG'))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 120)

# Orange ball HSV range
lower_orange = np.array([5, 100, 100])
upper_orange = np.array([25, 255, 255])

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera error")
        break

    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Detect orange
    mask = cv2.inRange(
        hsv,
        lower_orange,
        upper_orange
    )

    # Remove noise
    mask = cv2.GaussianBlur(mask, (9, 9), 2)

    # Find contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:

        area = cv2.contourArea(contour)

        if area > 30:

            (x, y), radius = cv2.minEnclosingCircle(contour)

            if radius > 3:

                center = (int(x), int(y))

                # Draw detected ball
                cv2.circle(
                    frame,
                    center,
                    int(radius),
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    center,
                    3,
                    (0, 0, 255),
                    -1
                )

                print(
                    f"Ball position: X={int(x)}, Y={int(y)}"
                )

    cv2.imshow("Ball Detection", frame)
    cv2.imshow("Detection Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
