
import cv2
import time

# Open USB camera
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

# Configure camera
cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*'MJPG'))

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 60)

# Check actual configuration
print("Resolution:",
      cap.get(cv2.CAP_PROP_FRAME_WIDTH),
      "x",
      cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("FPS requested:",
      cap.get(cv2.CAP_PROP_FPS))

print("Camera opened:", cap.isOpened())

prev_time = time.time()

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    # Actual image dimensions
    height, width = frame.shape[:2]

    # Calculate approximate processing FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(
        frame,
        f"Resolution: {width}x{height}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Raspberry Pi 5 Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
