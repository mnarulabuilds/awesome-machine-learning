import os
import cv2

# Connects to your computer's default camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open camera. Check that a webcam is connected.")

# Local Haar cascade (OpenCV 5+ no longer ships these under cv2.data)
cascade_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "haarcascade_frontalface_default.xml",
)
detector = cv2.CascadeClassifier(cascade_path)
if detector.empty():
    raise RuntimeError(f"Failed to load face cascade from {cascade_path}")

# Capture frames continuously
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Failed to grab frame from camera.")
        break

    frame = cv2.flip(frame, 1)

    # BGR to grayscale for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for i, (x, y, w, h) in enumerate(faces, start=1):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"face num{i}",
            (x - 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2,
    )

    cv2.imshow("frame", frame)

    # Quit with the "q" key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
