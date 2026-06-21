import cv2
import pandas as pd
from datetime import datetime
import os
os.makedirs("captures", exist_ok=True)
os.makedirs("logs", exist_ok=True)
csv_path = "logs/events.csv"
if not os.path.exists(csv_path):
    pd.DataFrame(columns=["timestamp", "image_path"]).to_csv(csv_path, index=False)
cap = cv2.VideoCapture(0)
ret, frame1 = cap.read()
ret, frame2 = cap.read()
while cap.isOpened():
    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (21, 21), 0)
    _,thresh = cv2.threshold(
        blur,
        20,
        255,
        cv2.THRESH_BINARY
    )
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    motion_detected = False
    for contour in contours:
        if cv2.contourArea(contour) < 5000:
            continue
        motion_detected = True
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            frame1,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )
        if motion_detected:
            timestamp = datetime.now().strftime(
                "%Y-%m-%d_%H-%M-%S"
            )
            image_path = f"captures/{timestamp}.jpg"
            cv2.imwrite(image_path, frame1)
            new_event = pd.DataFrame([{
                "timestamp": timestamp,
                "image_path": image_path
            }])
            new_event.to_csv(
                csv_path,
                mode="a",
                header=False,
                index=False
            )
            cv2.putText(
            frame1,
            "Motion Detected",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )
    cv2.imshow("VisionGuard AI", frame1)
    frame1 = frame2
    ret, frame2 = cap.read()
    if not ret:
            break
    if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release()
cv2.destroyAllWindows()


