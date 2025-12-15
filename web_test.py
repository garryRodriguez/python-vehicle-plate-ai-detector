from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO("runs/detect/plate_detector/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, imgsz=640)

    annotated = results[0].plot()

    cv2.imshow("Plate Detector", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()