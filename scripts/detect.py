from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO("runs/detect/plate_detector/weights/best.pt")

# Open camera (0 = built-in)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Perform detection
    results = model(frame)
    annotated_frame = results[0].plot()

    cv2.imshow("License Plate Detection", annotated_frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()