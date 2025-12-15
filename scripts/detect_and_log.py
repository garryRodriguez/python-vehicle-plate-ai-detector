from ultralytics import YOLO
import cv2
import sqlite3
import easyocr
import datetime
import os

# Load YOLO model
model = YOLO("runs/detect/plate_detector/weights/best.pt")

# Initialize OCR model
reader = easyocr.Reader(['en'])

# Create folder to save cropped plates
os.makedirs("detected_plates", exist_ok=True)

# Connect to SQLite
conn = sqlite3.connect("plates.db")
cursor = conn.cursor()

# Open camera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)[0]

    for box in results.boxes:
        conf = float(box.conf)
        cls = int(box.cls[0])
        if conf < 0.5:
            continue

        # Get bounding box
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Crop the plate region
        plate_crop = frame[y1:y2, x1:x2]

        # Save cropped plate image
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        img_path = f"detected_plates/{timestamp}.jpg"
        cv2.imwrite(img_path, plate_crop)

        # OCR on crop
        ocr_result = reader.readtext(plate_crop)

        plate_text = ""
        if len(ocr_result) > 0:
            plate_text = ocr_result[0][1]  # Extract text

        # Insert into DB
        cursor.execute("""
            INSERT INTO plates (plate_text, confidence, image_path, timestamp)
            VALUES (?, ?, ?, ?)
        """, (plate_text, conf, img_path, datetime.datetime.now().isoformat()))

        conn.commit()

        # Draw box on original frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, f"{plate_text}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Plate Detection + OCR + Logging", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
conn.close()
cv2.destroyAllWindows()