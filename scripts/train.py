from ultralytics import YOLO

# Load a base YOLOv8 model
model = YOLO('yolov8n.pt')

# Train it on your dataset
model.train(
    data='data.yaml',
    epochs=50,
    imgsz=640,
    batch=8,
    name='plate_detector',
)