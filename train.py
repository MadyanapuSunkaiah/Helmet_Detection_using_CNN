from ultralytics import YOLO

model = YOLO('yolov8n.pt')

model.train(
    data = "Bike Helmet Detection.v1i.yolov8/data.yaml",
    epochs = 30,
    imgsz = 416,
    batch = 16,
    patience = 5
)