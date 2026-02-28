from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

results = model("img1.jpg",show = True)

results[0].save(filename = "output.jpg")