import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

cap  = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = model(frame)
    annotated_frame = result[0].plot()
    cv2.imshow("Helmet Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()