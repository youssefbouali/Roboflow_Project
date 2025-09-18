from ultralytics import YOLO
model = YOLO("best.pt")

results = model(source=1, show=True, save=True)