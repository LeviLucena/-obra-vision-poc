from ultralytics import YOLO
if __name__ == "__main__":
    m = YOLO("yolo11n-seg.pt")
    m.train(data="data/seg/data.yaml", epochs=80, imgsz=960, batch=4, device=0, workers=2,
            project="runs", name="vala", exist_ok=True, patience=25, fliplr=0.0, mosaic=0.5, degrees=3, scale=0.25)
