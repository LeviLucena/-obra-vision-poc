from ultralytics import YOLO
import sys
if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    m = YOLO("yolo11n.pt")
    m.train(data="construction-ppe.yaml", epochs=epochs, imgsz=640, batch=8,
            device=0, workers=2, project="runs", name="ppe", exist_ok=True, patience=10)
