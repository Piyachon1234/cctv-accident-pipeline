# เทรนโมเดลตรวจจับอุบัติเหตุ Stage 1: YOLO26m (1 คลาส: accident)
import argparse, shutil
from pathlib import Path
from ultralytics import YOLO
from classifier_core import SEED, seed_everything, select_device

def train_yolo(epochs: int = 10, batch: int = 8, device: str | None = None) -> None:
    seed_everything(SEED)
    dev, data_yaml = select_device(device), Path("data/yolo_dataset/data.yaml").resolve()
    YOLO("models/base/yolo26m.pt").train(data=str(data_yaml), epochs=epochs, imgsz=640, batch=batch, device=dev, workers=0 if dev in ("mps", "cpu") else 4, project=str(Path("results").resolve()), name="yolo_train", exist_ok=True, freeze=10, cos_lr=True, close_mosaic=2, warmup_epochs=1.0, fliplr=0.0, flipud=0.0, seed=SEED, deterministic=(dev != "mps"))
    shutil.copy2("results/yolo_train/weights/best.pt", best := Path("models/yolo26m_best.pt"))
    res = YOLO(str(best)).val(data=str(data_yaml), split="test", imgsz=640, batch=batch, device=dev, workers=0)
    print(f"YOLO26m Test -> P={res.box.mp:.4f} R={res.box.mr:.4f} mAP50={res.box.map50:.4f} mAP50-95={res.box.map:.4f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="เทรน YOLO26m Stage 1")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    train_yolo(a.epochs, a.batch, a.device)
