"""สคริปต์เทรนและทดสอบโมเดล YOLO26m สำหรับตรวจจับอุบัติเหตุบนถนน (1 คลาส: accident)"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
import yaml
from sklearn.model_selection import GroupShuffleSplit
from ultralytics import YOLO

# --- ค่าคงที่ของพาธและพารามิเตอร์หลัก ---
RAW_DIR = Path("data/raw")                       # โฟลเดอร์ข้อมูลดิบต้นฉบับ
YOLO_DIR = Path("data/yolo_dataset")             # โฟลเดอร์ชุดข้อมูลรูปแบบ YOLO (train/val/test)
BASE_WEIGHTS = Path("models/base/yolo26m.pt")    # ไฟล์น้ำหนักตั้งต้น Pretrained YOLO26m
BEST_WEIGHTS = Path("models/yolo26m_best.pt")    # ไฟล์น้ำหนักดีที่สุดหลังเทรนเสร็จ
RESULTS_DIR = Path("results")                    # โฟลเดอร์เก็บผลลัพธ์และเมตริกการทดสอบ
RAW_SOURCES = ("bmd45_normal_cctv", "hf_cctv_accidents", "hf_hien_accidents")  # แหล่งข้อมูลที่มีกรอบป้ายกำกับ
SEED = 42                                        # ค่าสุ่มคงที่เพื่อให้แบ่งข้อมูลได้เหมือนเดิมทุกครั้ง


def select_device(preferred: str | None = None) -> str:
    """เลือกอุปกรณ์ประมวลผลอัตโนมัติ (CUDA -> Apple MPS -> CPU)"""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare_yolo_dataset(rebuild: bool = False) -> Path:
    """เตรียมชุดข้อมูล YOLO จาก data/raw พร้อมตัดภาพซ้ำและแบ่ง train/val/test 70/15/15 ตาม video_id"""
    data_yaml = YOLO_DIR / "data.yaml"  # พาธไฟล์ตั้งค่าชุดข้อมูลของ Ultralytics YOLO
    if data_yaml.exists() and not rebuild:
        print(f"พบชุดข้อมูล YOLO แล้วที่ {YOLO_DIR} (ข้ามขั้นตอนเตรียมข้อมูล)")
        return data_yaml

    # 1) โหลดรายการภาพทั้งหมดจาก data/raw และตัดภาพที่ซ้ำกันเป๊ะด้วย MD5
    records = []       # รายการข้อมูลภาพที่ไม่ซ้ำทั้งหมด
    seen_md5 = set()   # เซตเก็บค่า MD5 เพื่อกันภาพซ้ำ
    for source_name in RAW_SOURCES:
        meta_file = RAW_DIR / source_name / "metadata.jsonl"  # ไฟล์รายการภาพของแต่ละชุดข้อมูล
        if not meta_file.exists():
            continue
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)                     # ข้อมูลภาพแต่ละเฟรม
            img_path = Path(item["image_path"])         # พาธไฟล์ภาพต้นฉบับ
            if not img_path.exists():
                continue
            img_md5 = hashlib.md5(img_path.read_bytes()).hexdigest()  # ลายนิ้วมือไฟล์ภาพ
            if img_md5 in seen_md5:
                continue
            seen_md5.add(img_md5)
            records.append({
                "sample_id": item["sample_id"],         # รหัสภาพ
                "video_id": item.get("video_id", item["sample_id"]),  # รหัสวิดีโอใช้แบ่งกลุ่มกันข้อมูลรั่ว
                "image_path": img_path,
                "label_path": Path(item["label_path"]) if item.get("label_path") else None,
            })

    # 2) แบ่งข้อมูลตาม video_id เป็น train 70% / val 15% / test 15% (เฟรมจากคลิปเดียวกันอยู่ชุดเดียวกัน)
    groups = [r["video_id"] for r in records]  # ลิสต์ video_id สำหรับแบ่งกลุ่ม
    splitter_tv = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)  # แยก train 70% กับ val+test 30%
    train_idx, temp_idx = next(splitter_tv.split(records, groups=groups))

    temp_records = [records[i] for i in temp_idx]
    temp_groups = [r["video_id"] for r in temp_records]
    splitter_vt = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)  # แบ่ง 30% เป็น val 15% และ test 15%
    val_rel, test_rel = next(splitter_vt.split(temp_records, groups=temp_groups))

    split_map = {
        "train": [records[i] for i in train_idx],
        "val": [temp_records[i] for i in val_rel],
        "test": [temp_records[i] for i in test_rel],
    }

    # 3) ล้างโฟลเดอร์ปลายทางเดิม แล้วคัดลอกภาพ + แปลง label เป็น 1 คลาส (0 = accident, ภาพปกติ = ไฟล์ว่าง)
    for split_name in ("train", "val", "test"):
        for sub in ("images", "labels"):
            folder = YOLO_DIR / sub / split_name
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)

    counts = {}  # ตัวนับจำนวนภาพและจำนวนภาพที่มีกรอบอุบัติเหตุของแต่ละ split
    for split_name, items in split_map.items():
        accident_imgs = 0
        for item in items:
            dst_img = YOLO_DIR / "images" / split_name / f"{item['sample_id']}.jpg"
            dst_lbl = YOLO_DIR / "labels" / split_name / f"{item['sample_id']}.txt"
            shutil.copy2(item["image_path"], dst_img)

            # ดึงเฉพาะกรอบอุบัติเหตุ (คลาส 5 ในข้อมูลดิบ) มาแปลงเป็นคลาส 0 ส่วนภาพจราจรปกติให้เป็นไฟล์ว่าง
            accident_lines = []
            if item["label_path"] and item["label_path"].exists():
                for raw_line in item["label_path"].read_text(encoding="utf-8").splitlines():
                    parts = raw_line.strip().split()
                    if len(parts) == 5 and int(float(parts[0])) == 5:
                        accident_lines.append("0 " + " ".join(parts[1:]))

            if accident_lines:
                accident_imgs += 1
            dst_lbl.write_text("\n".join(accident_lines) + ("\n" if accident_lines else ""), encoding="utf-8")

        counts[split_name] = {"total": len(items), "accident_frames": accident_imgs, "normal_frames": len(items) - accident_imgs}

    # 4) สร้างไฟล์ data.yaml ให้ YOLO อ่านพาธ train/val/test
    yaml_content = {
        "path": str(YOLO_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "accident"},
    }
    data_yaml.write_text(yaml.safe_dump(yaml_content, sort_keys=False), encoding="utf-8")
    print("เตรียมชุดข้อมูล YOLO เสร็จสิ้น:", json.dumps(counts, ensure_ascii=False))
    return data_yaml


def evaluate_yolo(
    weights: Path = BEST_WEIGHTS,
    data_yaml: Path | None = None,
    imgsz: int = 640,
    batch: int = 8,
    device: str | None = None,
    epochs: int = 8,
) -> dict:
    """วัดผลโมเดล YOLO26m บนชุด Held-Out Test พร้อมบันทึกความเร็วในการทำนาย (ms/ภาพ และ FPS)"""
    yaml_path = data_yaml or prepare_yolo_dataset(rebuild=False)
    dev = select_device(device)  # อุปกรณ์ที่ใช้ประเมิน (cuda / mps / cpu)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    best_model = YOLO(str(weights))  # โหลดไฟล์น้ำหนัก .pt ที่เทรนเสร็จแล้ว
    val_res = best_model.val(
        data=str(yaml_path),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=dev,
        workers=0,
        project=str(RESULTS_DIR.resolve()),
        name="yolo_test",
        exist_ok=True,
        plots=False,
    )
    precision = float(val_res.box.mp)   # ค่า Precision เฉลี่ยบนชุด test
    recall = float(val_res.box.mr)      # ค่า Recall เฉลี่ยบนชุด test
    f1 = 2 * precision * recall / max(1e-9, precision + recall)  # ค่า F1-Score
    infer_ms = float((getattr(val_res, "speed", {}) or {}).get("inference", 0.0))  # เวลาทำนายเฉลี่ยต่อภาพ (มิลลิวินาที)
    fps = round(1000.0 / infer_ms, 1) if infer_ms > 0 else 0.0                     # อัตราเฟรมต่อวินาที (FPS)

    metrics = {
        "weights": str(weights),
        "device": dev,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "map50": round(float(val_res.box.map50), 4),
        "map50_95": round(float(val_res.box.map), 4),
        "inference_ms": round(infer_ms, 2),
        "fps": fps,
    }
    (RESULTS_DIR / "yolo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # ลบโฟลเดอร์ yolo_test ว่างที่ Ultralytics สร้างตอน val เพื่อไม่ให้รก
    shutil.rmtree(RESULTS_DIR / "yolo_test", ignore_errors=True)
    print("ผลทดสอบ YOLO26m บนชุด Test:", json.dumps(metrics, indent=2))
    return metrics


def train_and_eval_yolo(epochs: int = 8, imgsz: int = 640, batch: int = 8, device: str | None = None, rebuild: bool = False) -> dict:
    """เทรน YOLO26m และวัดผลบนชุด Held-Out Test"""
    data_yaml = prepare_yolo_dataset(rebuild=rebuild)
    dev = select_device(device)  # อุปกรณ์ที่ใช้เทรน (cuda / mps / cpu)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)

    print(f"เริ่มเทรน YOLO26m | device={dev} | epochs={epochs} | imgsz={imgsz} | batch={batch}")
    model = YOLO(str(BASE_WEIGHTS))  # โหลดน้ำหนักตั้งต้น YOLO26m
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=dev,
        workers=0 if dev in ("mps", "cpu") else 4,
        project=str(RESULTS_DIR.resolve()),
        name="yolo_train",
        exist_ok=True,
        freeze=10,        # แช่แข็งเลเยอร์ต้นๆ 10 ชั้นเพื่อทำ Transfer Learning ให้เร็วและไม่ overfit
        fliplr=0.0,       # ห้ามกลับภาพซ้าย-ขวา เพื่อคงทิศทางเลนซ้ายของถนนไทย (LHT)
        flipud=0.0,       # ห้ามกลับภาพบน-ล่าง
        seed=SEED,
        plots=True,
    )

    # คัดลอกไฟล์น้ำหนักดีที่สุดไปเก็บที่ models/yolo26m_best.pt
    trained_best = RESULTS_DIR / "yolo_train" / "weights" / "best.pt"
    if trained_best.exists():
        shutil.copy2(trained_best, BEST_WEIGHTS)

    return evaluate_yolo(weights=BEST_WEIGHTS, data_yaml=data_yaml, imgsz=imgsz, batch=batch, device=dev, epochs=epochs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="เทรนและทดสอบโมเดลตรวจจับอุบัติเหตุ YOLO26m")
    parser.add_argument("--epochs", type=int, default=8, help="จำนวนรอบการเทรน")
    parser.add_argument("--imgsz", type=int, default=640, help="ขนาดภาพอินพุต (พิกเซล)")
    parser.add_argument("--batch", type=int, default=8, help="ขนาด batch ต่อรอบ")
    parser.add_argument("--device", default=None, help="ระบุอุปกรณ์ เช่น mps, cuda, cpu")
    parser.add_argument("--prepare-only", action="store_true", help="เตรียมชุดข้อมูลอย่างเดียว ยังไม่เทรน")
    parser.add_argument("--eval-only", action="store_true", help="วัดผลโมเดล models/yolo26m_best.pt บนชุด Test โดยไม่เทรนใหม่")
    parser.add_argument("--rebuild", action="store_true", help="สร้างชุดข้อมูลใหม่ทับของเดิม")
    args = parser.parse_args()

    if args.prepare_only:
        prepare_yolo_dataset(rebuild=args.rebuild)
    elif args.eval_only:
        evaluate_yolo(imgsz=args.imgsz, batch=args.batch, device=args.device, epochs=args.epochs)
    else:
        train_and_eval_yolo(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device, rebuild=args.rebuild)
