"""สคริปต์เทรนและเปรียบเทียบ 3 โมเดลจำแนกภาพอุบัติเหตุ (ShuffleNetV2, EfficientNet-B7, NASNet-A) พร้อมสร้าง PDF สรุปผล"""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# --- ค่าคงที่หลักของสคริปต์ ---
RAW_DIR = Path("data/raw")               # โฟลเดอร์ข้อมูลดิบต้นฉบับ
CLS_DIR = Path("data/cls_dataset")       # โฟลเดอร์ชุดภาพครอปสำหรับจำแนก 2 คลาส (0_normal / 1_accident)
MODELS_DIR = Path("models")              # โฟลเดอร์บันทึกไฟล์น้ำหนักโมเดลที่เทรนเสร็จ (.pt)
RESULTS_DIR = Path("results")            # โฟลเดอร์เก็บรายงานผลและกราฟ PDF
ALL_MODELS = ("shufflenet_v2", "efficientnet_b7", "nasnetalarge")  # รายชื่อ 3 สถาปัตยกรรมที่เปรียบเทียบ
MODEL_DISPLAY = {                        # ชื่อแสดงผลสวยงามในตารางและกราฟ
    "shufflenet_v2": "ShuffleNetV2",
    "efficientnet_b7": "EfficientNet-B7",
    "nasnetalarge": "NASNet-A-Large",
}
NORM_STATS = {                           # ค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐาน RGB ตามมาตรฐาน pretrain ของแต่ละโมเดล
    "shufflenet_v2": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "efficientnet_b7": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "nasnetalarge": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}
SEED = 42                                # ค่าสุ่มคงที่เพื่อให้ทำซ้ำผลลัพธ์ได้


def seed_everything(seed: int = SEED) -> None:
    """กำหนด random seed ของ Python, NumPy และ PyTorch ให้ผลลัพธ์คงที่"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(preferred: str | None = None) -> str:
    """เลือกอุปกรณ์ประมวลผลอัตโนมัติ (CUDA -> Apple MPS -> CPU)"""
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def freeze_batchnorm(model: nn.Module) -> None:
    """คงโหมด eval() ให้ชั้น BatchNorm ที่ถูกแช่แข็งไว้ เพื่อไม่ให้ค่า running mean/var เดิมจาก ImageNet เพี้ยน"""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in module.parameters(recurse=False)):
                module.eval()


def crop_yolo_box(image_bgr: np.ndarray, xc: float, yc: float, w: float, h: float, pad: float = 0.20) -> np.ndarray | None:
    """ตัดภาพเฉพาะกรอบ YOLO พร้อมขยายขอบรอบนอก 20% เพื่อให้เห็นบริบทรอบจุดชน"""
    img_h, img_w = image_bgr.shape[:2]                     # ความสูงและความกว้างของภาพเต็ม
    bw, bh = w * img_w, h * img_h                          # กว้าง/สูงของกรอบในหน่วยพิกเซล
    cx, cy = xc * img_w, yc * img_h                        # จุดศูนย์กลางกรอบในหน่วยพิกเซล
    x1 = max(0, int(cx - bw * (0.5 + pad)))                # ขอบซ้ายหลังขยายเพิ่ม pad
    y1 = max(0, int(cy - bh * (0.5 + pad)))                # ขอบบนหลังขยายเพิ่ม pad
    x2 = min(img_w, int(cx + bw * (0.5 + pad)))            # ขอบขวาหลังขยายเพิ่ม pad
    y2 = min(img_h, int(cy + bh * (0.5 + pad)))            # ขอบล่างหลังขยายเพิ่ม pad
    if x2 - x1 < 32 or y2 - y1 < 32:                       # ตัดภาพที่เล็กเกิน 32x32 พิกเซลทิ้ง
        return None
    return image_bgr[y1:y2, x1:x2]


def prepare_classifier_dataset(rebuild: bool = False) -> Path:
    """สร้างชุดภาพจำแนก 2 คลาส (0_normal / 1_accident) จาก data/raw แบ่ง 70/15/15 ตาม video_id"""
    done_flag = CLS_DIR / "split_summary.json"  # ไฟล์บันทึกสรุปจำนวนภาพว่าสร้างเสร็จแล้ว
    if done_flag.exists() and not rebuild:
        print(f"พบชุดข้อมูลจำแนกภาพแล้วที่ {CLS_DIR} (ข้ามขั้นตอนเตรียมข้อมูล)")
        return CLS_DIR

    # 1) รวบรวมภาพทั้งหมดจาก data/raw และตัดภาพซ้ำเป๊ะด้วย MD5
    records = []
    seen_md5 = set()
    for ds_dir in sorted(RAW_DIR.iterdir()):
        meta_file = ds_dir / "metadata.jsonl"
        if not ds_dir.is_dir() or not meta_file.exists():
            continue
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            img_path = Path(item["image_path"])
            if not img_path.exists():
                continue
            img_md5 = hashlib.md5(img_path.read_bytes()).hexdigest()
            if img_md5 in seen_md5:
                continue
            seen_md5.add(img_md5)
            records.append({
                "sample_id": item["sample_id"],
                "video_id": item.get("video_id", item["sample_id"]),
                "image_path": img_path,
                "label_path": Path(item["label_path"]) if item.get("label_path") else None,
                "is_accident": item.get("accident_class", "0_normal_traffic") != "0_normal_traffic",
            })

    # 2) แบ่งชุดข้อมูลตาม video_id (70% train / 15% val / 15% test) เพื่อไม่ให้เฟรมคลิปเดียวกันรั่วข้ามชุด
    groups = [r["video_id"] for r in records]
    train_idx, temp_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED).split(records, groups=groups))
    temp_recs = [records[i] for i in temp_idx]
    val_rel, test_rel = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED).split(temp_recs, groups=[r["video_id"] for r in temp_recs]))

    split_map = {
        "train": [records[i] for i in train_idx],
        "val": [temp_recs[i] for i in val_rel],
        "test": [temp_recs[i] for i in test_rel],
    }

    # 3) ล้างโฟลเดอร์เดิม แล้วครอปภาพลงโฟลเดอร์ 0_normal และ 1_accident
    for split_name in ("train", "val", "test"):
        for cls_name in ("0_normal", "1_accident"):
            folder = CLS_DIR / split_name / cls_name
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)

    counts = {s: {"0_normal": 0, "1_accident": 0} for s in ("train", "val", "test")}
    for split_name, items in split_map.items():
        for item in items:
            img = cv2.imread(str(item["image_path"]))  # ภาพเฟรมต้นฉบับ (BGR)
            if img is None:
                continue

            # อ่านกล่องป้ายกำกับของเฟรมนี้ (คลาส 5 = จุดชน, คลาส 0/1/2 = รถปกติ)
            boxes = []
            if item["label_path"] and item["label_path"].exists():
                for ln in item["label_path"].read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if len(parts) == 5:
                        boxes.append((int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))

            if item["is_accident"]:
                accident_boxes = [b for b in boxes if b[0] == 5]
                if accident_boxes:
                    # ครอปเฉพาะกรอบอุบัติเหตุ (สูงสุด 2 กรอบต่อเฟรม)
                    for idx, (_, xc, yc, w, h) in enumerate(accident_boxes[:2]):
                        crop = crop_yolo_box(img, xc, yc, w, h)
                        if crop is not None:
                            cv2.imwrite(str(CLS_DIR / split_name / "1_accident" / f"{item['sample_id']}_a{idx}.jpg"), crop)
                            counts[split_name]["1_accident"] += 1
                else:
                    # กรณีชุดข้อมูลที่ไม่มีกรอบ (เช่น sherlockab_cctv) ใช้ทั้งเฟรม
                    cv2.imwrite(str(CLS_DIR / split_name / "1_accident" / f"{item['sample_id']}_full.jpg"), img)
                    counts[split_name]["1_accident"] += 1
            else:
                vehicle_boxes = [b for b in boxes if b[0] in (0, 1, 2)]
                if vehicle_boxes:
                    # เลือกรถที่กรอบใหญ่ที่สุดไม่เกิน 2 คันต่อเฟรม เพื่อสมดุลกับจำนวนภาพอุบัติเหตุ
                    vehicle_boxes.sort(key=lambda b: -(b[3] * b[4]))
                    for idx, (_, xc, yc, w, h) in enumerate(vehicle_boxes[:2]):
                        crop = crop_yolo_box(img, xc, yc, w, h)
                        if crop is not None:
                            cv2.imwrite(str(CLS_DIR / split_name / "0_normal" / f"{item['sample_id']}_n{idx}.jpg"), crop)
                            counts[split_name]["0_normal"] += 1
                else:
                    cv2.imwrite(str(CLS_DIR / split_name / "0_normal" / f"{item['sample_id']}_full.jpg"), img)
                    counts[split_name]["0_normal"] += 1

    done_flag.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print("เตรียมชุดข้อมูลจำแนกภาพเสร็จสิ้น:", json.dumps(counts, ensure_ascii=False))
    return CLS_DIR


def get_transforms(model_name: str, is_train: bool) -> transforms.Compose:
    """ชุดแปลงภาพอินพุต 224x224 (ห้าม RandomHorizontalFlip เพื่อคงทิศทางถนนไทย LHT)"""
    mean, std = NORM_STATS[model_name]  # ค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของโมเดลนั้น
    if is_train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.92, 1.08)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def build_model(model_name: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """สร้างโมเดลและปรับหัว Classification ใหม่ให้ตรงจำนวนคลาส (Transfer Learning)"""
    if model_name == "shufflenet_v2":
        model = models.shufflenet_v2_x2_0(weights=models.ShuffleNet_V2_X2_0_Weights.DEFAULT if pretrained else None)
        for p in model.parameters():
            p.requires_grad = False
        for layer in (model.stage3, model.stage4, model.conv5):  # ปลดล็อกเฉพาะชั้นท้ายให้เรียนรู้ภาพอุบัติเหตุ
            for p in layer.parameters():
                p.requires_grad = True
        model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.fc.in_features, num_classes))
        return model

    if model_name == "efficientnet_b7":
        model = models.efficientnet_b7(weights=models.EfficientNet_B7_Weights.DEFAULT if pretrained else None)
        for p in model.parameters():
            p.requires_grad = False
        for layer in list(model.features)[7:]:  # ปลดล็อกบล็อกฟีเจอร์ช่วงท้าย
            for p in layer.parameters():
                p.requires_grad = True
        model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.classifier[1].in_features, num_classes))
        return model

    if model_name == "nasnetalarge":
        model = timm.create_model("nasnetalarge", pretrained=pretrained, num_classes=num_classes, drop_rate=0.4)
        for name, p in model.named_parameters():  # ปลดล็อกเฉพาะ cell ช่วงท้ายและหัว linear
            p.requires_grad = any(name.startswith(k) for k in ("cell_16", "cell_17", "last_linear", "head"))
        return model

    raise ValueError(f"ไม่รองรับโมเดลชื่อ: {model_name}")


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """ประเมินโมเดลบน DataLoader แล้วคืนค่า (เฉลยจริง, ความน่าจะเป็นคลาส accident, พจนานุกรมเมตริก + ความเร็ว FPS)"""
    model.eval()
    all_labels = []  # เก็บเฉลยจริงของทุก batch
    all_probs = []   # เก็บความน่าจะเป็นของคลาส 1 (accident)
    infer_sec = 0.0  # เวลารวมเฉพาะช่วง forward pass ของโมเดล (วินาที)

    for images, labels in loader:
        x = images.to(device)
        t0 = time.perf_counter()
        logits = model(x)                                       # ค่าทำนายดิบก่อน softmax
        if device == "mps":
            torch.mps.synchronize()                             # รอ GPU คำนวณเสร็จจริงก่อนหยุดจับเวลา
        elif device == "cuda":
            torch.cuda.synchronize()
        infer_sec += time.perf_counter() - t0
        probs = torch.softmax(logits, dim=1)[:, 1]              # ความน่าจะเป็นของการเกิดอุบัติเหตุ (0.0-1.0)
        all_labels.append(labels.numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)                         # เฉลยจริงทั้งหมด (0=normal, 1=accident)
    y_prob = np.concatenate(all_probs)                          # ความน่าจะเป็นคลาส accident ทั้งหมด
    y_pred = (y_prob >= 0.5).astype(int)                        # ผลทำนายที่ threshold 0.5

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()  # ค่าตารางสับสน 2x2
    far = float(fp / max(1, fp + tn))                           # False Alarm Rate บนภาพจราจรปกติ
    n_samples = max(1, len(y_true))
    infer_ms = (infer_sec * 1000.0) / n_samples                 # เวลาทำนายเฉลี่ยต่อ 1 ภาพ (มิลลิวินาที)

    metrics = {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0, 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0, 4),
        "false_alarm_rate": round(far, 4),
        "inference_ms": round(infer_ms, 2),
        "fps": round(1000.0 / max(infer_ms, 1e-6), 1),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    return y_true, y_prob, metrics


def eval_one_model(model_name: str, batch_size: int = 32, device: str | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
    """โหลดไฟล์น้ำหนัก .pt ที่เทรนไว้แล้วมาวัดผลบนชุด Held-Out Test โดยไม่ต้องเทรนใหม่"""
    dev = select_device(device)
    ckpt_path = MODELS_DIR / f"{model_name}_best.pt"  # พาธไฟล์ checkpoint ของโมเดลนี้
    test_ds = datasets.ImageFolder(CLS_DIR / "test", transform=get_transforms(model_name, is_train=False))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_model(model_name, num_classes=len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    y_true, y_prob, test_metrics = evaluate_loader(model, test_loader, dev)
    test_metrics["checkpoint"] = str(ckpt_path)
    print(
        f">>> [Eval] {MODEL_DISPLAY[model_name]}: Acc={test_metrics['accuracy']:.4f} | F1={test_metrics['f1']:.4f} "
        f"| ROC-AUC={test_metrics['roc_auc']:.4f} | FAR={test_metrics['false_alarm_rate']:.4f} "
        f"| {test_metrics['inference_ms']:.2f} ms/img ({test_metrics['fps']:.1f} FPS)",
        flush=True,
    )

    del model
    if dev == "mps":
        torch.mps.empty_cache()
    elif dev == "cuda":
        torch.cuda.empty_cache()
    return test_metrics, y_true, y_prob


def train_one_model(model_name: str, epochs: int = 5, batch_size: int = 32, lr: float = 3e-4, device: str | None = None) -> tuple[dict, np.ndarray, np.ndarray]:
    """เทรนโมเดลจำแนกภาพ 1 สถาปัตยกรรม บันทึก checkpoint ที่ดีที่สุด และทดสอบบนชุด Test"""
    seed_everything(SEED)
    dev = select_device(device)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # โหลดชุดภาพ train / val / test ด้วย ImageFolder มาตรฐานของ PyTorch
    train_ds = datasets.ImageFolder(CLS_DIR / "train", transform=get_transforms(model_name, is_train=True))
    val_ds = datasets.ImageFolder(CLS_DIR / "val", transform=get_transforms(model_name, is_train=False))
    test_ds = datasets.ImageFolder(CLS_DIR / "test", transform=get_transforms(model_name, is_train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(model_name, num_classes=len(train_ds.classes), pretrained=True).to(dev)  # โมเดลที่จะเทรน
    criterion = nn.CrossEntropyLoss()                                           # ฟังก์ชันคำนวณ loss มาตรฐาน
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)  # ตัวปรับน้ำหนัก AdamW
    ckpt_path = MODELS_DIR / f"{model_name}_best.pt"                            # พาธบันทึกน้ำหนักที่ดีที่สุด

    best_val_f1 = -1.0  # เก็บค่า F1 สูงสุดบนชุด validation เพื่อเลือก checkpoint ที่ดีที่สุด
    history = []        # ประวัติ loss และ val_f1 ของแต่ละ epoch
    t_start = time.perf_counter()  # เวลาเริ่มต้นเทรนโมเดลนี้

    print(f"\n=== เริ่มเทรน {MODEL_DISPLAY[model_name]} | device={dev} | epochs={epochs} | batch={batch_size} ===", flush=True)
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        freeze_batchnorm(model)  # คงค่า BatchNorm เดิมในชั้นที่ freeze ไว้
        total_loss = 0.0         # ผลรวม training loss ของ epoch นี้

        for images, labels in train_loader:
            images, labels = images.to(dev), labels.to(dev)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)  # คำนวณ loss ระหว่างผลทำนายกับเฉลย
            loss.backward()                          # คำนวณ gradient ย้อนกลับ
            optimizer.step()                         # อัปเดตน้ำหนักโมเดล
            total_loss += float(loss.item()) * len(labels)

        train_loss = total_loss / max(1, len(train_ds))
        _, _, val_metrics = evaluate_loader(model, val_loader, dev)  # วัดผลบนชุด validation
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_acc": val_metrics["accuracy"], "val_f1": val_metrics["f1"]})

        print(
            f"[{MODEL_DISPLAY[model_name]} Ep {epoch}/{epochs} | {time.perf_counter() - t0:.0f}s] "
            f"loss={train_loss:.4f} | val_acc={val_metrics['accuracy']:.4f} | val_f1={val_metrics['f1']:.4f}",
            flush=True,
        )

        # บันทึกโมเดลเมื่อได้ค่า val_f1 สูงขึ้น
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save({"model_name": model_name, "classes": train_ds.classes, "state_dict": model.state_dict()}, ckpt_path)

    # โหลดน้ำหนักดีที่สุดกลับมาวัดผลบนชุด Held-Out Test
    best_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])
    model.to(dev)
    y_true, y_prob, test_metrics = evaluate_loader(model, test_loader, dev)
    test_metrics["checkpoint"] = str(ckpt_path)
    test_metrics["train_seconds"] = round(time.perf_counter() - t_start, 1)
    test_metrics["history"] = history
    print(
        f">>> ผลชุด Test ({MODEL_DISPLAY[model_name]}): Acc={test_metrics['accuracy']:.4f} | F1={test_metrics['f1']:.4f} "
        f"| ROC-AUC={test_metrics['roc_auc']:.4f} | FAR={test_metrics['false_alarm_rate']:.4f} | {test_metrics['fps']:.1f} FPS",
        flush=True,
    )

    # คืนหน่วยความจำ GPU หลังจบแต่ละโมเดล
    del model
    if dev == "mps":
        torch.mps.empty_cache()
    elif dev == "cuda":
        torch.cuda.empty_cache()

    return test_metrics, y_true, y_prob


def generate_pdf_report(cls_metrics: dict, preds_npz: Path, pdf_path: Path) -> None:
    """สร้างรายงาน PDF สรุปผลเทรนและกราฟเปรียบเทียบทั้งหมด (ตาราง, Bar Chart, ROC, PR, Confusion Matrix, YOLO)"""
    yolo_path = RESULTS_DIR / "yolo_metrics.json"
    yolo_metrics = json.loads(yolo_path.read_text(encoding="utf-8")) if yolo_path.exists() else {}
    preds = np.load(preds_npz) if preds_npz.exists() else None
    model_names = [m for m in ALL_MODELS if m in cls_metrics]  # รายชื่อโมเดลที่มีผลทดสอบ
    colors = ["#1D4ED8", "#0F766E", "#D97706"]                 # ชุดสีประจำแต่ละโมเดล

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(str(pdf_path)) as pdf:
        # หน้า 1: ตารางสรุปผลทุกโมเดล + กราฟแท่งเปรียบเทียบเมตริกหลัก
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.text(0.06, 0.93, "CCTV Road Accident Detection — Evaluation Summary", fontsize=16, fontweight="bold", color="#0F172A")
        if yolo_metrics:
            fps_str = f" | Speed = {yolo_metrics['inference_ms']:.2f} ms ({yolo_metrics['fps']:.1f} FPS)" if yolo_metrics.get("fps") else ""
            fig.text(
                0.06, 0.89,
                f"Stage 1 YOLO26m (Test): mAP@0.5 = {yolo_metrics['map50']:.4f} | mAP@0.5:0.95 = {yolo_metrics['map50_95']:.4f} | "
                f"P = {yolo_metrics['precision']:.4f} | R = {yolo_metrics['recall']:.4f} | F1 = {yolo_metrics['f1']:.4f}{fps_str}",
                fontsize=9.5, color="#1E293B",
            )

        ax_tbl = fig.add_axes([0.05, 0.56, 0.90, 0.28])
        ax_tbl.axis("off")
        ax_tbl.set_title("Stage 2 Image Classifier Comparison (Held-Out Test Set)", loc="left", fontsize=12, fontweight="bold")
        cols = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "FAR", "Speed"]
        rows = [
            [
                MODEL_DISPLAY[m], f"{cls_metrics[m]['accuracy']:.2%}", f"{cls_metrics[m]['precision']:.4f}",
                f"{cls_metrics[m]['recall']:.4f}", f"{cls_metrics[m]['f1']:.4f}", f"{cls_metrics[m]['roc_auc']:.4f}",
                f"{cls_metrics[m]['pr_auc']:.4f}", f"{cls_metrics[m]['false_alarm_rate']:.2%}",
                f"{cls_metrics[m].get('fps', 0):.0f} FPS" if cls_metrics[m].get("fps") else "-",
            ]
            for m in model_names
        ]
        table = ax_tbl.table(cellText=rows, colLabels=cols, colWidths=[0.17, 0.10, 0.10, 0.10, 0.10, 0.11, 0.10, 0.09, 0.13], loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(9.2)
        table.scale(1.0, 1.9)
        for (r_i, _), cell in table.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if r_i == 0:
                cell.set_facecolor("#1E293B")
                cell.set_text_props(color="white", fontweight="bold")

        ax_bar = fig.add_axes([0.08, 0.09, 0.84, 0.40])
        metric_keys = [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-Score", "f1"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]
        x = np.arange(len(metric_keys))
        bar_w = 0.25
        for i, m in enumerate(model_names):
            vals = [cls_metrics[m][k] for _, k in metric_keys]
            ax_bar.bar(x + (i - (len(model_names) - 1) / 2) * bar_w, vals, bar_w, label=MODEL_DISPLAY[m], color=colors[i % len(colors)])
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels([lbl for lbl, _ in metric_keys])
        ax_bar.set_ylim(0, 1.18)
        ax_bar.set_ylabel("Score")
        ax_bar.set_title("Metric Comparison Across 3 Architectures", fontweight="bold")
        ax_bar.legend(loc="upper center", ncol=3)
        ax_bar.grid(axis="y", ls="--", alpha=0.35)
        pdf.savefig(fig, facecolor="white")
        plt.close(fig)

        # หน้า 2: กราฟ ROC Curve และ Precision-Recall Curve ของทั้ง 3 โมเดล
        if preds is not None and "y_true" in preds:
            y_true = preds["y_true"]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
            for i, m in enumerate(model_names):
                if f"prob_{m}" not in preds:
                    continue
                prob = preds[f"prob_{m}"]
                fpr, tpr, _ = roc_curve(y_true, prob)
                ax1.plot(fpr, tpr, lw=2.2, color=colors[i % len(colors)], label=f"{MODEL_DISPLAY[m]} (AUC={cls_metrics[m]['roc_auc']:.4f})")
                prec, rec, _ = precision_recall_curve(y_true, prob)
                ax2.plot(rec, prec, lw=2.2, color=colors[i % len(colors)], label=f"{MODEL_DISPLAY[m]} (PR-AUC={cls_metrics[m]['pr_auc']:.4f})")

            ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
            ax1.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve (Accident vs Normal)")
            ax1.title.set_fontweight("bold"); ax1.grid(True, ls="--", alpha=0.35); ax1.legend(loc="lower right")

            ax2.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
            ax2.title.set_fontweight("bold"); ax2.grid(True, ls="--", alpha=0.35); ax2.legend(loc="lower left")
            plt.tight_layout()
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)

        # หน้า 3: Confusion Matrix ของแต่ละโมเดล (วางเรียงด้านข้าง)
        fig, axes = plt.subplots(1, max(1, len(model_names)), figsize=(4.5 * max(1, len(model_names)), 4.4))
        axes = [axes] if len(model_names) == 1 else list(axes)
        for ax, m in zip(axes, model_names):
            cm = np.array(cls_metrics[m]["confusion_matrix"])
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Normal", "Accident"]); ax.set_yticklabels(["Normal", "Accident"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_title(f"{MODEL_DISPLAY[m]}\nAcc={cls_metrics[m]['accuracy']:.2%} | F1={cls_metrics[m]['f1']:.4f}", fontweight="bold")
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=12, fontweight="bold", color="white" if cm[r, c] > cm.max() * 0.5 else "#111")
        plt.tight_layout()
        pdf.savefig(fig, facecolor="white")
        plt.close(fig)

        # หน้า 4: กราฟผลการเรียนรู้ YOLO26m ราย Epoch (หากมีไฟล์ results.csv)
        yolo_csv = RESULTS_DIR / "yolo_train" / "results.csv"
        if yolo_csv.exists():
            rows_csv = list(csv.DictReader(yolo_csv.open(encoding="utf-8")))
            epochs_x = [int(float(r["epoch"])) for r in rows_csv]
            fig, ax = plt.subplots(figsize=(10.5, 4.8))
            for col, lbl, col_c in (
                ("metrics/mAP50(B)", "Val mAP@0.5", "#1D4ED8"),
                ("metrics/mAP50-95(B)", "Val mAP@0.5:0.95", "#0F766E"),
                ("metrics/precision(B)", "Val Precision", "#D97706"),
                ("metrics/recall(B)", "Val Recall", "#DC2626"),
            ):
                ax.plot(epochs_x, [float(r[col]) for r in rows_csv], "o-", lw=2.0, color=col_c, label=lbl)
            if yolo_metrics.get("map50"):
                ax.axhline(yolo_metrics["map50"], color="#1D4ED8", ls=":", lw=1.6, label=f"Test mAP@0.5 ({yolo_metrics['map50']:.4f})")
            ax.set(xlabel="Epoch", ylabel="Score", ylim=(0, 1.02), title="Stage 1 YOLO26m Training Progress (LHT Zero-Flip)")
            ax.title.set_fontweight("bold"); ax.grid(True, ls="--", alpha=0.35); ax.legend(loc="lower right")
            plt.tight_layout()
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)

    print(f"สร้างรายงาน PDF เรียบร้อย: {pdf_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="เทรนและเปรียบเทียบ 3 โมเดลจำแนกภาพอุบัติเหตุ")
    parser.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=list(ALL_MODELS), help="เลือกโมเดลที่จะเทรน/ทดสอบ")
    parser.add_argument("--epochs", type=int, default=5, help="จำนวนรอบการเทรนต่อโมเดล")
    parser.add_argument("--batch-size", type=int, default=32, help="ขนาด batch (เท่ากันทุกโมเดลเพื่อควบคุมตัวแปร)")
    parser.add_argument("--lr", type=float, default=3e-4, help="ค่า learning rate")
    parser.add_argument("--device", default=None, help="ระบุอุปกรณ์ เช่น mps, cuda, cpu")
    parser.add_argument("--prepare-only", action="store_true", help="เตรียมชุดข้อมูลอย่างเดียว ยังไม่เทรน")
    parser.add_argument("--eval-only", action="store_true", help="วัดผลโมเดล .pt ที่เทรนไว้แล้วบนชุด Test และสร้าง PDF ใหม่")
    parser.add_argument("--rebuild", action="store_true", help="สร้างชุดข้อมูลใหม่ทับของเดิม")
    args = parser.parse_args()

    prepare_classifier_dataset(rebuild=args.rebuild)
    if not args.prepare_only:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        metrics_file = RESULTS_DIR / "classifier_metrics.json"
        all_metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
        preds_file = RESULTS_DIR / "classifier_predictions.npz"
        saved_preds = dict(np.load(preds_file)) if preds_file.exists() else {}

        for m_name in args.models:
            if args.eval_only:
                m_res, y_true, y_prob = eval_one_model(m_name, batch_size=args.batch_size, device=args.device)
                # คงประวัติ train_seconds และ history เดิมไว้หากมีอยู่แล้ว
                prev = all_metrics.get(m_name, {})
                for keep_k in ("train_seconds", "history"):
                    if keep_k in prev:
                        m_res[keep_k] = prev[keep_k]
            else:
                m_res, y_true, y_prob = train_one_model(m_name, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=args.device)
            all_metrics[m_name] = m_res
            saved_preds["y_true"] = y_true
            saved_preds[f"prob_{m_name}"] = y_prob.astype(np.float32)

        metrics_file.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
        np.savez_compressed(preds_file, **saved_preds)
        generate_pdf_report(all_metrics, preds_file, RESULTS_DIR / "evaluation_report.pdf")
