"""สคริปต์เทรนและเปรียบเทียบ 3 โมเดลจำแนกภาพอุบัติเหตุ (ShuffleNetV2, EfficientNet-B7, NASNet-A)"""

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="เทรนและเปรียบเทียบ 3 โมเดลจำแนกภาพอุบัติเหตุ")
    parser.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=list(ALL_MODELS), help="เลือกโมเดลที่จะเทรน/ทดสอบ")
    parser.add_argument("--epochs", type=int, default=5, help="จำนวนรอบการเทรนต่อโมเดล")
    parser.add_argument("--batch-size", type=int, default=32, help="ขนาด batch (เท่ากันทุกโมเดลเพื่อควบคุมตัวแปร)")
    parser.add_argument("--lr", type=float, default=3e-4, help="ค่า learning rate")
    parser.add_argument("--device", default=None, help="ระบุอุปกรณ์ เช่น mps, cuda, cpu")
    parser.add_argument("--prepare-only", action="store_true", help="เตรียมชุดข้อมูลอย่างเดียว ยังไม่เทรน")
    parser.add_argument("--eval-only", action="store_true", help="วัดผลโมเดล .pt ที่เทรนไว้แล้วบนชุด Test")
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
