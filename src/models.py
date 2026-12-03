"""Stage 1 YOLO26m trainer and Stage 2 models, LHT zero-flip transforms, losses, EMA, and calibration."""

from __future__ import annotations

import copy
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import models as tv_models, transforms

from src.common import STAGE2_CLASS_NAMES, load_yaml


@dataclass(frozen=True)
class ModelSpec:
    name: str  # ชื่อสถาปัตยกรรมโมเดล Stage 2
    img_size: int  # ขนาดภาพอินพุตมาตรฐานของโมเดลนั้น (px)
    vram_img_size: int  # ขนาดภาพอินพุตโหมดประหยัดหน่วยความจำ VRAM/MPS (px)
    mean: Tuple[float, float, float]  # ค่าเฉลี่ย RGB สำหรับ Normalize ตามค่า pretrain ของแต่ละโมเดล
    std: Tuple[float, float, float]  # ค่าส่วนเบี่ยงเบนมาตรฐาน RGB สำหรับ Normalize


# ตารางสเปกโมเดล Stage 2 ทั้ง 3 สถาปัตยกรรมที่ใช้ใน ensemble
MODEL_SPECS: Dict[str, ModelSpec] = {
    "shufflenet_v2_x2_0": ModelSpec("shufflenet_v2_x2_0", 224, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "efficientnet_b7": ModelSpec("efficientnet_b7", 600, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "nasnetalarge": ModelSpec("nasnetalarge", 331, 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


def get_model_spec(name: str) -> ModelSpec:
    # k: ชื่อมาตรฐานของโมเดลหลังแปลงชื่อย่อ (alias) และจัดรูปแบบตัวพิมพ์เล็ก
    k = {"shufflenet": "shufflenet_v2_x2_0", "effnet_b7": "efficientnet_b7", "nasnet": "nasnetalarge"}.get(name.strip().lower().replace("-", "_"), name.strip().lower().replace("-", "_"))
    if k not in MODEL_SPECS:
        raise ValueError(f"Unsupported model: {name}")
    return MODEL_SPECS[k]


def select_device(preferred: Optional[str] = None) -> str:
    return preferred or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Stage 1 YOLO26m Trainer (Thailand LHT Zero-Flip)
# ---------------------------------------------------------------------------

def train_stage1_yolo(
    config_path: str | Path = "configs/train_yolo26m.yaml",
    base_weights: str | Path = "models/base/yolo26m.pt",
    output_weights: str | Path = "models/stage1/yolo26m_best.pt",
    data_yaml: str | Path = "configs/accident_data.yaml",
    epochs: int = 10, imgsz: int = 640, batch: int = 8, device: Optional[str] = None,
    fliplr: float = 0.0, flipud: float = 0.0,
) -> Dict[str, Any]:
    if float(fliplr) != 0.0 or float(flipud) != 0.0:
        raise ValueError("Thailand LHT requires fliplr=0.0 and flipud=0.0.")
    # cfg: ค่าไฮเปอร์พารามิเตอร์จาก YAML, dev: อุปกรณ์ประมวลผล (cuda/mps/cpu)
    cfg, dev = load_yaml(config_path) if Path(config_path).exists() else {}, select_device(device)
    from ultralytics import YOLO

    proj, name = Path("logs/stage1_yolo26m"), f"yolo26m_6class_{imgsz}"  # proj/name: โฟลเดอร์และชื่อรอบเทรนของ Ultralytics
    res = YOLO(str(base_weights)).train(  # res: วัตถุผลลัพธ์การเทรนและเมตริกจาก YOLO
        data=str(data_yaml), epochs=int(epochs), imgsz=int(imgsz), batch=int(batch), device=dev,
        workers=0 if dev in ("mps", "cpu") else int(cfg.get("workers", 4)),
        project=str(proj.resolve()), name=name, exist_ok=True, pretrained=True,
        freeze=int(cfg.get("freeze", 10)), lr0=float(cfg.get("lr0", 0.01)), lrf=float(cfg.get("lrf", 0.01)),
        weight_decay=float(cfg.get("weight_decay", 5e-4)), seed=int(cfg.get("seed", 42)),
        fliplr=0.0, flipud=0.0, degrees=float(cfg.get("degrees", 5.0)), translate=0.1, scale=0.4,
        mosaic=float(cfg.get("mosaic", 0.8)), close_mosaic=min(3, max(1, int(epochs) // 3)), plots=True,
    )
    best_src, out_p = proj / name / "weights" / "best.pt", Path(output_weights)  # best_src/out_p: พาธน้ำหนัก best.pt ต้นทางและปลายทาง
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if best_src.exists():
        shutil.copy2(best_src, out_p)
    # summary: สรุปพารามิเตอร์และเมตริกการเทรน Stage 1 เพื่อบันทึกลง JSON
    summary = {"output_weights": str(out_p), "device": dev, "epochs": int(epochs), "fliplr": 0.0, "flipud": 0.0, "metrics": {k: round(float(v), 5) for k, v in (getattr(res, "results_dict", {}) or {}).items()}}
    (proj / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Stage 2 LHT-Safe Transforms, Datasets & Backbones
# ---------------------------------------------------------------------------

class LetterboxSquare:
    def __init__(self, size: int) -> None:
        self.size = int(size)  # ขนาดด้านสี่เหลี่ยมจัตุรัสปลายทาง (px)

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size  # w/h: กว้างและสูงของภาพเดิม
        s = self.size / float(max(w, h, 1))  # s: อัตราส่วนย่อขยายแบบคงสัดส่วนภาพไม่ให้บิดเบี้ยว
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))  # nw/nh: ขนาดใหม่หลังย่อขยาย
        dw, dh = self.size - nw, self.size - nh  # dw/dh: ขนาดขอบสีเทา (114) ที่ต้องเติมเพื่อให้ครบจัตุรัส
        return ImageOps.expand(img.resize((nw, nh), Image.BILINEAR), (dw // 2, dh // 2, dw - dw // 2, dh - dh // 2), fill=(114, 114, 114))


class LHTSafeBoxJitter:
    def __init__(self, p: float = 0.50, max_shift: float = 0.08) -> None:
        # p: โอกาสที่จะสุ่มขยับขอบภาพ, max_shift: สัดส่วนการตัดขอบสูงสุด (ไม่พลิกซ้ายขวาเพื่อคงเลนซ้ายของไทย)
        self.p, self.max_shift = float(p), float(max_shift)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        dx, dy = int(w * random.uniform(0.0, self.max_shift)), int(h * random.uniform(0.0, self.max_shift))  # dx/dy: ระยะที่สุ่มหดความกว้าง/สูงรวม
        if w - 2 * dx < 16 or h - 2 * dy < 16:
            return img
        lx, ty = random.randint(0, max(0, dx)), random.randint(0, max(0, dy))  # lx/ty: ตำแหน่งเริ่มครอปฝั่งซ้ายและด้านบน
        return img.crop((lx, ty, w - (dx - lx), h - (dy - ty)))


def build_stage2_transforms(model_name: str, is_train: bool = True, vram_saving: bool = True) -> transforms.Compose:
    """LHT-safe transforms (RandomHorizontalFlip & RandomVerticalFlip strictly forbidden)."""
    spec = get_model_spec(model_name)  # spec: สเปกขนาดภาพและค่า normalize ของโมเดลที่เลือก
    sz = spec.vram_img_size if vram_saving else spec.img_size  # sz: ขนาดภาพอินพุตที่จะใช้จริง
    if not is_train:
        return transforms.Compose([LetterboxSquare(sz), transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)])
    return transforms.Compose([
        LHTSafeBoxJitter(), LetterboxSquare(sz),
        transforms.RandomAffine(degrees=4.0, translate=(0.04, 0.04), scale=(0.92, 1.08), fill=(114, 114, 114)),
        transforms.ColorJitter(0.25, 0.25, 0.20, 0.04),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.20),
        transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std),
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.14), value="random"),
    ])


def preprocess_crop(crop_bgr: np.ndarray, model_name: str, vram_saving: bool = True) -> torch.Tensor:
    return build_stage2_transforms(model_name, False, vram_saving)(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0)


class CropDataset(Dataset):
    def __init__(self, samples: Sequence[Tuple[str | Path, int]], tf: Any) -> None:
        # samples: ลิสต์คู่ (พาธภาพ crop, รหัสคลาส 0-4), tf: ชุดแปลงภาพ (transform)
        self.samples, self.tf = [(str(p), int(y)) for p, y in samples], tf

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        p, y = self.samples[i]  # p: พาธไฟล์ภาพ, y: รหัสคลาสเฉลย
        with Image.open(p) as im:
            return self.tf(im.convert("RGB")), y


class DualViewTeacherDataset(Dataset):
    def __init__(self, samples: Sequence[Tuple[str | Path, int]], tf_a: Any, tf_b: Optional[Any] = None, teacher_logits: Optional[np.ndarray] = None) -> None:
        # samples: ลิสต์ (พาธ, คลาส), tf_a/tf_b: ชุดแปลงภาพสำหรับโมเดล A และ B ใน DML, tz: logits ของโมเดลครู (EfficientNet-B7) สำหรับ KD
        self.samples, self.tf_a, self.tf_b, self.tz = [(str(p), int(y)) for p, y in samples], tf_a, tf_b, teacher_logits

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Tuple[Any, ...]:
        p, y = self.samples[i]
        with Image.open(p) as im:
            rgb = im.convert("RGB")  # rgb: ภาพสี RGB ที่เปิดเพียงครั้งเดียวแล้วส่งให้ทั้งสอง transform
        zt = torch.tensor(self.tz[i], dtype=torch.float32) if self.tz is not None else torch.zeros(len(STAGE2_CLASS_NAMES))  # zt: เทนเซอร์ logits ของโมเดลครูประจำตัวอย่างนี้
        return (self.tf_a(rgb), self.tf_b(rgb), y, zt) if self.tf_b is not None else (self.tf_a(rgb), y, zt)


def build_stage2_model(model_name: str, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.5) -> nn.Module:
    spec = get_model_spec(model_name)
    if spec.name == "shufflenet_v2_x2_0":
        m = tv_models.shufflenet_v2_x2_0(weights=tv_models.ShuffleNet_V2_X2_0_Weights.DEFAULT if pretrained else None)  # m: โมเดล ShuffleNetV2 x2.0
        for p in m.parameters():
            p.requires_grad = False
        for mod in (m.stage3, m.stage4, m.conv5):  # ปลดล็อกเฉพาะเลเยอร์ลึกช่วงท้ายให้ปรับจูนกับภาพอุบัติเหตุ
            for p in mod.parameters():
                p.requires_grad = True
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
        return m
    if spec.name == "efficientnet_b7":
        m = tv_models.efficientnet_b7(weights=tv_models.EfficientNet_B7_Weights.DEFAULT if pretrained else None)  # m: โมเดล EfficientNet-B7 (Teacher)
        for p in m.parameters():
            p.requires_grad = False
        for layer in list(m.features)[7:]:  # ปลดล็อกเฉพาะบล็อกฟีเจอร์ช่วงท้าย (ตั้งแต่ index 7)
            for p in layer.parameters():
                p.requires_grad = True
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, num_classes))
        return m
    m = timm.create_model("nasnetalarge", pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)  # m: โมเดล NASNet-A-Large
    for n, p in m.named_parameters():  # n/p: ชื่อและพารามิเตอร์แต่ละตัว ปลดล็อกเฉพาะ cell ท้ายและหัว classification
        p.requires_grad = any(n.startswith(k) for k in ("cell_16", "cell_17", "last_linear", "head"))
    return m


def set_frozen_batchnorm_eval(model: nn.Module) -> None:
    for mod in model.modules():  # mod: แต่ละซับโมดูล หากเป็น BatchNorm ที่ถูก freeze ให้คงโหมด eval กันค่าสถิติ running mean/var เพี้ยน
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in mod.parameters(recurse=False)):
            mod.eval()


# ---------------------------------------------------------------------------
# Losses, Samplers, EMA & Calibration
# ---------------------------------------------------------------------------

def _focal_ce(logits: torch.Tensor, targets: torch.Tensor, gamma: float, ls: float) -> torch.Tensor:
    lp = F.log_softmax(logits, dim=-1)  # lp: ค่า log-probability ของแต่ละคลาส
    if targets.ndim == 2:  # กรณีเป้าหมายเป็น soft target (จาก MixUp/CutMix)
        soft = targets.to(logits.dtype) * (1.0 - ls) + (ls / logits.size(-1) if ls > 0 else 0.0)  # soft: เป้าหมายหลังทำ label smoothing
        return (-(soft * (((1.0 - lp.exp()).clamp(1e-6) ** gamma) if gamma > 0 else 1.0) * lp)).sum(-1).mean()
    ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=ls)  # ce: ค่า cross-entropy loss ของแต่ละตัวอย่าง
    if gamma <= 0:
        return ce.mean()
    pt = lp.exp().gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6)  # pt: ความน่าจะเป็นที่โมเดลทายให้คลาสเฉลย (ยิ่งต่ำยิ่งถูกคูณน้ำหนักมาก)
    return (((1.0 - pt) ** gamma) * ce).mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.gamma, self.ls = float(gamma), float(label_smoothing)  # gamma: แรงเน้นตัวอย่างทายยาก, ls: ค่า label smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _focal_ce(logits, targets, self.gamma, self.ls)


class LogitAdjustedLoss(nn.Module):
    def __init__(self, priors: Sequence[float], tau: float = 0.35, label_smoothing: float = 0.05, focal_gamma: float = 1.5) -> None:
        super().__init__()
        p = torch.tensor([max(float(v), 1e-6) for v in priors], dtype=torch.float32)  # p: จำนวนหรือความถี่ตั้งต้นของแต่ละคลาส
        self.register_buffer("offset", float(tau) * torch.log(p / p.sum()))  # offset: ค่าชดเชย logit ตามสัดส่วนคลาสเพื่อลดอคติคลาสใหญ่
        self.ls, self.gamma = float(label_smoothing), float(focal_gamma)  # ls/gamma: ค่า label smoothing และ focal gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _focal_ce(logits + self.offset.to(logits.device).unsqueeze(0), targets, self.gamma, self.ls)


def build_balanced_sampler(labels: Sequence[int], num_classes: int, power: float = 0.5) -> WeightedRandomSampler:
    cnt = np.bincount(np.asarray(labels, int), minlength=num_classes).astype(np.float64)  # cnt: จำนวนตัวอย่างของแต่ละคลาสในชุด train
    w = np.maximum(cnt, 1.0) ** (-float(power))  # w: น้ำหนักการสุ่มของแต่ละคลาส (คลาสที่มีน้อยจะได้น้ำหนักสุ่มสูงขึ้น)
    return WeightedRandomSampler(torch.tensor([w[int(y)] for y in labels], dtype=torch.double), len(labels), replacement=True)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        # ema: สำเนาโมเดลที่เก็บค่าเฉลี่ยเคลื่อนที่ของน้ำหนัก (Exponential Moving Average), decay: อัตรารักษาน้ำหนักเดิม
        self.ema, self.decay = copy.deepcopy(model).eval(), float(decay)
        for p in self.ema.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for e, m in zip(self.ema.parameters(), model.parameters()):  # e: พารามิเตอร์ EMA, m: พารามิเตอร์โมเดลปัจจุบัน
            e.data.mul_(self.decay).add_(m.data, alpha=1.0 - self.decay)
        for e, m in zip(self.ema.buffers(), model.buffers()):
            e.copy_(m)


class TemperatureScaler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))  # พารามิเตอร์ log(Temperature) ที่ปรับหาค่าเพื่อ calibrate ความมั่นใจโมเดล

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / torch.exp(self.log_t).clamp(0.15, 10.0)

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        # opt: ตัวปรับค่าเหมาะสม L-BFGS, crit: CrossEntropyLoss ใช้วัด NLL เพื่อหาอุณหภูมิ T ที่ดีที่สุด
        opt, crit = torch.optim.LBFGS([self.log_t], lr=0.1, max_iter=50), nn.CrossEntropyLoss()
        def _step() -> torch.Tensor:
            opt.zero_grad(); loss = crit(self(logits), labels); loss.backward(); return loss
        opt.step(_step)
        return float(torch.exp(self.log_t).clamp(0.15, 10.0).item())


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    if len(labels) == 0:
        return 0.0
    # conf: ค่าความมั่นใจสูงสุดที่โมเดลทาย, acc: ทายถูก(1)/ผิด(0), bins: ขอบแบ่งช่วงความมั่นใจ n_bins ช่วงสำหรับคำนวณ ECE
    conf, acc, bins = probs.max(1), (probs.argmax(1) == labels).astype(float), np.linspace(0, 1, n_bins + 1)
    return round(float(sum(
        float(np.mean(m)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
        for i in range(n_bins) for m in [((conf > bins[i]) if i else (conf >= bins[i])) & (conf <= bins[i + 1])] if np.any(m)
    )), 5)


def tune_per_class_thresholds(probs: np.ndarray, labels: np.ndarray, target_far: float = 0.02) -> Dict[str, float]:
    # taus: เกณฑ์ความมั่นใจที่เหมาะสมของแต่ละคลาส, norm: mask ตัวอย่างคลาสปกติใช้คุม False Alarm Rate (FAR)
    taus, norm = {c: 0.50 for c in STAGE2_CLASS_NAMES}, (labels == 0)
    taus[STAGE2_CLASS_NAMES[0]] = 0.0
    for ci in range(1, len(STAGE2_CLASS_NAMES)):  # ci: ดัชนีคลาสอุบัติเหตุ (1 ถึง 4)
        best_t, best_f1 = 0.50, -1.0  # best_t/best_f1: ค่า threshold และ F1 สูงสุดที่ค้นพบของคลาสนี้
        for t in np.linspace(0.25, 0.85, 25):  # t: ค่า threshold ที่ทดลองสแกนตั้งแต่ 0.25 ถึง 0.85
            pc = probs[:, ci] >= t  # pc: ตัวอย่างที่โมเดลทำนายว่าเป็นคลาส ci ณ เกณฑ์ t
            if np.any(norm) and float(np.mean(pc[norm])) > target_far:
                continue
            # tp/fp/fn: จำนวน True Positive, False Positive และ False Negative ณ เกณฑ์ t
            tp, fp, fn = int(np.sum(pc & (labels == ci))), int(np.sum(pc & (labels != ci))), int(np.sum((~pc) & (labels == ci)))
            f1 = 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0  # f1: คะแนน F1 ของคลาสนี้ที่เกณฑ์ t
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        taus[STAGE2_CLASS_NAMES[ci]] = round(best_t, 3)
    return taus
