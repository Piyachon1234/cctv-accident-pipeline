"""Stage 2 model specs, LHT-safe transforms, Focal/LogitAdjusted losses, EMA, and calibration."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import models as tv_models
from torchvision import transforms

from src.common.config import STAGE2_CLASS_NAMES


@dataclass(frozen=True)
class ModelSpec:
    name: str
    img_size: int
    vram_img_size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]


MODEL_SPECS: Dict[str, ModelSpec] = {
    "shufflenet_v2_x2_0": ModelSpec("shufflenet_v2_x2_0", 224, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "efficientnet_b7": ModelSpec("efficientnet_b7", 600, 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "nasnetalarge": ModelSpec("nasnetalarge", 331, 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


def get_model_spec(name: str) -> ModelSpec:
    key = name.strip().lower().replace("-", "_")
    aliases = {"shufflenet": "shufflenet_v2_x2_0", "effnet_b7": "efficientnet_b7", "nasnet": "nasnetalarge"}
    key = aliases.get(key, key)
    if key not in MODEL_SPECS:
        raise ValueError(f"Unsupported Stage 2 model: {name}. Choose from {list(MODEL_SPECS)}")
    return MODEL_SPECS[key]


def select_device(preferred: Optional[str] = None) -> str:
    if preferred:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Thailand Left-Hand Traffic (LHT) Safe Preprocessing & Datasets
# ---------------------------------------------------------------------------

class LetterboxSquare:
    """Resize preserving aspect ratio and pad to square (no horizontal/vertical flip)."""

    def __init__(self, size: int, fill: Tuple[int, int, int] = (114, 114, 114)) -> None:
        self.size = int(size)
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.size / float(max(w, h, 1))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = img.resize((nw, nh), Image.BILINEAR)
        dw, dh = self.size - nw, self.size - nh
        return ImageOps.expand(resized, (dw // 2, dh // 2, dw - dw // 2, dh - dh // 2), fill=self.fill)


class LHTSafeBoxJitter:
    """Small random crop shift simulating Stage 1 YOLO localization jitter (never flips)."""

    def __init__(self, p: float = 0.50, max_shift: float = 0.08) -> None:
        self.p = float(p)
        self.max_shift = float(max_shift)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        w, h = img.size
        dx, dy = int(w * random.uniform(0.0, self.max_shift)), int(h * random.uniform(0.0, self.max_shift))
        if w - 2 * dx < 16 or h - 2 * dy < 16:
            return img
        left = random.randint(0, max(0, dx))
        top = random.randint(0, max(0, dy))
        return img.crop((left, top, w - (dx - left), h - (dy - top)))


def build_stage2_transforms(
    model_name: str,
    is_train: bool = True,
    vram_saving: bool = True,
    img_size_override: Optional[int] = None,
) -> transforms.Compose:
    """Build LHT-safe transforms (RandomHorizontalFlip & RandomVerticalFlip strictly forbidden)."""
    spec = get_model_spec(model_name)
    size = int(img_size_override or (spec.vram_img_size if vram_saving else spec.img_size))
    ops: List[Any] = []
    if is_train:
        ops.extend([
            LHTSafeBoxJitter(p=0.50, max_shift=0.08),
            LetterboxSquare(size),
            transforms.RandomAffine(degrees=4.0, translate=(0.04, 0.04), scale=(0.92, 1.08), fill=(114, 114, 114)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.20),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec.mean, std=spec.std),
            transforms.RandomErasing(p=0.20, scale=(0.02, 0.14), value="random"),
        ])
    else:
        ops.extend([
            LetterboxSquare(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec.mean, std=spec.std),
        ])
    return transforms.Compose(ops)


def preprocess_crop_for_model(
    crop_bgr: np.ndarray, model_name: str, vram_saving: bool = True, img_size_override: Optional[int] = None
) -> torch.Tensor:
    pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    tf = build_stage2_transforms(model_name, is_train=False, vram_saving=vram_saving, img_size_override=img_size_override)
    return tf(pil).unsqueeze(0)


class CropDataset(Dataset):
    def __init__(self, samples: Sequence[Tuple[str | Path, int]], transform: Any) -> None:
        self.samples = [(str(p), int(y)) for p, y in samples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        return self.transform(rgb), label


class DualViewTeacherDataset(Dataset):
    """Emits synchronized views for DML peer architectures + optional offline teacher logits."""

    def __init__(
        self,
        samples: Sequence[Tuple[str | Path, int]],
        transform_a: Any,
        transform_b: Optional[Any] = None,
        teacher_logits: Optional[np.ndarray] = None,
    ) -> None:
        self.samples = [(str(p), int(y)) for p, y in samples]
        self.transform_a = transform_a
        self.transform_b = transform_b
        self.teacher_logits = teacher_logits

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Any, ...]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        xa = self.transform_a(rgb)
        zt = torch.tensor(self.teacher_logits[idx], dtype=torch.float32) if self.teacher_logits is not None else torch.zeros(len(STAGE2_CLASS_NAMES))
        if self.transform_b is not None:
            return xa, self.transform_b(rgb), label, zt
        return xa, label, zt


# ---------------------------------------------------------------------------
# Stage 2 Backbone Builders & Freezing
# ---------------------------------------------------------------------------

def build_stage2_model(
    model_name: str, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.5
) -> nn.Module:
    """Build ShuffleNetV2 x2.0, EfficientNet-B7, or NASNet-A with selective transfer-learning freeze."""
    spec = get_model_spec(model_name)
    if spec.name == "shufflenet_v2_x2_0":
        w = tv_models.ShuffleNet_V2_X2_0_Weights.DEFAULT if pretrained else None
        model = tv_models.shufflenet_v2_x2_0(weights=w)
        for p in model.parameters():
            p.requires_grad = False
        for mod in (model.stage3, model.stage4, model.conv5):
            for p in mod.parameters():
                p.requires_grad = True
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        return model

    if spec.name == "efficientnet_b7":
        w = tv_models.EfficientNet_B7_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b7(weights=w)
        for p in model.parameters():
            p.requires_grad = False
        for layer in list(model.features)[7:]:
            for p in layer.parameters():
                p.requires_grad = True
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        return model

    # nasnetalarge (timm)
    model = timm.create_model("nasnetalarge", pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)
    for p in model.parameters():
        p.requires_grad = False
    unfreeze_prefixes = ("cell_16", "cell_17", "last_linear", "head")
    for n, p in model.named_parameters():
        if any(n.startswith(pref) for pref in unfreeze_prefixes):
            p.requires_grad = True
    return model


def set_frozen_batchnorm_eval(model: nn.Module) -> None:
    """Keep BatchNorm layers with frozen parameters in eval() mode to prevent running-stat drift."""
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            params = list(mod.parameters(recurse=False))
            if not params or not any(p.requires_grad for p in params):
                mod.eval()


# ---------------------------------------------------------------------------
# Losses, Samplers, EMA & Calibration
# ---------------------------------------------------------------------------

def _focal_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float,
    label_smoothing: float,
    weight: Optional[torch.Tensor],
) -> torch.Tensor:
    log_p = F.log_softmax(logits, dim=-1)
    probs = log_p.exp()
    if targets.ndim == 2:
        soft = targets.to(logits.dtype)
        if label_smoothing > 0.0:
            soft = soft * (1.0 - label_smoothing) + label_smoothing / logits.size(-1)
        focal = ((1.0 - probs).clamp(min=1e-6) ** gamma) if gamma > 0.0 else 1.0
        loss = -(soft * focal * log_p)
        if weight is not None:
            loss = loss * weight.to(logits.device).unsqueeze(0)
        return loss.sum(dim=-1).mean()

    ce = F.cross_entropy(logits, targets, weight=weight.to(logits.device) if weight is not None else None, reduction="none", label_smoothing=label_smoothing)
    if gamma <= 0.0:
        return ce.mean()
    pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6)
    return (((1.0 - pt) ** gamma) * ce).mean()


class FocalLoss(nn.Module):
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha.float() if alpha is not None else None)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _focal_ce_loss(logits, targets, self.gamma, self.label_smoothing, self.alpha)


class LogitAdjustedLoss(nn.Module):
    def __init__(
        self,
        class_priors: Sequence[float],
        tau: float = 0.35,
        label_smoothing: float = 0.05,
        focal_gamma: float = 1.5,
        weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        priors = torch.tensor([max(float(p), 1e-6) for p in class_priors], dtype=torch.float32)
        priors = priors / priors.sum()
        self.register_buffer("logit_offset", float(tau) * torch.log(priors))
        self.register_buffer("weight", weight.float() if weight is not None else None)
        self.label_smoothing = float(label_smoothing)
        self.focal_gamma = float(focal_gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _focal_ce_loss(
            logits + self.logit_offset.to(logits.device).unsqueeze(0),
            targets, self.focal_gamma, self.label_smoothing, self.weight,
        )


def build_balanced_sampler(labels: Sequence[int], num_classes: int, sampling_power: float = 0.5) -> WeightedRandomSampler:
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(np.float64)
    per_cls = np.maximum(counts, 1.0) ** (-float(sampling_power))
    weights = torch.tensor([per_cls[int(y)] for y in labels], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(labels), replacement=True)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.992) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = float(decay)
        for p in self.ema.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for ep, mp in zip(self.ema.parameters(), model.parameters()):
            ep.data.mul_(d).add_(mp.data, alpha=1.0 - d)
        for eb, mb in zip(self.ema.buffers(), model.buffers()):
            eb.copy_(mb)


class TemperatureScaler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_t).clamp(0.15, 10.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / torch.exp(self.log_t).clamp(0.15, 10.0)

    def fit(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        opt = torch.optim.LBFGS([self.log_t], lr=0.1, max_iter=50)
        crit = nn.CrossEntropyLoss()

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            loss = crit(self.forward(logits), labels)
            loss.backward()
            return loss

        opt.step(_closure)
        return self.temperature


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    if len(labels) == 0:
        return 0.0
    conf = probs.max(axis=1)
    acc = (probs.argmax(axis=1) == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return round(float(ece), 5)


def tune_per_class_thresholds(
    probs: np.ndarray, labels: np.ndarray, class_names: Sequence[str] = STAGE2_CLASS_NAMES, target_far: float = 0.02
) -> Dict[str, float]:
    """Tune accident class thresholds on validation probabilities while capping normal FAR."""
    taus = {c: 0.50 for c in class_names}
    taus[class_names[0]] = 0.0
    normal_mask = labels == 0
    for c_idx in range(1, len(class_names)):
        best_tau, best_f1 = 0.50, -1.0
        for tau in np.linspace(0.25, 0.85, 25):
            pred_c = probs[:, c_idx] >= tau
            far = float(np.mean(pred_c[normal_mask])) if np.any(normal_mask) else 0.0
            if far > target_far:
                continue
            tp = int(np.sum(pred_c & (labels == c_idx)))
            fp = int(np.sum(pred_c & (labels != c_idx)))
            fn = int(np.sum((~pred_c) & (labels == c_idx)))
            f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_tau = f1, float(tau)
        taus[class_names[c_idx]] = round(best_tau, 3)
    return taus
