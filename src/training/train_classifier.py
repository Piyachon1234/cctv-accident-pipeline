"""Unified Stage 2 classifier factory and trainer for EfficientNet-B7, NASNet-A,
and ShuffleNetV2 (x2_0) enforcing exact freeze rules, head replacements, input sizes,
per-model normalizations, and Left-Hand Traffic safe augmentations.

Reference: Technical Specification Section 5
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder

from src.common.constants import STAGE2_CLASS_NAMES, seed_everything, select_device
from src.common.logging_utils import load_yaml_config
from src.training.losses import (
    FocalLoss,
    TemperatureScaler,
    compute_class_weights,
    compute_ece,
    tune_per_class_thresholds,
)


@dataclass(frozen=True)
class ModelSpec:
    """Exact Stage 2 model specification per Technical Specification Section 5."""

    name: str
    img_size: int
    vram_saving_img_size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    in_features: int
    normalization_label: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "efficientnet_b7": ModelSpec(
        name="efficientnet_b7",
        img_size=600,
        vram_saving_img_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        in_features=2560,
        normalization_label="ImageNet",
    ),
    "nasnetalarge": ModelSpec(
        name="nasnetalarge",
        img_size=331,
        vram_saving_img_size=224,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        in_features=4032,
        normalization_label="TensorFlow [-1, 1]",
    ),
    "shufflenet_v2_x2_0": ModelSpec(
        name="shufflenet_v2_x2_0",
        img_size=224,
        vram_saving_img_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        in_features=2048,
        normalization_label="ImageNet",
    ),
}

MODEL_ALIASES: Dict[str, str] = {
    "efficientnet_b7": "efficientnet_b7",
    "efficientnet-b7": "efficientnet_b7",
    "nasnet": "nasnetalarge",
    "nasnet_a": "nasnetalarge",
    "nasnet-a": "nasnetalarge",
    "nasnetalarge": "nasnetalarge",
    "shufflenet": "shufflenet_v2_x2_0",
    "shufflenetv2": "shufflenet_v2_x2_0",
    "shufflenet_v2_x2_0": "shufflenet_v2_x2_0",
}


def canonical_model_name(name: str) -> str:
    """Resolve user/PDF model alias to canonical factory key."""
    key = name.strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(
            f"Unsupported Stage 2 model '{name}'. Choose from {sorted(MODEL_SPECS.keys())}"
        )
    return MODEL_ALIASES[key]


def get_model_spec(model_name: str) -> ModelSpec:
    return MODEL_SPECS[canonical_model_name(model_name)]


class LetterboxPad:
    """Aspect-ratio preserving resize + zero/gray padding to square target size."""

    def __init__(self, target_size: int, fill_color: Tuple[int, int, int] = (114, 114, 114)) -> None:
        self.target_size = int(target_size)
        self.fill_color = fill_color

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == 0 or h == 0:
            return img.resize((self.target_size, self.target_size), Image.BILINEAR)
        scale = self.target_size / max(w, h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = img.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new("RGB", (self.target_size, self.target_size), self.fill_color)
        pad_x = (self.target_size - nw) // 2
        pad_y = (self.target_size - nh) // 2
        canvas.paste(resized, (pad_x, pad_y))
        return canvas


class SimulatedBoxJitter:
    """Random slight crop shift/zoom simulating Stage 1 YOLO localization jitter."""

    def __init__(self, max_scale: float = 0.08, p: float = 0.5) -> None:
        self.max_scale = float(max_scale)
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        if w < 16 or h < 16:
            return img
        dx = int(random.uniform(-self.max_scale, self.max_scale) * w)
        dy = int(random.uniform(-self.max_scale, self.max_scale) * h)
        shrink_w = int(random.uniform(0.0, self.max_scale) * w)
        shrink_h = int(random.uniform(0.0, self.max_scale) * h)
        left = max(0, shrink_w + max(0, dx))
        top = max(0, shrink_h + max(0, dy))
        right = min(w, w - shrink_w + min(0, dx))
        bottom = min(h, h - shrink_h + min(0, dy))
        if right - left < max(8, w // 2) or bottom - top < max(8, h // 2):
            return img
        return img.crop((left, top, right, bottom))


class RandomJpegArtifacts:
    """Simulate compressed Thai CCTV / RTSP stream JPEG artifacts during training."""

    def __init__(self, p: float = 0.15, quality_range: Tuple[int, int] = (45, 90)) -> None:
        self.p = float(p)
        self.quality_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        q = random.randint(self.quality_range[0], self.quality_range[1])
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


def assert_no_horizontal_flip(transform: Any) -> None:
    """Recursively verify NO horizontal or vertical flip transforms exist (LHT constraint)."""
    forbidden = (T.RandomHorizontalFlip, T.RandomVerticalFlip)
    if isinstance(transform, forbidden):
        raise ValueError(
            f"Critical Left-Hand Traffic Violation: {type(transform).__name__} is forbidden!"
        )
    if hasattr(transform, "transforms"):
        for sub in transform.transforms:
            assert_no_horizontal_flip(sub)


def build_stage2_transforms(
    model_name: str,
    is_train: bool = True,
    vram_saving: bool = False,
    resize_mode: str = "letterbox",
    config: Optional[Dict[str, Any]] = None,
) -> T.Compose:
    """Build exact per-model Stage 2 preprocessing & LHT-safe augmentation pipeline."""
    spec = get_model_spec(model_name)
    img_size = spec.vram_saving_img_size if vram_saving else spec.img_size
    shared_cfg = (config or {}).get("shared", {})

    if bool(shared_cfg.get("horizontal_flip", False)) or bool(
        shared_cfg.get("vertical_flip", False)
    ):
        raise ValueError(
            "Critical Left-Hand Traffic Violation: horizontal_flip and vertical_flip must be false."
        )

    resize_tf = (
        LetterboxPad(img_size)
        if resize_mode == "letterbox"
        else T.Resize((img_size, img_size))
    )

    ops: List[Any] = []
    if is_train:
        jitter_p = float(shared_cfg.get("box_jitter_prob", 0.50))
        jitter_s = float(shared_cfg.get("box_jitter_scale", 0.08))
        cj_cfg = shared_cfg.get("color_jitter", {})
        blur_p = float(shared_cfg.get("gaussian_blur_prob", 0.20))
        jpeg_p = float(shared_cfg.get("jpeg_artifact_prob", 0.15))

        ops.extend(
            [
                SimulatedBoxJitter(max_scale=jitter_s, p=jitter_p),
                resize_tf,
                T.ColorJitter(
                    brightness=float(cj_cfg.get("brightness", 0.25)),
                    contrast=float(cj_cfg.get("contrast", 0.25)),
                    saturation=float(cj_cfg.get("saturation", 0.20)),
                    hue=float(cj_cfg.get("hue", 0.04)),
                ),
                T.RandomApply([T.GaussianBlur(kernel_size=3)], p=blur_p),
                RandomJpegArtifacts(p=jpeg_p),
            ]
        )
    else:
        ops.append(resize_tf)

    ops.extend(
        [
            T.ToTensor(),
            T.Normalize(mean=list(spec.mean), std=list(spec.std)),
        ]
    )
    composed = T.Compose(ops)
    assert_no_horizontal_flip(composed)
    return composed


def preprocess_crop_for_model(
    crop_bgr: np.ndarray,
    model_name: str,
    vram_saving: bool = False,
    resize_mode: str = "letterbox",
) -> torch.Tensor:
    """Convert BGR numpy crop into normalized (1, C, H, W) tensor for Stage 2 inference."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tf = build_stage2_transforms(
        model_name=model_name,
        is_train=False,
        vram_saving=vram_saving,
        resize_mode=resize_mode,
    )
    return tf(pil_img).unsqueeze(0)


def _freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


def _unfreeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = True


def build_stage2_model(
    model_name: str,
    num_classes: int = 5,
    pretrained: bool = True,
    dropout: float = 0.5,
) -> nn.Module:
    """Unified Stage 2 Model Factory enforcing exact PDF freeze & head specs."""
    canon = canonical_model_name(model_name)

    if canon == "efficientnet_b7":
        weights = tv_models.EfficientNet_B7_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b7(weights=weights)
        # Freeze model.features[:7], train model.features[7:]
        _freeze_module(model.features[:7])
        _unfreeze_module(model.features[7:])
        # Replace classifier head with nn.Sequential(nn.Dropout(0.5), nn.Linear(2560, 5))
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(2560, num_classes),
        )
        _unfreeze_module(model.classifier)
        return model

    if canon == "nasnetalarge":
        model = timm.create_model(
            "nasnetalarge",
            pretrained=pretrained,
            num_classes=num_classes,
        )
        # Ensure exact Linear(4032, num_classes) head
        if not hasattr(model, "last_linear"):
            raise AttributeError("timm nasnetalarge missing expected 'last_linear' attribute")
        in_feat = getattr(model.last_linear, "in_features", None)
        if in_feat != 4032:
            raise ValueError(f"Expected nasnetalarge last_linear.in_features=4032, got {in_feat}")
        model.last_linear = nn.Linear(4032, num_classes)

        # Freeze entire network, then unfreeze ONLY cell_16, cell_17, and last_linear
        _freeze_module(model)
        for attr in ("cell_16", "cell_17", "last_linear"):
            if not hasattr(model, attr):
                raise AttributeError(f"timm nasnetalarge missing expected attribute '{attr}'")
            _unfreeze_module(getattr(model, attr))
        return model

    if canon == "shufflenet_v2_x2_0":
        weights = tv_models.ShuffleNet_V2_X2_0_Weights.DEFAULT if pretrained else None
        model = tv_models.shufflenet_v2_x2_0(weights=weights)
        # Freeze conv1 and stage2; train stage3, stage4, conv5
        _freeze_module(model.conv1)
        _freeze_module(model.stage2)
        _unfreeze_module(model.stage3)
        _unfreeze_module(model.stage4)
        _unfreeze_module(model.conv5)
        model.fc = nn.Linear(2048, num_classes)
        _unfreeze_module(model.fc)
        return model

    raise ValueError(f"Unhandled canonical model: {canon}")  # pragma: no cover


def set_frozen_batchnorm_eval(model: nn.Module) -> int:
    """Keep BatchNorm layers with frozen parameters in eval() mode during training."""
    frozen_bn_count = 0
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
            params = list(mod.parameters())
            if params and all(not p.requires_grad for p in params):
                mod.eval()
                frozen_bn_count += 1
    return frozen_bn_count


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    freeze_bn_stats: bool = True,
    grad_clip_norm: float = 1.0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Run one training or evaluation epoch, returning (loss, logits, labels)."""
    is_train = optimizer is not None
    if is_train:
        model.train()
        if freeze_bn_stats:
            set_frozen_batchnorm_eval(model)
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    use_amp = is_train and device == "cuda" and scaler is not None
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip_norm > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad],
                            grad_clip_norm,
                        )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad],
                            grad_clip_norm,
                        )
                    optimizer.step()

            bs = int(targets.size(0))
            total_loss += float(loss.item()) * bs
            total_samples += bs
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(targets.detach().cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    logits_np = np.concatenate(all_logits, axis=0) if all_logits else np.empty((0, 5))
    labels_np = np.concatenate(all_labels, axis=0) if all_labels else np.empty((0,), dtype=int)
    return avg_loss, logits_np, labels_np


def train_classifier(
    model_name: str,
    config_path: str | Path = "configs/train_classifiers.yaml",
    data_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    vram_saving: bool = False,
    pretrained: bool = True,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    device: Optional[str] = None,
    balanced_sampler: bool = False,
    sampling_power: float = 0.5,
    label_smoothing_override: Optional[float] = None,
    loss_weight_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Train and calibrate a Stage 2 classifier on ImageFolder data/stage2_crops."""
    cfg = load_yaml_config(config_path)
    shared = cfg.get("shared", {})
    canon = canonical_model_name(model_name)
    m_cfg = cfg.get("models", {}).get(canon, {})
    spec = get_model_spec(canon)

    seed = int(shared.get("seed", 42))
    seed_everything(seed)
    dev = select_device(device)

    data_root = Path(data_dir or shared.get("data_dir", "data/stage2_crops"))
    out_root = Path(output_dir or shared.get("output_dir", "logs/stage2_classifiers")) / canon
    out_root.mkdir(parents=True, exist_ok=True)

    resize_mode = str(shared.get("crop_resize_mode", "letterbox"))
    train_tf = build_stage2_transforms(
        canon, is_train=True, vram_saving=vram_saving, resize_mode=resize_mode, config=cfg
    )
    eval_tf = build_stage2_transforms(
        canon, is_train=False, vram_saving=vram_saving, resize_mode=resize_mode, config=cfg
    )

    train_dir = data_root / "train"
    val_dir = data_root / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Expected ImageFolder train/ and val/ under {data_root}")

    train_ds = ImageFolder(str(train_dir), transform=train_tf)
    val_ds = ImageFolder(str(val_dir), transform=eval_tf)
    num_classes = len(train_ds.classes)

    batch_size = int(batch_size_override or m_cfg.get("batch_size", 16))
    epochs = int(epochs_override or m_cfg.get("epochs", 40))
    num_workers = 0 if dev in ("cpu", "mps") else int(shared.get("num_workers", 4))

    class_counts = [0] * num_classes
    for _, cls_idx in train_ds.samples:
        class_counts[cls_idx] += 1
    total_train = max(1, sum(class_counts))
    class_priors = [float(c) / float(total_train) for c in class_counts]

    sampler: Optional[WeightedRandomSampler] = None
    if balanced_sampler and len(train_ds) > 0:
        per_class_w = [
            (float(max(1, c)) ** (-float(sampling_power))) for c in class_counts
        ]
        sample_weights = torch.tensor(
            [per_class_w[cls_idx] for _, cls_idx in train_ds.samples],
            dtype=torch.double,
        )
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_ds),
            replacement=True,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(dev == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev == "cuda"),
    )

    model = build_stage2_model(
        canon,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=float(m_cfg.get("dropout", 0.5)),
    ).to(dev)
    param_info = count_parameters(model)

    effective_weight_mode = (
        loss_weight_mode
        if loss_weight_mode is not None
        else (
            "none"
            if balanced_sampler
            else (
                str(shared.get("class_weight_strategy", "effective_num"))
                if shared.get("use_class_weights", True)
                else "none"
            )
        )
    )
    if effective_weight_mode == "none":
        weights = None
    elif effective_weight_mode == "inv_sqrt":
        raw_w = np.array([1.0 / np.sqrt(max(1, c)) for c in class_counts], dtype=np.float32)
        raw_w = raw_w / max(1e-8, float(np.mean(raw_w)))
        weights = torch.tensor(raw_w, dtype=torch.float32)
    else:
        weights = compute_class_weights(class_counts, strategy=effective_weight_mode)

    label_smoothing = (
        float(label_smoothing_override)
        if label_smoothing_override is not None
        else float(shared.get("label_smoothing", 0.0))
    )
    loss_name = str(shared.get("loss", "focal")).lower()
    if loss_name == "focal":
        criterion: nn.Module = FocalLoss(
            alpha=weights,
            gamma=float(shared.get("focal_gamma", 2.0)),
            label_smoothing=label_smoothing,
        )
    else:
        criterion = nn.CrossEntropyLoss(
            weight=weights.to(dev) if weights is not None else None,
            label_smoothing=label_smoothing,
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(m_cfg.get("lr", 3e-4)),
        weight_decay=float(m_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda") if (dev == "cuda" and shared.get("use_amp", True)) else None

    best_macro_f1 = -1.0
    best_val_logits = None
    best_val_labels = None
    patience = int(shared.get("early_stopping_patience", 10))
    no_improve = 0
    history: List[Dict[str, Any]] = []
    ckpt_path = out_root / f"{canon}_best.pt"

    for epoch in range(1, epochs + 1):
        tr_loss, tr_logits, tr_labels = _run_epoch(
            model,
            train_loader,
            criterion,
            device=dev,
            optimizer=optimizer,
            scaler=scaler,
            freeze_bn_stats=bool(shared.get("freeze_bn_stats", True)),
            grad_clip_norm=float(shared.get("grad_clip_norm", 1.0)),
        )
        val_loss, val_logits, val_labels = _run_epoch(
            model, val_loader, criterion, device=dev, optimizer=None
        )
        scheduler.step()

        tr_preds = np.argmax(tr_logits, axis=1) if len(tr_logits) else np.array([])
        val_preds = np.argmax(val_logits, axis=1) if len(val_logits) else np.array([])
        val_acc = float(np.mean(val_preds == val_labels)) if len(val_labels) else 0.0
        val_f1 = (
            float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
            if len(val_labels)
            else 0.0
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "val_macro_f1": round(val_f1, 5),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        print(
            f"[{canon}] Epoch {epoch:02d}/{epochs} | tr_loss={tr_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}",
            flush=True,
        )

        if val_f1 > best_macro_f1:
            best_macro_f1 = val_f1
            best_val_logits = val_logits
            best_val_labels = val_labels
            no_improve = 0
            torch.save(
                {
                    "model_name": canon,
                    "state_dict": model.state_dict(),
                    "class_names": train_ds.classes,
                    "num_classes": num_classes,
                    "img_size": spec.vram_saving_img_size if vram_saving else spec.img_size,
                    "vram_saving": vram_saving,
                    "mean": list(spec.mean),
                    "std": list(spec.std),
                    "resize_mode": resize_mode,
                    "best_val_macro_f1": best_macro_f1,
                    "class_counts": class_counts,
                    "class_priors": class_priors,
                    "balanced_sampler": balanced_sampler,
                    "sampling_power": float(sampling_power),
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Post-hoc calibration & threshold tuning on best checkpoint's val logits
    temperature = 1.0
    ece_before = 0.0
    ece_after = 0.0
    per_class_tau = {c: 0.50 for c in train_ds.classes}
    per_class_tau[train_ds.classes[0]] = 0.0

    if best_val_logits is not None and best_val_labels is not None and len(best_val_labels) > 0:
        logits_t = torch.tensor(best_val_logits, dtype=torch.float32)
        labels_t = torch.tensor(best_val_labels, dtype=torch.long)
        probs_before = torch.softmax(logits_t, dim=-1).numpy()
        ece_before = compute_ece(probs_before, best_val_labels)

        if shared.get("calibrate_temperature", True):
            temp_scaler = TemperatureScaler()
            temperature = temp_scaler.fit(logits_t, labels_t)
            with torch.no_grad():
                probs_after = torch.softmax(temp_scaler(logits_t), dim=-1).numpy()
        else:
            probs_after = probs_before
        ece_after = compute_ece(probs_after, best_val_labels)

        per_class_tau = tune_per_class_thresholds(
            probs_after,
            best_val_labels,
            class_names=train_ds.classes,
            target_far=float(shared.get("target_far_for_thresholds", 0.02)),
        )

        # Update saved checkpoint with calibration metadata
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        ckpt["temperature"] = temperature
        ckpt["per_class_thresholds"] = per_class_tau
        torch.save(ckpt, ckpt_path)

    # Save history CSV and summary JSON
    hist_csv = out_root / "training_history.csv"
    if history:
        with hist_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    summary = {
        "model_name": canon,
        "device": dev,
        "img_size": spec.vram_saving_img_size if vram_saving else spec.img_size,
        "normalization": spec.normalization_label,
        "mean": list(spec.mean),
        "std": list(spec.std),
        "resize_mode": resize_mode,
        "params": param_info,
        "class_counts": class_counts,
        "class_priors": [round(p, 6) for p in class_priors],
        "balanced_sampler": balanced_sampler,
        "sampling_power": float(sampling_power),
        "label_smoothing": label_smoothing,
        "loss_weight_mode": effective_weight_mode,
        "best_val_macro_f1": round(best_macro_f1, 5),
        "temperature": round(temperature, 4),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
        "per_class_thresholds": per_class_tau,
        "checkpoint_path": str(ckpt_path),
    }
    (out_root / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:  # pragma: no cover - CLI wrapper
    parser = argparse.ArgumentParser(
        description="Unified Stage 2 classifier trainer (EfficientNet-B7, NASNet-A, ShuffleNetV2)."
    )
    parser.add_argument(
        "--model",
        default="all",
        help="Model to train: efficientnet_b7 | nasnetalarge | shufflenet_v2_x2_0 | all",
    )
    parser.add_argument("--config", default="configs/train_classifiers.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--vram-saving", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--sampling-power", type=float, default=0.5)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--loss-weight-mode", default=None)
    args = parser.parse_args()

    targets = (
        list(MODEL_SPECS.keys())
        if args.model.lower() == "all"
        else [canonical_model_name(args.model)]
    )
    results = {}
    for m_name in targets:
        results[m_name] = train_classifier(
            model_name=m_name,
            config_path=args.config,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            vram_saving=args.vram_saving,
            pretrained=not args.no_pretrained,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            device=args.device,
            balanced_sampler=args.balanced_sampler,
            sampling_power=args.sampling_power,
            label_smoothing_override=args.label_smoothing,
            loss_weight_mode=args.loss_weight_mode,
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
