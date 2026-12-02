"""Leakage-free Stratified Group K-Fold Cross-Validation, Hyperparameter Tuning,
and Retraining Pipeline for Stage 2 Accident Classifiers.

Guarantees:
1. Strict group isolation by ``video_id`` (via ``StratifiedGroupKFold``) so frames from
   the same CCTV clip never appear in both train and validation of any fold.
2. Zero held-out test leakage: ``data/stage2_crops/test`` is excluded from all CV folds,
   hyperparameter selection, temperature scaling, ensemble weight fitting, and threshold
   tuning, and evaluated strictly once at the end.
3. Auxiliary data safety: ``ctx40`` wider-context crops are admitted into a fold's train
   set ONLY when their parent ``video_id`` belongs to that fold's train videos; synthetic
   CARLA clips are strictly train-only.
4. Thailand Left-Hand Traffic (LHT) preservation: horizontal/vertical flips remain forbidden.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.common.constants import (
    IMAGE_EXTENSIONS,
    STAGE2_CLASS_NAMES,
    STAGE2_NAME_TO_IDX,
    seed_everything,
    select_device,
)
from src.common.provenance import (
    build_model_provenance_stamp,
    resolve_manifest_sample_id,
    sha256_file,
)
from src.evaluation.benchmark import compute_stage2_metrics
from src.training.losses import TemperatureScaler, tune_per_class_thresholds
from src.training.train_classifier import (
    CropListDataset,
    build_stage2_model,
    build_stage2_transforms,
    canonical_model_name,
    train_classifier_on_samples,
)


@dataclass(frozen=True)
class CropRecord:
    """Single Stage 2 crop paired with its class index and parent video_id group."""

    path: str
    class_idx: int
    video_id: str
    origin_split: str  # train | val | test | aux_ctx40 | aux_carla


_resolve_sample_id = resolve_manifest_sample_id


def build_leakage_free_cv_pool(
    stage2_dir: str | Path = "data/stage2_crops",
    v4_train_dir: Optional[str | Path] = "data/stage2_crops_v4/train",
    manifest_path: str | Path = "data/cleaned/manifest.jsonl",
) -> Dict[str, Any]:
    """Load real (train+val) crops with exact video_id groups plus fold-safe aux pools.

    Verifies zero video_id overlap between the CV pool (train+val) and held-out test.
    """
    manifest_map: Dict[str, Dict[str, Any]] = {}
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            manifest_map[str(rec["sample_id"])] = rec

    stage2_root = Path(stage2_dir)
    pool: List[CropRecord] = []
    test_video_ids: set[str] = set()
    pool_video_ids: set[str] = set()
    unmatched: List[str] = []

    for split in ("train", "val", "test"):
        split_dir = stage2_root / split
        if not split_dir.exists():
            continue
        for cls_name in STAGE2_CLASS_NAMES:
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                continue
            cls_idx = STAGE2_NAME_TO_IDX[cls_name]
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                sid = _resolve_sample_id(f.name, manifest_map)
                if sid is None:
                    unmatched.append(str(f))
                    continue
                vid = str(manifest_map[sid]["video_id"])
                if split == "test":
                    test_video_ids.add(vid)
                else:
                    pool_video_ids.add(vid)
                    pool.append(CropRecord(str(f), cls_idx, vid, split))

    if unmatched:
        raise ValueError(
            f"Found {len(unmatched)} crops without manifest video_id mapping, e.g. {unmatched[:3]}"
        )
    leak = pool_video_ids & test_video_ids
    if leak:
        raise ValueError(
            f"CRITICAL LEAKAGE: {len(leak)} video_ids appear in both train+val pool and test!"
        )

    # Index train-only auxiliary pools (ctx40 matched by parent video_id; CARLA synthetic train-only)
    ctx40_by_video: Dict[str, List[Tuple[str, int]]] = {}
    carla_samples: List[Tuple[str, int]] = []
    if v4_train_dir is not None and Path(v4_train_dir).exists():
        v4_root = Path(v4_train_dir)
        for cls_name in STAGE2_CLASS_NAMES:
            cls_dir = v4_root / cls_name
            if not cls_dir.is_dir():
                continue
            cls_idx = STAGE2_NAME_TO_IDX[cls_name]
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if f.name.startswith("carla_"):
                    carla_samples.append((str(f), cls_idx))
                elif f.name.startswith("ctx40_"):
                    sid = _resolve_sample_id(f.name, manifest_map)
                    if sid is not None:
                        vid = str(manifest_map[sid]["video_id"])
                        if vid not in test_video_ids:
                            ctx40_by_video.setdefault(vid, []).append((str(f), cls_idx))

    return {
        "pool": pool,
        "pool_video_ids": pool_video_ids,
        "test_video_ids": test_video_ids,
        "ctx40_by_video": ctx40_by_video,
        "carla_samples": carla_samples,
    }


def make_stratified_group_folds(
    pool: Sequence[CropRecord],
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build verified zero-leakage StratifiedGroupKFold indices grouped by video_id."""
    y = np.array([r.class_idx for r in pool], dtype=int)
    groups = np.array([r.video_id for r in pool], dtype=object)
    sgkf = StratifiedGroupKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(pool)), y, groups)):
        tr_vids = set(groups[tr_idx].tolist())
        va_vids = set(groups[va_idx].tolist())
        if tr_vids & va_vids:
            raise AssertionError(f"Fold {fold_idx} video leakage detected!")
        folds.append((tr_idx, va_idx))
    return folds


def assemble_fold_samples(
    pool: Sequence[CropRecord],
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    aux_mode: str = "ctx40_only",
    ctx40_by_video: Optional[Dict[str, List[Tuple[str, int]]]] = None,
    carla_samples: Optional[Sequence[Tuple[str, int]]] = None,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """Assemble strictly leak-free (train_samples, val_samples) for one CV fold."""
    train_samples: List[Tuple[str, int]] = [(pool[i].path, pool[i].class_idx) for i in tr_idx]
    val_samples: List[Tuple[str, int]] = [(pool[i].path, pool[i].class_idx) for i in va_idx]

    tr_vids = {pool[i].video_id for i in tr_idx}
    va_vids = {pool[i].video_id for i in va_idx}
    assert not (tr_vids & va_vids), "Train and val video_ids must be strictly disjoint"

    if aux_mode in ("ctx40_only", "ctx40_carla") and ctx40_by_video:
        for vid in sorted(tr_vids):
            if vid in ctx40_by_video:
                train_samples.extend(ctx40_by_video[vid])
    if aux_mode == "ctx40_carla" and carla_samples:
        train_samples.extend(carla_samples)

    return train_samples, val_samples


def get_tuning_candidates() -> List[Dict[str, Any]]:
    """Curated, hypothesis-driven hyperparameter candidates for Stage 2 CV tuning."""
    reg_base: Dict[str, Any] = {
        "loss_type": "ce",
        "focal_gamma": 0.0,
        "logit_adj_tau": 0.0,
        "label_smoothing": 0.08,
        "loss_weight_mode": "none",
        "balanced_sampler": True,
        "sampling_power": 0.35,
        "lr": 4e-4,
        "backbone_lr_mult": 0.4,
        "weight_decay": 1.5e-2,
        "warmup_epochs": 1,
        "mixup_alpha": 0.25,
        "affine_degrees": 4.0,
        "random_erasing_prob": 0.20,
        "ema_decay": 0.992,
        "head_dropout_p": 0.25,
    }
    return [
        {
            "name": "C0_v4_baseline",
            "description": "Exact V4 baseline recipe (Focal g=2, wd=1e-4, no Mixup/EMA/warmup, ctx40+CARLA)",
            "aux_mode": "ctx40_carla",
            "loss_type": "focal",
            "focal_gamma": 2.0,
            "logit_adj_tau": 0.0,
            "label_smoothing": 0.05,
            "loss_weight_mode": "none",
            "balanced_sampler": True,
            "sampling_power": 0.50,
            "lr": 5e-4,
            "backbone_lr_mult": 1.0,
            "weight_decay": 1e-4,
            "warmup_epochs": 0,
            "mixup_alpha": 0.0,
            "affine_degrees": 0.0,
            "random_erasing_prob": 0.0,
            "ema_decay": 0.0,
            "head_dropout_p": 0.0,
        },
        {
            **reg_base,
            "name": "C1_reg_ce_real_only",
            "description": "Strong reg (wd=1.5e-2, Mixup, LHT-Affine, Erasing, EMA, warmup, diff-LR) + mild sampler CE on real_only",
            "aux_mode": "real_only",
        },
        {
            **reg_base,
            "name": "C2_reg_ce_ctx40_only",
            "description": "Strong reg + mild sampler CE on real + fold-matched ctx40 wide crops (no CARLA)",
            "aux_mode": "ctx40_only",
        },
        {
            **reg_base,
            "name": "C3_logit_adj_ctx40",
            "description": "Logit-Adjusted CE (tau=0.55, no sampler repetition) + strong reg on real + fold-matched ctx40",
            "aux_mode": "ctx40_only",
            "loss_type": "logit_adjusted",
            "logit_adj_tau": 0.55,
            "label_smoothing": 0.06,
            "balanced_sampler": False,
            "sampling_power": 0.0,
        },
        {
            **reg_base,
            "name": "C4_logit_adj_focal_carla",
            "description": "Logit-Adjusted mild Focal (tau=0.45, g=1.0) + mild sampler (0.25) + strong reg on ctx40+CARLA",
            "aux_mode": "ctx40_carla",
            "loss_type": "logit_adjusted",
            "focal_gamma": 1.0,
            "logit_adj_tau": 0.45,
            "label_smoothing": 0.05,
            "sampling_power": 0.25,
            "lr": 3.5e-4,
            "backbone_lr_mult": 0.35,
            "weight_decay": 2.0e-2,
            "mixup_alpha": 0.20,
        },
    ]


def get_fine_tuning_candidates() -> List[Dict[str, Any]]:
    """Round-2 targeted hyperparameter refinements around the Round-1 winning C0 paradigm."""
    base = dict(get_tuning_candidates()[0])  # C0_v4_baseline
    return [
        {
            **base,
            "name": "F1_c0_wd_ema_warmup",
            "description": "C0 + AdamW wd=5e-3 + 1-ep warmup + EMA(0.992)",
            "weight_decay": 5e-3,
            "warmup_epochs": 1,
            "ema_decay": 0.992,
        },
        {
            **base,
            "name": "F2_focal15_wd_ema_drop",
            "description": "Focal g=1.5 + sp=0.45 + lr=6e-4 (bb=0.8) + wd=5e-3 + EMA + drop=0.15 + erasing=0.10",
            "focal_gamma": 1.5,
            "sampling_power": 0.45,
            "lr": 6e-4,
            "backbone_lr_mult": 0.8,
            "weight_decay": 5e-3,
            "warmup_epochs": 1,
            "ema_decay": 0.992,
            "head_dropout_p": 0.15,
            "random_erasing_prob": 0.10,
        },
        {
            **base,
            "name": "F3_ce_sp45_wd_ema_affine",
            "description": "Smooth CE (ls=0.05) + sp=0.45 + lr=5e-4 (bb=0.8) + wd=5e-3 + EMA + drop=0.15 + LHT-affine=3",
            "loss_type": "ce",
            "focal_gamma": 0.0,
            "sampling_power": 0.45,
            "lr": 5e-4,
            "backbone_lr_mult": 0.8,
            "weight_decay": 5e-3,
            "warmup_epochs": 1,
            "ema_decay": 0.992,
            "head_dropout_p": 0.15,
            "affine_degrees": 3.0,
        },
    ]


def _probs_from_logits(
    logits: np.ndarray,
    temperature: float = 1.0,
    prior_offsets: Optional[np.ndarray] = None,
) -> np.ndarray:
    scaled = logits / max(float(temperature), 0.05)
    if prior_offsets is not None:
        scaled = scaled + prior_offsets[None, :]
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_v = np.exp(scaled)
    return exp_v / np.maximum(1e-12, np.sum(exp_v, axis=1, keepdims=True))


def fit_oof_prior_offsets_nested(
    oof_probs: np.ndarray,
    oof_labels: np.ndarray,
    fold_ids: np.ndarray,
    max_far: float = 0.018,
) -> Dict[str, Any]:
    """Coordinate-search conservative prior log-offsets strictly on OOF with nested fold check.

    Uses nested group-CV (tuning offsets on 4 folds, evaluating on the held-out 5th fold)
    to verify offsets genuinely generalize before applying them.
    """
    log_p = np.log(np.clip(oof_probs, 1e-7, 1.0))
    normal_mask = oof_labels == 0

    def _objective(offsets: np.ndarray, mask: np.ndarray) -> Tuple[float, float, float, float]:
        sub_lp = log_p[mask] + offsets[None, :]
        preds = np.argmax(sub_lp, axis=1)
        y = oof_labels[mask]
        acc = float(accuracy_score(y, preds))
        mf1 = float(f1_score(y, preds, average="macro", zero_division=0))
        nm = y == 0
        far = float(np.mean(preds[nm] != 0)) if np.any(nm) else 0.0
        far_pen = max(0.0, far - max_far) * 4.0
        reg_pen = 0.015 * float(np.sum(offsets ** 2))
        return mf1 + 0.45 * acc - far_pen - reg_pen, acc, mf1, far

    def _fit_on_mask(mask: np.ndarray) -> np.ndarray:
        offs = np.zeros(5, dtype=np.float64)
        grid = np.linspace(-0.35, 0.55, 19)
        for _ in range(3):
            for c in range(1, 5):  # keep class 0 anchor at 0.0
                best_val = offs[c]
                best_sc = _objective(offs, mask)[0]
                for g in grid:
                    cand = offs.copy()
                    cand[c] = float(g)
                    sc = _objective(cand, mask)[0]
                    if sc > best_sc + 1e-6:
                        best_sc = sc
                        best_val = float(g)
                offs[c] = best_val
        return offs

    # Nested CV validation of offset tuning
    unique_folds = sorted(set(int(f) for f in fold_ids))
    nested_preds = np.zeros_like(oof_labels)
    raw_preds = np.argmax(log_p, axis=1)
    for f in unique_folds:
        tr_m = fold_ids != f
        va_m = fold_ids == f
        fold_offs = _fit_on_mask(tr_m)
        nested_preds[va_m] = np.argmax(log_p[va_m] + fold_offs[None, :], axis=1)

    raw_acc = float(accuracy_score(oof_labels, raw_preds))
    raw_mf1 = float(f1_score(oof_labels, raw_preds, average="macro", zero_division=0))
    raw_far = float(np.mean(raw_preds[normal_mask] != 0)) if np.any(normal_mask) else 0.0

    nested_acc = float(accuracy_score(oof_labels, nested_preds))
    nested_mf1 = float(f1_score(oof_labels, nested_preds, average="macro", zero_division=0))
    nested_far = float(np.mean(nested_preds[normal_mask] != 0)) if np.any(normal_mask) else 0.0

    # Only adopt non-zero offsets if nested OOF actually improves!
    if (nested_mf1 + 0.45 * nested_acc) > (raw_mf1 + 0.45 * raw_acc) and nested_far <= max(max_far, raw_far + 0.004):
        final_offsets = _fit_on_mask(np.ones(len(oof_labels), dtype=bool))
        adopted = True
    else:
        final_offsets = np.zeros(5, dtype=np.float64)
        adopted = False

    return {
        "adopted": adopted,
        "offsets": [round(float(x), 4) for x in final_offsets],
        "offsets_by_class": {c: round(float(final_offsets[i]), 4) for i, c in enumerate(STAGE2_CLASS_NAMES)},
        "oof_raw": {"accuracy": round(raw_acc, 5), "macro_f1": round(raw_mf1, 5), "far": round(raw_far, 5)},
        "oof_nested_cv": {"accuracy": round(nested_acc, 5), "macro_f1": round(nested_mf1, 5), "far": round(nested_far, 5)},
    }


def predict_logits_on_dataset(
    checkpoint_path: str | Path,
    dataset_samples: Sequence[Tuple[str | Path, int]],
    device: str = "mps",
    batch_size: int = 64,
    lht_tta: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run inference for a saved Stage 2 checkpoint on an explicit sample list.

    If ``lht_tta=True``, averages logits across two Left-Hand-Traffic-safe views
    (original crop + 92% center zoom, ZERO horizontal/vertical flips).
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    canon = canonical_model_name(str(ckpt["model_name"]))
    num_classes = int(ckpt.get("num_classes", len(STAGE2_CLASS_NAMES)))
    img_size = int(ckpt.get("img_size", 224))
    resize_mode = str(ckpt.get("resize_mode", "letterbox"))
    temp = float(ckpt.get("temperature", 1.0))

    model = build_stage2_model(canon, num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    eval_tf = build_stage2_transforms(
        canon,
        is_train=False,
        vram_saving=bool(ckpt.get("vram_saving", True)),
        resize_mode=resize_mode,
        img_size_override=img_size,
    )

    def _run_tf(tf_fn: Any) -> Tuple[np.ndarray, np.ndarray]:
        ds = CropListDataset(dataset_samples, transform=tf_fn)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        outs: List[np.ndarray] = []
        lbls: List[np.ndarray] = []
        with torch.no_grad():
            for imgs, y in loader:
                imgs = imgs.to(device)
                outs.append(model(imgs).cpu().numpy())
                lbls.append(y.numpy())
        return np.concatenate(outs, axis=0), np.concatenate(lbls, axis=0)

    logits, labels = _run_tf(eval_tf)
    if lht_tta:
        from torchvision import transforms as T

        class _CenterZoom:
            def __init__(self, frac: float = 0.92) -> None:
                self.frac = frac

            def __call__(self, img: Any) -> Any:
                w, h = img.size
                if w < 16 or h < 16:
                    return img
                dx = int(round(w * (1.0 - self.frac) / 2.0))
                dy = int(round(h * (1.0 - self.frac) / 2.0))
                return img.crop((dx, dy, max(dx + 8, w - dx), max(dy + 8, h - dy)))

        tta_tf = T.Compose([_CenterZoom(0.92), eval_tf])
        logits_zoom, _ = _run_tf(tta_tf)
        logits = 0.65 * logits + 0.35 * logits_zoom

    return logits, labels, temp


def fit_ensemble_weights_oof(
    member_oof_probs: Sequence[np.ndarray],
    labels: np.ndarray,
) -> List[float]:
    """Optimize convex ensemble weights minimizing regularized NLL strictly on OOF probs."""
    k = len(member_oof_probs)
    if k == 1:
        return [1.0]
    y_idx = labels.astype(int)

    def _loss(raw_w: np.ndarray) -> float:
        ex = np.exp(raw_w - np.max(raw_w))
        w = ex / np.sum(ex)
        blend = np.zeros_like(member_oof_probs[0], dtype=np.float64)
        for wi, p in zip(w, member_oof_probs):
            blend += wi * p
        p_true = np.clip(blend[np.arange(len(y_idx)), y_idx], 1e-7, 1.0)
        nll = -float(np.mean(np.log(p_true)))
        # Mild entropy regularizer keeps ensemble diverse
        reg = 0.01 * float(np.sum((w - 1.0 / k) ** 2))
        return nll + reg

    res = minimize(_loss, np.zeros(k, dtype=np.float64), method="BFGS")
    ex = np.exp(res.x - np.max(res.x))
    w = ex / np.sum(ex)
    return [round(float(x), 5) for x in w]


def run_cv_tuning(
    model_name: str = "shufflenet_v2_x2_0",
    n_splits: int = 3,
    rung1_folds: Sequence[int] = (0,),
    top_k_promote: int = 2,
    epochs: int = 8,
    batch_size: int = 64,
    output_dir: str | Path = "logs/stage2_cv_tuning",
    device: Optional[str] = None,
    seed: int = 42,
    candidate_set: str = "coarse",
    promote_baseline: bool = True,
) -> Dict[str, Any]:
    """2-Stage Successive-Halving StratifiedGroupKFold hyperparameter tuning."""
    t_start = time.perf_counter()
    dev = select_device(device)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    pool_bundle = build_leakage_free_cv_pool()
    pool: List[CropRecord] = pool_bundle["pool"]
    folds = make_stratified_group_folds(pool, n_splits=n_splits, seed=seed)
    candidates = (
        get_fine_tuning_candidates() if candidate_set == "fine" else get_tuning_candidates()
    )

    results_by_name: Dict[str, Dict[str, Any]] = {}

    def _eval_candidate_on_fold(cand: Dict[str, Any], fold_idx: int) -> Dict[str, Any]:
        tr_idx, va_idx = folds[fold_idx]
        tr_samples, va_samples = assemble_fold_samples(
            pool,
            tr_idx,
            va_idx,
            aux_mode=cand["aux_mode"],
            ctx40_by_video=pool_bundle["ctx40_by_video"],
            carla_samples=pool_bundle["carla_samples"],
        )
        print(
            f"\n=== TUNE {cand['name']} | Fold {fold_idx}/{n_splits - 1} | "
            f"train={len(tr_samples)} val={len(va_samples)} aux={cand['aux_mode']} ===",
            flush=True,
        )
        res = train_classifier_on_samples(
            model_name=model_name,
            train_samples=tr_samples,
            val_samples=va_samples,
            vram_saving=True,
            pretrained=True,
            epochs=epochs,
            batch_size=batch_size,
            lr=cand["lr"],
            backbone_lr_mult=cand["backbone_lr_mult"],
            weight_decay=cand["weight_decay"],
            warmup_epochs=cand["warmup_epochs"],
            patience=max(4, epochs // 2),
            loss_type=cand["loss_type"],
            focal_gamma=cand["focal_gamma"],
            logit_adj_tau=cand["logit_adj_tau"],
            label_smoothing=cand["label_smoothing"],
            loss_weight_mode=cand["loss_weight_mode"],
            balanced_sampler=cand["balanced_sampler"],
            sampling_power=cand["sampling_power"],
            mixup_alpha=cand["mixup_alpha"],
            affine_degrees=cand["affine_degrees"],
            random_erasing_prob=cand["random_erasing_prob"],
            ema_decay=cand["ema_decay"],
            head_dropout_p=cand["head_dropout_p"],
            device=dev,
            seed=seed + fold_idx * 17,
            log_prefix=f"[{cand['name']} F{fold_idx}]",
        )
        logits = res["val_logits"]
        labels = res["val_labels"]
        probs = _probs_from_logits(logits, temperature=res["temperature"])
        m = compute_stage2_metrics(labels, probs, class_names=STAGE2_CLASS_NAMES)
        acc4 = float(
            np.mean([m["per_class"][c]["f1"] for c in STAGE2_CLASS_NAMES[1:]])
        )
        return {
            "fold": fold_idx,
            "train_size": len(tr_samples),
            "val_size": len(va_samples),
            "val_acc": m["accuracy"],
            "val_macro_f1": m["macro_f1"],
            "val_acc4_f1": round(acc4, 5),
            "val_far": m["false_alarm_rate_normal"],
            "val_ece": m["ece"],
            "val_ce_loss": res["best_metrics"].get("val_ce_loss", 0.0),
            "train_loss": res["best_metrics"].get("train_loss", 0.0),
            "best_epoch": res["best_metrics"].get("epoch", 0),
            "best_source": res["best_metrics"].get("source", "raw"),
            "composite_score": round(m["macro_f1"] + 0.35 * m["accuracy"] - max(0.0, m["false_alarm_rate_normal"] - 0.025) * 2.0, 5),
            "per_class_f1": {c: m["per_class"][c]["f1"] for c in STAGE2_CLASS_NAMES},
        }

    # Rung 1: Screen all candidates on rung1_folds
    for cand in candidates:
        fold_res = [_eval_candidate_on_fold(cand, f) for f in rung1_folds]
        mean_comp = float(np.mean([r["composite_score"] for r in fold_res]))
        results_by_name[cand["name"]] = {
            "candidate": cand,
            "folds": {r["fold"]: r for r in fold_res},
            "rung1_composite": round(mean_comp, 5),
        }
        (out_root / "tuning_progress.json").write_text(
            json.dumps(results_by_name, indent=2), encoding="utf-8"
        )

    # Promote top_k_promote non-baseline candidates + always keep C0_v4_baseline for full 3-fold comparison
    ranked = sorted(
        results_by_name.values(), key=lambda x: x["rung1_composite"], reverse=True
    )
    promoted_names = [x["candidate"]["name"] for x in ranked[:top_k_promote]]
    if promote_baseline and "C0_v4_baseline" in results_by_name and "C0_v4_baseline" not in promoted_names:
        promoted_names.append("C0_v4_baseline")

    remaining_folds = [f for f in range(n_splits) if f not in rung1_folds]
    for cname in promoted_names:
        cand = results_by_name[cname]["candidate"]
        for f in remaining_folds:
            r = _eval_candidate_on_fold(cand, f)
            results_by_name[cname]["folds"][f] = r
            (out_root / "tuning_progress.json").write_text(
                json.dumps(results_by_name, indent=2), encoding="utf-8"
            )

    # Aggregate full-CV summary for promoted candidates
    leaderboard: List[Dict[str, Any]] = []
    for cname, entry in results_by_name.items():
        flist = list(entry["folds"].values())
        leaderboard.append(
            {
                "name": cname,
                "n_folds_evaluated": len(flist),
                "mean_acc": round(float(np.mean([r["val_acc"] for r in flist])), 5),
                "std_acc": round(float(np.std([r["val_acc"] for r in flist])), 5),
                "mean_macro_f1": round(float(np.mean([r["val_macro_f1"] for r in flist])), 5),
                "std_macro_f1": round(float(np.std([r["val_macro_f1"] for r in flist])), 5),
                "mean_acc4_f1": round(float(np.mean([r["val_acc4_f1"] for r in flist])), 5),
                "mean_far": round(float(np.mean([r["val_far"] for r in flist])), 5),
                "mean_ece": round(float(np.mean([r["val_ece"] for r in flist])), 5),
                "mean_val_ce_loss": round(float(np.mean([r["val_ce_loss"] for r in flist])), 5),
                "mean_composite": round(float(np.mean([r["composite_score"] for r in flist])), 5),
                "promoted_full_cv": cname in promoted_names,
            }
        )

    full_cv_rows = [r for r in leaderboard if r["n_folds_evaluated"] == n_splits]
    full_cv_rows.sort(key=lambda r: r["mean_composite"], reverse=True)
    winner_name = full_cv_rows[0]["name"] if full_cv_rows else ranked[0]["candidate"]["name"]

    summary = {
        "model_name": model_name,
        "n_splits": n_splits,
        "pool_size": len(pool),
        "unique_pool_videos": len(pool_bundle["pool_video_ids"]),
        "zero_test_leakage_verified": True,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "winner_name": winner_name,
        "winner_config": results_by_name[winner_name]["candidate"],
        "leaderboard": sorted(leaderboard, key=lambda r: (r["n_folds_evaluated"], r["mean_composite"]), reverse=True),
        "details": results_by_name,
    }
    (out_root / "cv_tuning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def retrain_kfold_and_evaluate(
    best_config: Dict[str, Any],
    models_spec: Sequence[Tuple[str, int, int, int]] = (
        ("shufflenet_v2_x2_0", 5, 12, 64),
        ("efficientnet_b7", 3, 8, 32),
    ),
    output_dir: str | Path = "logs/stage2_classifiers_v5_cv",
    test_dir: str | Path = "data/stage2_crops/test",
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Retrain K-fold CV models with winning hyperparameters, calibrate strictly on OOF,
    and evaluate once on the untouched held-out test split.
    """
    t_start = time.perf_counter()
    dev = select_device(device)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    pool_bundle = build_leakage_free_cv_pool()
    pool: List[CropRecord] = pool_bundle["pool"]
    n_pool = len(pool)
    pool_labels = np.array([r.class_idx for r in pool], dtype=int)

    # Load dataset digest from provenance registry if present (or manifest SHA-256 fallback)
    dataset_digest: Optional[str] = None
    reg_p = Path("logs/data_provenance_registry.json")
    if reg_p.is_file():
        try:
            reg_data = json.loads(reg_p.read_text(encoding="utf-8"))
            s2_reg = reg_data.get("datasets", {}).get("stage2_crops", {})
            dataset_digest = (
                s2_reg.get("v4_sha256_digest")
                if best_config.get("aux_mode") in ("ctx40_only", "ctx40_carla")
                else s2_reg.get("v3_sha256_digest")
            )
        except Exception:
            dataset_digest = None
    if dataset_digest is None and Path("data/cleaned/manifest.jsonl").is_file():
        dataset_digest = sha256_file("data/cleaned/manifest.jsonl")

    test_ds = ImageFolder(str(test_dir))
    test_samples = [(p, y) for p, y in test_ds.samples]
    test_labels = np.array([y for _, y in test_samples], dtype=int)

    arch_reports: Dict[str, Any] = {}
    arch_oof_probs_map: Dict[str, np.ndarray] = {}
    arch_test_probs_map: Dict[str, np.ndarray] = {}
    arch_test_probs_tta_map: Dict[str, np.ndarray] = {}
    arch_fold_ids_map: Dict[str, np.ndarray] = {}
    all_checkpoints: List[Dict[str, Any]] = []

    for model_name, k_folds, epochs, bs in models_spec:
        canon = canonical_model_name(model_name)
        folds = make_stratified_group_folds(pool, n_splits=k_folds, seed=seed)
        m_dir = out_root / canon
        m_dir.mkdir(parents=True, exist_ok=True)

        oof_logits = np.zeros((n_pool, len(STAGE2_CLASS_NAMES)), dtype=np.float64)
        fold_ids = np.full(n_pool, -1, dtype=int)
        fold_ckpts: List[str] = []
        fold_summaries: List[Dict[str, Any]] = []

        # Scale LR slightly down for larger backbone EfficientNet-B7
        model_lr = float(best_config["lr"]) * (0.65 if canon == "efficientnet_b7" else 1.0)

        for f_idx, (tr_idx, va_idx) in enumerate(folds):
            tr_samples, va_samples = assemble_fold_samples(
                pool,
                tr_idx,
                va_idx,
                aux_mode=best_config["aux_mode"],
                ctx40_by_video=pool_bundle["ctx40_by_video"],
                carla_samples=pool_bundle["carla_samples"],
            )
            ckpt_p = m_dir / f"{canon}_fold{f_idx}.pt"
            fold_oof_p = m_dir / f"{canon}_fold{f_idx}_oof.npy"
            fold_meta_p = m_dir / f"{canon}_fold{f_idx}_meta.json"

            if ckpt_p.is_file() and fold_oof_p.is_file() and fold_meta_p.is_file():
                cached_oof = np.load(fold_oof_p)
                if cached_oof.shape == (len(va_idx), len(STAGE2_CLASS_NAMES)):
                    print(f"\n=== RESUMING cached {canon} Fold {f_idx + 1}/{k_folds} from {ckpt_p} ===", flush=True)
                    oof_logits[va_idx] = cached_oof
                    fold_ids[va_idx] = f_idx
                    fold_ckpts.append(str(ckpt_p))
                    fold_summaries.append(json.loads(fold_meta_p.read_text(encoding="utf-8")))
                    all_checkpoints.append({"model_name": canon, "fold": f_idx, "checkpoint": str(ckpt_p)})
                    continue

            tr_vid_cnt = len({pool[i].video_id for i in tr_idx})
            va_vid_cnt = len({pool[i].video_id for i in va_idx})
            fold_prov = build_model_provenance_stamp(
                dataset_digest_sha256=dataset_digest,
                config_path="configs/train_classifiers.yaml",
                fold_idx=f_idx,
                n_splits=k_folds,
                aux_mode=str(best_config["aux_mode"]),
                train_video_count=tr_vid_cnt,
                val_video_count=va_vid_cnt,
            )
            print(
                f"\n=== RETRAIN {canon} Fold {f_idx + 1}/{k_folds} | "
                f"train={len(tr_samples)} val={len(va_samples)} epochs={epochs} ===",
                flush=True,
            )
            res = train_classifier_on_samples(
                model_name=canon,
                train_samples=tr_samples,
                val_samples=va_samples,
                vram_saving=True,
                pretrained=True,
                epochs=epochs,
                batch_size=bs,
                lr=model_lr,
                backbone_lr_mult=best_config["backbone_lr_mult"],
                weight_decay=best_config["weight_decay"],
                warmup_epochs=best_config["warmup_epochs"],
                patience=max(5, epochs // 2),
                loss_type=best_config["loss_type"],
                focal_gamma=best_config["focal_gamma"],
                logit_adj_tau=best_config["logit_adj_tau"],
                label_smoothing=best_config["label_smoothing"],
                loss_weight_mode=best_config["loss_weight_mode"],
                balanced_sampler=best_config["balanced_sampler"],
                sampling_power=best_config["sampling_power"],
                mixup_alpha=best_config["mixup_alpha"],
                affine_degrees=best_config["affine_degrees"],
                random_erasing_prob=best_config["random_erasing_prob"],
                ema_decay=best_config["ema_decay"],
                head_dropout_p=best_config["head_dropout_p"],
                device=dev,
                seed=seed + f_idx * 31,
                save_checkpoint_path=ckpt_p,
                log_prefix=f"[RETRAIN {canon} F{f_idx}]",
                provenance=fold_prov,
            )
            oof_logits[va_idx] = res["val_logits"]
            fold_ids[va_idx] = f_idx
            fold_ckpts.append(str(ckpt_p))
            f_meta = {
                "fold": f_idx,
                "checkpoint": str(ckpt_p),
                "best_val_acc": res["best_metrics"].get("val_acc"),
                "best_val_macro_f1": res["best_metrics"].get("val_macro_f1"),
                "val_ce_loss": res["best_metrics"].get("val_ce_loss"),
                "train_loss": res["best_metrics"].get("train_loss"),
                "temperature": round(res["temperature"], 4),
                "best_epoch": res["best_metrics"].get("epoch"),
                "best_source": res["best_metrics"].get("source"),
                "provenance": fold_prov,
            }
            np.save(fold_oof_p, res["val_logits"])
            fold_meta_p.write_text(json.dumps(f_meta, indent=2), encoding="utf-8")
            fold_summaries.append(f_meta)
            all_checkpoints.append({"model_name": canon, "fold": f_idx, "checkpoint": str(ckpt_p)})

        # Calibrate global temperature on ALL 8,408 OOF logits
        assert np.all(fold_ids >= 0), "Every OOF sample must be predicted exactly once"
        ts_global = TemperatureScaler()
        global_temp = ts_global.fit(
            torch.tensor(oof_logits, dtype=torch.float32),
            torch.tensor(pool_labels, dtype=torch.long),
        )
        oof_probs = _probs_from_logits(oof_logits, temperature=global_temp)
        oof_metrics = compute_stage2_metrics(pool_labels, oof_probs, class_names=STAGE2_CLASS_NAMES)
        oof_taus = tune_per_class_thresholds(oof_probs, pool_labels, class_names=STAGE2_CLASS_NAMES, target_far=0.015)

        # Pick best single fold checkpoint too (for fast single-model deployment)
        best_fold_entry = max(
            fold_summaries,
            key=lambda x: float(x["best_val_macro_f1"] or 0.0) + 0.35 * float(x["best_val_acc"] or 0.0),
        )
        best_single_ckpt = m_dir / f"{canon}_best.pt"
        best_ckpt_data = torch.load(best_fold_entry["checkpoint"], map_location="cpu", weights_only=True)
        best_ckpt_data["temperature"] = float(global_temp)
        best_ckpt_data["per_class_thresholds"] = oof_taus
        best_ckpt_data["cv_oof_accuracy"] = oof_metrics["accuracy"]
        best_ckpt_data["cv_oof_macro_f1"] = oof_metrics["macro_f1"]
        torch.save(best_ckpt_data, best_single_ckpt)

        # Evaluate each fold & K-fold bag on untouched held-out test set (standard + LHT-safe TTA)
        test_prob_folds = []
        test_prob_folds_tta = []
        best_single_test_probs = None
        for f_idx, ckpt_str in enumerate(fold_ckpts):
            t_logits, t_lbls, f_temp = predict_logits_on_dataset(
                ckpt_str, test_samples, device=dev, batch_size=bs, lht_tta=False
            )
            assert np.array_equal(t_lbls, test_labels)
            fp = _probs_from_logits(t_logits, temperature=global_temp)
            test_prob_folds.append(fp)
            if ckpt_str == best_fold_entry["checkpoint"]:
                best_single_test_probs = fp

            t_logits_tta, _, _ = predict_logits_on_dataset(
                ckpt_str, test_samples, device=dev, batch_size=bs, lht_tta=True
            )
            test_prob_folds_tta.append(_probs_from_logits(t_logits_tta, temperature=global_temp))

        bag_test_probs = np.mean(test_prob_folds, axis=0)
        bag_test_probs_tta = np.mean(test_prob_folds_tta, axis=0)

        single_test_metrics = compute_stage2_metrics(test_labels, best_single_test_probs, class_names=STAGE2_CLASS_NAMES)
        bag_test_metrics = compute_stage2_metrics(test_labels, bag_test_probs, class_names=STAGE2_CLASS_NAMES)
        bag_test_tta_metrics = compute_stage2_metrics(test_labels, bag_test_probs_tta, class_names=STAGE2_CLASS_NAMES)

        arch_oof_probs_map[canon] = oof_probs
        arch_test_probs_map[canon] = bag_test_probs
        arch_test_probs_tta_map[canon] = bag_test_probs_tta
        arch_fold_ids_map[canon] = fold_ids

        arch_report = {
            "model_name": canon,
            "k_folds": k_folds,
            "epochs": epochs,
            "lr": model_lr,
            "global_oof_temperature": round(float(global_temp), 4),
            "oof_per_class_thresholds": oof_taus,
            "best_single_checkpoint": str(best_single_ckpt),
            "fold_checkpoints": fold_ckpts,
            "folds": fold_summaries,
            "oof_metrics": oof_metrics,
            "test_single_best_fold": single_test_metrics,
            "test_kfold_bag": bag_test_metrics,
            "test_kfold_bag_lht_tta": bag_test_tta_metrics,
        }
        arch_reports[canon] = arch_report
        (m_dir / "cv_retrain_report.json").write_text(json.dumps(arch_report, indent=2), encoding="utf-8")

        # Save OOF arrays for reproducibility / future ensembling
        np.save(m_dir / "oof_logits.npy", oof_logits)
        np.save(m_dir / "oof_probs.npy", oof_probs)
        np.save(m_dir / "test_bag_probs.npy", bag_test_probs)

    # Multi-architecture OOF-calibrated ensemble (strictly fit on OOF, tested once on held-out test!)
    arch_names = list(arch_oof_probs_map.keys())
    ens_weights = fit_ensemble_weights_oof(
        [arch_oof_probs_map[a] for a in arch_names], pool_labels
    )
    ens_oof_probs = np.zeros_like(arch_oof_probs_map[arch_names[0]])
    ens_test_probs = np.zeros_like(arch_test_probs_map[arch_names[0]])
    ens_test_probs_tta = np.zeros_like(arch_test_probs_tta_map[arch_names[0]])
    for w, a in zip(ens_weights, arch_names):
        ens_oof_probs += w * arch_oof_probs_map[a]
        ens_test_probs += w * arch_test_probs_map[a]
        ens_test_probs_tta += w * arch_test_probs_tta_map[a]

    # Use 5-fold ids (first arch) for nested OOF prior offset tuning
    offset_info = fit_oof_prior_offsets_nested(
        ens_oof_probs, pool_labels, arch_fold_ids_map[arch_names[0]], max_far=0.018
    )
    offsets_arr = np.array(offset_info["offsets"], dtype=np.float64)
    ens_oof_adj_probs = _probs_from_logits(np.log(np.clip(ens_oof_probs, 1e-7, 1.0)), temperature=1.0, prior_offsets=offsets_arr)
    ens_test_adj_probs = _probs_from_logits(np.log(np.clip(ens_test_probs, 1e-7, 1.0)), temperature=1.0, prior_offsets=offsets_arr)
    ens_test_tta_adj_probs = _probs_from_logits(np.log(np.clip(ens_test_probs_tta, 1e-7, 1.0)), temperature=1.0, prior_offsets=offsets_arr)

    ens_taus = tune_per_class_thresholds(
        ens_oof_adj_probs, pool_labels, class_names=STAGE2_CLASS_NAMES, target_far=0.015
    )

    ensemble_report = {
        "ensemble_name": "stage2_v5_cv_ensemble",
        "architectures": arch_names,
        "arch_weights": ens_weights,
        "checkpoints": [c["checkpoint"] for c in all_checkpoints],
        "models": [c["model_name"] for c in all_checkpoints],
        "member_weights": [
            round(ens_weights[arch_names.index(c["model_name"])] / arch_reports[c["model_name"]]["k_folds"], 6)
            for c in all_checkpoints
        ],
        "prior_log_offsets": offset_info["offsets_by_class"],
        "prior_offsets_nested_cv": offset_info,
        "per_class_thresholds": ens_taus,
        "oof_metrics_raw": compute_stage2_metrics(pool_labels, ens_oof_probs, class_names=STAGE2_CLASS_NAMES),
        "oof_metrics_calibrated": compute_stage2_metrics(pool_labels, ens_oof_adj_probs, class_names=STAGE2_CLASS_NAMES),
        "test_metrics_raw": compute_stage2_metrics(test_labels, ens_test_probs, class_names=STAGE2_CLASS_NAMES),
        "test_metrics_calibrated": compute_stage2_metrics(test_labels, ens_test_adj_probs, class_names=STAGE2_CLASS_NAMES),
        "test_metrics_lht_tta_calibrated": compute_stage2_metrics(test_labels, ens_test_tta_adj_probs, class_names=STAGE2_CLASS_NAMES),
    }

    (out_root / "ensemble_config.json").write_text(json.dumps(ensemble_report, indent=2), encoding="utf-8")

    final_summary = {
        "best_config": best_config,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "pool_size": n_pool,
        "test_size": len(test_labels),
        "zero_leakage_verified": True,
        "architectures": arch_reports,
        "ensemble": ensemble_report,
    }
    (out_root / "cv_final_report.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    return final_summary


def main() -> None:  # pragma: no cover - CLI entrypoint
    parser = argparse.ArgumentParser(
        description="Leakage-free StratifiedGroupKFold CV tuning & retraining for Stage 2 classifiers."
    )
    parser.add_argument("--stage", choices=["tune", "retrain", "all"], default="all")
    parser.add_argument("--tune-model", default="shufflenet_v2_x2_0")
    parser.add_argument("--tune-folds", type=int, default=3)
    parser.add_argument("--tune-epochs", type=int, default=8)
    parser.add_argument("--candidate-set", choices=["coarse", "fine"], default="coarse")
    parser.add_argument("--top-k-promote", type=int, default=2)
    parser.add_argument("--tune-out", default="logs/stage2_cv_tuning")
    parser.add_argument("--retrain-out", default="logs/stage2_classifiers_v5_cv")
    parser.add_argument("--config-json", default=None, help="Existing cv_tuning_summary.json to retrain from")
    parser.add_argument("--shufflenet-folds", type=int, default=5)
    parser.add_argument("--shufflenet-epochs", type=int, default=12)
    parser.add_argument("--effnet-folds", type=int, default=3)
    parser.add_argument("--effnet-epochs", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    best_cfg: Optional[Dict[str, Any]] = None
    if args.stage in ("tune", "all"):
        tune_res = run_cv_tuning(
            model_name=args.tune_model,
            n_splits=args.tune_folds,
            top_k_promote=args.top_k_promote,
            epochs=args.tune_epochs,
            output_dir=args.tune_out,
            device=args.device,
            seed=args.seed,
            candidate_set=args.candidate_set,
        )
        best_cfg = tune_res["winner_config"]
        print("\n=== CV TUNING LEADERBOARD ===")
        print(json.dumps(tune_res["leaderboard"], indent=2))

    if args.stage in ("retrain", "all"):
        if best_cfg is None:
            cfg_path = Path(args.config_json or (Path(args.tune_out) / "cv_tuning_summary.json"))
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            best_cfg = data.get("winner_config", data)
        specs: List[Tuple[str, int, int, int]] = []
        if args.shufflenet_folds > 0:
            specs.append(("shufflenet_v2_x2_0", args.shufflenet_folds, args.shufflenet_epochs, 64))
        if args.effnet_folds > 0:
            specs.append(("efficientnet_b7", args.effnet_folds, args.effnet_epochs, 32))
        retrain_res = retrain_kfold_and_evaluate(
            best_config=best_cfg,
            models_spec=specs,
            output_dir=args.retrain_out,
            device=args.device,
            seed=args.seed,
        )
        print("\n=== FINAL HELD-OUT TEST RESULTS ===")
        print(
            json.dumps(
                {
                    "ensemble_raw_test": retrain_res["ensemble"]["test_metrics_raw"],
                    "ensemble_cal_test": retrain_res["ensemble"]["test_metrics_calibrated"],
                    "ensemble_tta_test": retrain_res["ensemble"]["test_metrics_lht_tta_calibrated"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":  # pragma: no cover
    main()
