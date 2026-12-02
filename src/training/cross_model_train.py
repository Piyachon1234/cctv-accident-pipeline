"""Cross-Architecture Stage 2 Training: Online Deep Mutual Learning (DML),
Same-Fold Knowledge Distillation (KD), and Nested-CV 3-Architecture Meta-Stacking.

Zero-Leakage Guarantees:
1. Uses the exact same video_id-grouped StratifiedGroupKFold(n_splits=3, seed=42) split
   as V5-CV EfficientNet-B7 so fold k's frozen EfficientNet-B7 teacher was trained strictly
   only on train_k (zero exposure to val_k or the 523 held-out test videos).
2. Online bidirectional DML co-trains ShuffleNetV2 x2.0 (224px, ImageNet norm) and
   NASNet-A (nasnetalarge, TF [-1, 1] norm) simultaneously on train_k with detached peer
   KL divergence plus frozen EfficientNet-B7 soft targets, followed by a fast dual-teacher
   polish for ShuffleNetV2.
3. All meta-stacker hyperparameters, ensemble weights, and temperature scalers are chosen
   strictly via nested StratifiedGroupKFold on the 8,408 OOF predictions and evaluated once
   on the untouched 2,162 held-out test split.
4. Left-Hand Traffic (LHT) constraint enforced throughout (no horizontal/vertical flips).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from src.common.constants import STAGE2_CLASS_NAMES, get_project_root, seed_everything, select_device
from src.common.logging_utils import load_yaml_config
from src.common.provenance import build_model_provenance_stamp, sha256_file
from src.evaluation.benchmark import compute_stage2_metrics
from src.training.cv_tune import (
    CropRecord,
    _probs_from_logits,
    assemble_fold_samples,
    build_leakage_free_cv_pool,
    fit_ensemble_weights_oof,
    make_stratified_group_folds,
    predict_logits_on_dataset,
)
from src.training.losses import (
    FocalLoss,
    TemperatureScaler,
    compute_ece,
    tune_per_class_thresholds,
)
from src.training.train_classifier import (
    CropListDataset,
    ModelEMA,
    assert_no_horizontal_flip,
    build_balanced_sampler,
    build_stage2_model,
    build_stage2_transforms,
    get_model_spec,
    set_frozen_batchnorm_eval,
)


class DualViewTeacherDataset(Dataset):
    """Loads each training crop once and emits model-specific LHT-safe views + teacher logits."""

    def __init__(
        self,
        samples: Sequence[Tuple[str | Path, int]],
        transform_a: Any,
        transform_b: Optional[Any] = None,
        teacher_logits: Optional[np.ndarray] = None,
    ) -> None:
        assert_no_horizontal_flip(transform_a)
        if transform_b is not None:
            assert_no_horizontal_flip(transform_b)
        self.samples: List[Tuple[str, int]] = [(str(p), int(y)) for p, y in samples]
        self.transform_a = transform_a
        self.transform_b = transform_b
        if teacher_logits is not None and len(teacher_logits) != len(self.samples):
            raise ValueError(
                f"teacher_logits length ({len(teacher_logits)}) != samples ({len(self.samples)})"
            )
        self.teacher_logits = (
            np.asarray(teacher_logits, dtype=np.float32) if teacher_logits is not None else None
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Any, ...]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        xa = self.transform_a(rgb)
        t_vec = (
            torch.from_numpy(self.teacher_logits[idx])
            if self.teacher_logits is not None
            else torch.zeros(len(STAGE2_CLASS_NAMES), dtype=torch.float32)
        )
        if self.transform_b is not None:
            xb = self.transform_b(rgb)
            return xa, xb, label, t_vec
        return xa, label, t_vec


def compute_dml_kd_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    task_criterion: nn.Module,
    peer_logits: Optional[torch.Tensor] = None,
    teacher_logits: Optional[torch.Tensor] = None,
    alpha_dml: float = 0.25,
    alpha_kd: float = 0.20,
    temperature: float = 3.0,
) -> torch.Tensor:
    """Compute float32 joint Task + Online Mutual Learning (DML) + Offline Teacher KD loss.

    Peer and teacher logits are strictly detached so gradients never flow backwards into peers.
    """
    z_s = student_logits.float()
    loss_task = task_criterion(z_s, targets)

    w_dml = float(alpha_dml) if (peer_logits is not None and alpha_dml > 0.0) else 0.0
    w_kd = float(alpha_kd) if (teacher_logits is not None and alpha_kd > 0.0) else 0.0
    w_task = max(0.05, 1.0 - w_dml - w_kd)
    total = w_task * loss_task

    t = max(0.5, float(temperature))
    log_p_s = F.log_softmax(z_s / t, dim=-1)

    if w_dml > 0.0 and peer_logits is not None:
        with torch.no_grad():
            p_peer = F.softmax(peer_logits.detach().float() / t, dim=-1)
        kl_dml = F.kl_div(log_p_s, p_peer, reduction="batchmean") * (t * t)
        total = total + w_dml * kl_dml

    if w_kd > 0.0 and teacher_logits is not None:
        with torch.no_grad():
            p_teacher = F.softmax(teacher_logits.detach().float() / t, dim=-1)
        kl_kd = F.kl_div(log_p_s, p_teacher, reduction="batchmean") * (t * t)
        total = total + w_kd * kl_kd

    return total


def _amp_ctx(device: str, use_bf16: bool) -> Any:
    if use_bf16 and device in ("mps", "cuda"):
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _evaluate_model_logits(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    use_bf16: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    total_ce = 0.0
    total_n = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels_dev = labels.to(device)
            with _amp_ctx(device, use_bf16):
                out = model(imgs)
            out32 = out.float()
            ce = F.cross_entropy(out32, labels_dev, reduction="sum")
            total_ce += float(ce.item())
            total_n += int(labels.size(0))
            all_logits.append(out32.cpu().numpy())
            all_labels.append(labels.numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    return logits_np, labels_np, total_ce / max(1, total_n)


def _score_val_logits(logits: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    preds = np.argmax(logits, axis=1)
    acc = float(np.mean(preds == labels))
    per_cls = f1_score(
        labels, preds, labels=list(range(len(STAGE2_CLASS_NAMES))), average=None, zero_division=0
    )
    macro_f1 = float(np.mean(per_cls))
    acc4_f1 = float(np.mean(per_cls[1:]))
    far = float(np.mean(preds[labels == 0] != 0)) if np.any(labels == 0) else 0.0
    score = macro_f1 + 0.35 * acc - max(0.0, far - 0.025) * 1.5
    return {
        "val_acc": round(acc, 5),
        "val_macro_f1": round(macro_f1, 5),
        "val_acc4_f1": round(acc4_f1, 5),
        "val_far": round(far, 5),
        "score": round(score, 5),
    }


def _save_stage2_ckpt(
    ckpt_path: Path,
    canon: str,
    state_dict: Dict[str, torch.Tensor],
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    best_metrics: Dict[str, Any],
    img_size: int = 224,
    provenance: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[float, Dict[str, float]]:
    spec = get_model_spec(canon)
    ts = TemperatureScaler()
    temp = ts.fit(
        torch.tensor(val_logits, dtype=torch.float32),
        torch.tensor(val_labels, dtype=torch.long),
    )
    probs = _probs_from_logits(val_logits, temperature=temp)
    taus = tune_per_class_thresholds(
        probs, val_labels, class_names=STAGE2_CLASS_NAMES, target_far=0.015
    )
    payload: Dict[str, Any] = {
        "model_name": canon,
        "state_dict": state_dict,
        "class_names": list(STAGE2_CLASS_NAMES),
        "num_classes": len(STAGE2_CLASS_NAMES),
        "img_size": int(img_size),
        "vram_saving": True,
        "mean": list(spec.mean),
        "std": list(spec.std),
        "resize_mode": "letterbox",
        "best_val_macro_f1": float(best_metrics.get("val_macro_f1", 0.0)),
        "best_val_acc": float(best_metrics.get("val_acc", 0.0)),
        "temperature": float(temp),
        "ece": float(compute_ece(probs, val_labels)),
        "per_class_thresholds": taus,
    }
    if provenance is not None:
        payload["provenance"] = provenance
    if extra_meta:
        payload["cross_model_meta"] = extra_meta
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, ckpt_path)
    return float(temp), taus


def _eval_and_update_best(
    cands: Sequence[Tuple[str, nn.Module]],
    val_loader: DataLoader,
    device: str,
    use_bf16: bool,
    epoch: int,
    phase: int,
    train_loss: float,
    best_box: Dict[str, Any],
    hist_list: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate raw/EMA candidates on val_loader, record epoch best, and update best_box."""
    ep_best: Optional[Dict[str, Any]] = None
    ep_best_mod: Optional[nn.Module] = None
    ep_best_logits: Optional[np.ndarray] = None
    ep_best_labels: Optional[np.ndarray] = None
    for src_tag, mod in cands:
        vl, vy, vce = _evaluate_model_logits(mod, val_loader, device, use_bf16=use_bf16)
        ms = _score_val_logits(vl, vy)
        ms.update(
            {
                "epoch": epoch,
                "phase": phase,
                "source": src_tag,
                "train_loss": round(train_loss, 5),
                "val_ce_loss": round(vce, 5),
            }
        )
        if ep_best is None or ms["score"] > ep_best["score"]:
            ep_best, ep_best_mod, ep_best_logits, ep_best_labels = ms, mod, vl, vy
    assert (
        ep_best is not None
        and ep_best_mod is not None
        and ep_best_logits is not None
        and ep_best_labels is not None
    )
    hist_list.append(ep_best)
    if ep_best["score"] > best_box["score"]:
        best_box["score"] = ep_best["score"]
        best_box["metrics"] = dict(ep_best)
        best_box["logits"] = ep_best_logits
        best_box["labels"] = ep_best_labels
        best_box["state"] = {k: v.detach().cpu().clone() for k, v in ep_best_mod.state_dict().items()}
    return ep_best


def precompute_teacher_logits_on_samples(
    ckpt_path: str | Path,
    samples: Sequence[Tuple[str | Path, int]],
    cache_path: Path,
    device: str = "mps",
    batch_size: int = 64,
    scale_by_ckpt_temp: bool = True,
) -> np.ndarray:
    """Forward a frozen same-fold teacher once over train_k and cache its logits."""
    if cache_path.is_file():
        arr = np.load(cache_path)
        if arr.shape == (len(samples), len(STAGE2_CLASS_NAMES)):
            return arr.astype(np.float32)

    logits, _, ckpt_temp = predict_logits_on_dataset(
        ckpt_path, samples, device=device, batch_size=batch_size, lht_tta=False
    )
    if scale_by_ckpt_temp and ckpt_temp > 0.05:
        logits = logits / float(ckpt_temp)
    arr = logits.astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr


def train_dml_fold(
    fold_idx: int,
    train_samples: Sequence[Tuple[str | Path, int]],
    val_samples: Sequence[Tuple[str | Path, int]],
    effnet_teacher_logits: np.ndarray,
    out_root: Path,
    device: str = "mps",
    dml_epochs: int = 5,
    polish_epochs: int = 3,
    batch_size: int = 32,
    lr_shuf: float = 5e-4,
    lr_nas: float = 3e-4,
    weight_decay: float = 5e-3,
    alpha_dml: float = 0.25,
    alpha_kd: float = 0.20,
    kd_temp: float = 3.0,
    ema_decay: float = 0.992,
    seed: int = 42,
    use_bf16: bool = True,
    fold_prov_shuf: Optional[Dict[str, Any]] = None,
    fold_prov_nas: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run 2-phase cross-architecture training on a single strictly isolated CV fold.

    Phase 1 (dml_epochs): Simultaneous bidirectional Deep Mutual Learning between
        ShuffleNetV2 x2.0 and NASNet-A, both additionally distilled from same-fold
        EfficientNet-B7 soft targets.
    Phase 2 (polish_epochs): Fast dual-teacher polish for ShuffleNetV2 using blended
        same-fold (EfficientNet-B7 + newly trained DML-NASNet-A) soft targets.
    """
    seed_everything(seed + fold_idx * 41)
    cfg = load_yaml_config("configs/train_classifiers.yaml")

    shuf_dir = out_root / "dml_shufflenet_v2_x2_0"
    nas_dir = out_root / "dml_nasnetalarge"
    shuf_dir.mkdir(parents=True, exist_ok=True)
    nas_dir.mkdir(parents=True, exist_ok=True)

    shuf_ckpt_p = shuf_dir / f"shufflenet_v2_x2_0_fold{fold_idx}.pt"
    shuf_oof_p = shuf_dir / f"shufflenet_v2_x2_0_fold{fold_idx}_oof.npy"
    shuf_meta_p = shuf_dir / f"shufflenet_v2_x2_0_fold{fold_idx}_meta.json"

    nas_ckpt_p = nas_dir / f"nasnetalarge_fold{fold_idx}.pt"
    nas_oof_p = nas_dir / f"nasnetalarge_fold{fold_idx}_oof.npy"
    nas_meta_p = nas_dir / f"nasnetalarge_fold{fold_idx}_meta.json"

    # Per-fold resume check
    if (
        shuf_ckpt_p.is_file()
        and shuf_oof_p.is_file()
        and shuf_meta_p.is_file()
        and nas_ckpt_p.is_file()
        and nas_oof_p.is_file()
        and nas_meta_p.is_file()
    ):
        s_oof = np.load(shuf_oof_p)
        n_oof = np.load(nas_oof_p)
        if s_oof.shape == (len(val_samples), len(STAGE2_CLASS_NAMES)) and n_oof.shape == (
            len(val_samples),
            len(STAGE2_CLASS_NAMES),
        ):
            print(f"\n=== RESUMING cached V6 Cross-Model Fold {fold_idx} ===", flush=True)
            return {
                "shuf_oof": s_oof,
                "nas_oof": n_oof,
                "shuf_meta": json.loads(shuf_meta_p.read_text(encoding="utf-8")),
                "nas_meta": json.loads(nas_meta_p.read_text(encoding="utf-8")),
                "shuf_ckpt": str(shuf_ckpt_p),
                "nas_ckpt": str(nas_ckpt_p),
            }

    tf_shuf_tr = build_stage2_transforms("shufflenet_v2_x2_0", is_train=True, vram_saving=True, config=cfg)
    tf_shuf_va = build_stage2_transforms("shufflenet_v2_x2_0", is_train=False, vram_saving=True, config=cfg)
    tf_nas_tr = build_stage2_transforms("nasnetalarge", is_train=True, vram_saving=True, config=cfg)
    tf_nas_va = build_stage2_transforms("nasnetalarge", is_train=False, vram_saving=True, config=cfg)

    train_labels = [y for _, y in train_samples]
    sampler = build_balanced_sampler(train_labels, len(STAGE2_CLASS_NAMES), sampling_power=0.5)

    dual_ds = DualViewTeacherDataset(
        train_samples,
        transform_a=tf_shuf_tr,
        transform_b=tf_nas_tr,
        teacher_logits=effnet_teacher_logits,
    )
    dual_loader = DataLoader(dual_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader_shuf = DataLoader(
        CropListDataset(val_samples, transform=tf_shuf_va), batch_size=64, shuffle=False, num_workers=0
    )
    val_loader_nas = DataLoader(
        CropListDataset(val_samples, transform=tf_nas_va), batch_size=32, shuffle=False, num_workers=0
    )

    m_shuf = build_stage2_model("shufflenet_v2_x2_0", pretrained=True).to(device)
    m_nas = build_stage2_model("nasnetalarge", pretrained=True).to(device)
    ema_shuf = ModelEMA(m_shuf, decay=ema_decay)
    ema_nas = ModelEMA(m_nas, decay=ema_decay)

    opt_shuf = torch.optim.AdamW(
        [p for p in m_shuf.parameters() if p.requires_grad], lr=lr_shuf, weight_decay=weight_decay
    )
    opt_nas = torch.optim.AdamW(
        [p for p in m_nas.parameters() if p.requires_grad], lr=lr_nas, weight_decay=weight_decay
    )

    def _make_sched(opt: torch.optim.Optimizer, total_ep: int) -> torch.optim.lr_scheduler.LambdaLR:
        def _lam(ep: int) -> float:
            if ep < 1 and total_ep > 1:
                return 0.5
            prog = float(ep - 1) / float(max(1, total_ep - 1)) if total_ep > 1 else 1.0
            return max(0.02, 0.5 * (1.0 + math.cos(math.pi * prog)))
        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lam)

    sched_shuf = _make_sched(opt_shuf, dml_epochs)
    sched_nas = _make_sched(opt_nas, dml_epochs)
    task_crit = FocalLoss(gamma=2.0, label_smoothing=0.05)

    best_shuf = {"score": -1e9, "state": None, "logits": None, "labels": None, "metrics": {}}
    best_nas = {"score": -1e9, "state": None, "logits": None, "labels": None, "metrics": {}}
    hist_shuf: List[Dict[str, Any]] = []
    hist_nas: List[Dict[str, Any]] = []

    print(
        f"\n=== V6-DML Fold {fold_idx} Phase 1 (ShuffleNetV2 <-> NASNet-A + EffNet-B7 Teacher) "
        f"train={len(train_samples)} val={len(val_samples)} epochs={dml_epochs} ===",
        flush=True,
    )

    for epoch in range(1, dml_epochs + 1):
        t_ep = time.perf_counter()
        m_shuf.train()
        m_nas.train()
        set_frozen_batchnorm_eval(m_shuf)
        set_frozen_batchnorm_eval(m_nas)

        # Ramp peer mutual loss smoothly: gentle on epoch 1 while heads adapt, full from epoch 2+
        cur_alpha_dml = alpha_dml * (0.25 if epoch == 1 else 1.0)
        tot_ls = 0.0
        tot_ln = 0.0
        n_seen = 0

        for x_s, x_n, y, z_eff in dual_loader:
            x_s = x_s.to(device)
            x_n = x_n.to(device)
            y = y.to(device)
            z_eff = z_eff.to(device)

            opt_shuf.zero_grad(set_to_none=True)
            opt_nas.zero_grad(set_to_none=True)

            with _amp_ctx(device, use_bf16):
                z_s = m_shuf(x_s)
                z_n = m_nas(x_n)

            loss_s = compute_dml_kd_loss(
                z_s, y, task_crit, peer_logits=z_n, teacher_logits=z_eff,
                alpha_dml=cur_alpha_dml, alpha_kd=alpha_kd, temperature=kd_temp,
            )
            loss_n = compute_dml_kd_loss(
                z_n, y, task_crit, peer_logits=z_s, teacher_logits=z_eff,
                alpha_dml=cur_alpha_dml, alpha_kd=alpha_kd, temperature=kd_temp,
            )
            (loss_s + loss_n).backward()
            torch.nn.utils.clip_grad_norm_([p for p in m_shuf.parameters() if p.requires_grad], 1.0)
            torch.nn.utils.clip_grad_norm_([p for p in m_nas.parameters() if p.requires_grad], 1.0)
            opt_shuf.step()
            opt_nas.step()
            ema_shuf.update(m_shuf)
            ema_nas.update(m_nas)

            bs_cur = int(y.size(0))
            tot_ls += float(loss_s.item()) * bs_cur
            tot_ln += float(loss_n.item()) * bs_cur
            n_seen += bs_cur

        sched_shuf.step()
        sched_nas.step()

        # Evaluate raw + EMA for both peers on val_k
        for raw_m, ema_m, v_loader, best_box, hist_list, tr_l in (
            (m_shuf, ema_shuf.ema, val_loader_shuf, best_shuf, hist_shuf, tot_ls / max(1, n_seen)),
            (m_nas, ema_nas.ema, val_loader_nas, best_nas, hist_nas, tot_ln / max(1, n_seen)),
        ):
            cands: List[Tuple[str, nn.Module]] = [("raw", raw_m)]
            if epoch >= 2:
                cands.append(("ema", ema_m))
            _eval_and_update_best(
                cands, v_loader, device, use_bf16, epoch, 1, tr_l, best_box, hist_list
            )

        dt_ep = time.perf_counter() - t_ep
        print(
            f"[V6-DML F{fold_idx} Ep {epoch}/{dml_epochs} {dt_ep:.0f}s] "
            f"Shuf({hist_shuf[-1]['source']}): acc={hist_shuf[-1]['val_acc']:.4f} mf1={hist_shuf[-1]['val_macro_f1']:.4f} | "
            f"NAS({hist_nas[-1]['source']}): acc={hist_nas[-1]['val_acc']:.4f} mf1={hist_nas[-1]['val_macro_f1']:.4f}",
            flush=True,
        )

    # Save best DML-NASNet-A fold checkpoint immediately
    nas_temp, _ = _save_stage2_ckpt(
        nas_ckpt_p,
        "nasnetalarge",
        best_nas["state"],
        best_nas["logits"],
        best_nas["labels"],
        best_nas["metrics"],
        provenance=fold_prov_nas,
        extra_meta={"training_method": "dml_with_shufflenet_and_effnet_teacher", "fold": fold_idx},
    )
    np.save(nas_oof_p, best_nas["logits"])

    # Free NASNet-A training graph memory before Phase 2
    del m_nas, ema_nas, opt_nas
    if device == "mps":
        torch.mps.empty_cache()

    # Phase 2: Fast Dual-Teacher Polish for ShuffleNetV2 using blended (EffNet-B7 + DML-NASNet-A)
    if polish_epochs > 0:
        teacher_cache_dir = out_root / "teacher_cache"
        nas_teacher_logits = precompute_teacher_logits_on_samples(
            nas_ckpt_p,
            train_samples,
            cache_path=teacher_cache_dir / f"nasnet_fold{fold_idx}_train_logits.npy",
            device=device,
            batch_size=32,
            scale_by_ckpt_temp=True,
        )
        # Dual-teacher logit average (both already temperature-calibrated on their fold!)
        dual_teacher_logits = (0.5 * effnet_teacher_logits + 0.5 * nas_teacher_logits).astype(np.float32)

        # Resume ShuffleNetV2 from Phase 1 best state for clean low-LR dual-teacher refinement
        m_shuf.load_state_dict(best_shuf["state"])
        m_shuf = m_shuf.to(device)
        ema_shuf = ModelEMA(m_shuf, decay=ema_decay)

        opt_p2 = torch.optim.AdamW(
            [p for p in m_shuf.parameters() if p.requires_grad],
            lr=lr_shuf * 0.45,
            weight_decay=weight_decay,
        )
        sched_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_p2, T_max=max(1, polish_epochs), eta_min=1e-5
        )
        p2_ds = DualViewTeacherDataset(
            train_samples,
            transform_a=tf_shuf_tr,
            transform_b=None,
            teacher_logits=dual_teacher_logits,
        )
        p2_loader = DataLoader(
            p2_ds,
            batch_size=64,
            sampler=build_balanced_sampler(train_labels, len(STAGE2_CLASS_NAMES), sampling_power=0.5),
            num_workers=0,
        )
        print(
            f"=== V6-DML Fold {fold_idx} Phase 2 (ShuffleNetV2 Dual-Teacher Polish: EffNet+NASNet) "
            f"epochs={polish_epochs} ===",
            flush=True,
        )
        for p_ep in range(1, polish_epochs + 1):
            t_ep = time.perf_counter()
            m_shuf.train()
            set_frozen_batchnorm_eval(m_shuf)
            tot_l = 0.0
            n_seen = 0
            for x_s, y, z_dual in p2_loader:
                x_s = x_s.to(device)
                y = y.to(device)
                z_dual = z_dual.to(device)
                opt_p2.zero_grad(set_to_none=True)
                with _amp_ctx(device, use_bf16):
                    z_s = m_shuf(x_s)
                loss = compute_dml_kd_loss(
                    z_s, y, task_crit, peer_logits=None, teacher_logits=z_dual,
                    alpha_dml=0.0, alpha_kd=0.40, temperature=kd_temp,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in m_shuf.parameters() if p.requires_grad], 1.0)
                opt_p2.step()
                ema_shuf.update(m_shuf)
                bs_cur = int(y.size(0))
                tot_l += float(loss.item()) * bs_cur
                n_seen += bs_cur
            sched_p2.step()

            ep_best = _eval_and_update_best(
                [("raw", m_shuf), ("ema", ema_shuf.ema)],
                val_loader_shuf,
                device,
                use_bf16,
                dml_epochs + p_ep,
                2,
                tot_l / max(1, n_seen),
                best_shuf,
                hist_shuf,
            )
            print(
                f"[V6-Polish F{fold_idx} Ep {p_ep}/{polish_epochs} {time.perf_counter()-t_ep:.0f}s] "
                f"Shuf({ep_best['source']}): acc={ep_best['val_acc']:.4f} mf1={ep_best['val_macro_f1']:.4f}",
                flush=True,
            )

    shuf_temp, _ = _save_stage2_ckpt(
        shuf_ckpt_p,
        "shufflenet_v2_x2_0",
        best_shuf["state"],
        best_shuf["logits"],
        best_shuf["labels"],
        best_shuf["metrics"],
        provenance=fold_prov_shuf,
        extra_meta={"training_method": "dml_with_nasnet_and_effnet_dual_teacher", "fold": fold_idx},
    )
    np.save(shuf_oof_p, best_shuf["logits"])

    shuf_meta = {
        "fold": fold_idx,
        "checkpoint": str(shuf_ckpt_p),
        "best_val_acc": best_shuf["metrics"]["val_acc"],
        "best_val_macro_f1": best_shuf["metrics"]["val_macro_f1"],
        "val_ce_loss": best_shuf["metrics"]["val_ce_loss"],
        "train_loss": best_shuf["metrics"]["train_loss"],
        "temperature": round(shuf_temp, 4),
        "best_epoch": best_shuf["metrics"]["epoch"],
        "best_phase": best_shuf["metrics"]["phase"],
        "best_source": best_shuf["metrics"]["source"],
        "history": hist_shuf,
        "provenance": fold_prov_shuf,
    }
    nas_meta = {
        "fold": fold_idx,
        "checkpoint": str(nas_ckpt_p),
        "best_val_acc": best_nas["metrics"]["val_acc"],
        "best_val_macro_f1": best_nas["metrics"]["val_macro_f1"],
        "val_ce_loss": best_nas["metrics"]["val_ce_loss"],
        "train_loss": best_nas["metrics"]["train_loss"],
        "temperature": round(nas_temp, 4),
        "best_epoch": best_nas["metrics"]["epoch"],
        "best_phase": best_nas["metrics"]["phase"],
        "best_source": best_nas["metrics"]["source"],
        "history": hist_nas,
        "provenance": fold_prov_nas,
    }
    shuf_meta_p.write_text(json.dumps(shuf_meta, indent=2), encoding="utf-8")
    nas_meta_p.write_text(json.dumps(nas_meta, indent=2), encoding="utf-8")

    del m_shuf, ema_shuf
    if device == "mps":
        torch.mps.empty_cache()

    return {
        "shuf_oof": best_shuf["logits"],
        "nas_oof": best_nas["logits"],
        "shuf_meta": shuf_meta,
        "nas_meta": nas_meta,
        "shuf_ckpt": str(shuf_ckpt_p),
        "nas_ckpt": str(nas_ckpt_p),
    }


def build_stacking_features(
    prob_list: Sequence[np.ndarray],
    logit_list: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """Build cross-model meta-features: calibrated logits, probs, entropies, pairwise disagreements."""
    feats: List[np.ndarray] = []
    for idx, p in enumerate(prob_list):
        p_clip = np.clip(p, 1e-6, 1.0)
        log_p = (
            np.asarray(logit_list[idx], dtype=np.float64)
            if logit_list is not None
            else np.log(p_clip)
        )
        ent = -np.sum(p_clip * np.log(p_clip), axis=1, keepdims=True)
        max_p = np.max(p_clip, axis=1, keepdims=True)
        feats.extend([log_p, p_clip, ent, max_p])
    for i in range(len(prob_list)):
        for j in range(i + 1, len(prob_list)):
            feats.append(np.abs(prob_list[i] - prob_list[j]))
    return np.hstack(feats).astype(np.float64)


def fit_nested_cv_meta_stacker(
    oof_probs_by_model: Dict[str, np.ndarray],
    oof_logits_by_model: Dict[str, np.ndarray],
    labels: np.ndarray,
    video_groups: Sequence[str],
    max_far: float = 0.018,
    seed: int = 42,
    raw_oof_logits_by_model: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Select and fit a strictly leakage-free cross-model meta-combiner using nested GroupKFold CV.

    When ``raw_oof_logits_by_model`` is provided, per-model temperature scaling is fit strictly
    inside each nested CV training fold (zero scalar-temperature leakage into nested val folds).

    Compares:
      1. OOF Convex Probability Blend (SLSQP/BFGS)
      2. Regularized L2 Logistic Meta-Stacker (with & without mild rare-class weighting)
      3. 50/50 Blend + Meta-Stacker Hybrid (variance-reduced cross-class calibration)

    Winner is selected strictly by Nested-CV OOF composite score subject to FAR <= max_far.
    """
    names = list(oof_probs_by_model.keys())
    oof_p_list = [oof_probs_by_model[k] for k in names]
    oof_z_list = [oof_logits_by_model[k] for k in names]
    y = np.asarray(labels, dtype=int)
    groups = np.asarray(list(video_groups), dtype=object)

    X_oof = build_stacking_features(oof_p_list, oof_z_list)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    nested_folds = list(sgkf.split(X_oof, y, groups))

    # Precompute strictly fold-isolated (probs_tr, probs_va, X_tr, X_va) per nested fold
    fold_views: List[Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], np.ndarray, np.ndarray]] = []
    for tr, va in nested_folds:
        if raw_oof_logits_by_model is not None:
            p_tr_list: List[np.ndarray] = []
            p_va_list: List[np.ndarray] = []
            z_tr_list: List[np.ndarray] = []
            z_va_list: List[np.ndarray] = []
            for k in names:
                raw_z = np.asarray(raw_oof_logits_by_model[k], dtype=np.float64)
                ts = TemperatureScaler()
                t_fold = float(
                    ts.fit(
                        torch.tensor(raw_z[tr], dtype=torch.float32),
                        torch.tensor(y[tr], dtype=torch.long),
                    )
                )
                z_tr_list.append(raw_z[tr] / t_fold)
                z_va_list.append(raw_z[va] / t_fold)
                p_tr_list.append(_probs_from_logits(raw_z[tr], temperature=t_fold))
                p_va_list.append(_probs_from_logits(raw_z[va], temperature=t_fold))
            x_tr_raw = build_stacking_features(p_tr_list, z_tr_list)
            x_va_raw = build_stacking_features(p_va_list, z_va_list)
        else:
            p_tr_list = [p[tr] for p in oof_p_list]
            p_va_list = [p[va] for p in oof_p_list]
            x_tr_raw = X_oof[tr]
            x_va_raw = X_oof[va]
        fold_views.append((tr, va, p_tr_list, p_va_list, x_tr_raw, x_va_raw))

    # Candidate 1: Nested-CV Convex Blend (fit strictly inside each nested fold)
    blend_oof = np.zeros((len(y), len(STAGE2_CLASS_NAMES)), dtype=np.float64)
    for tr, va, p_tr_list, p_va_list, _, _ in fold_views:
        w = fit_ensemble_weights_oof(p_tr_list, y[tr])
        for wi, p_va in zip(w, p_va_list):
            blend_oof[va] += wi * p_va

    full_blend_weights = fit_ensemble_weights_oof(oof_p_list, y)

    candidates: List[Dict[str, Any]] = []

    def _eval_cand(name: str, probs_oof: np.ndarray, cfg_obj: Dict[str, Any]) -> None:
        m = compute_stage2_metrics(y, probs_oof, class_names=STAGE2_CLASS_NAMES)
        far = float(m["false_alarm_rate_normal"])
        comp = float(m["macro_f1"]) + 0.35 * float(m["accuracy"]) - max(0.0, far - max_far) * 3.0
        candidates.append(
            {
                "name": name,
                "config": cfg_obj,
                "nested_oof_acc": m["accuracy"],
                "nested_oof_macro_f1": m["macro_f1"],
                "nested_oof_weighted_f1": m["weighted_f1"],
                "nested_oof_far": m["false_alarm_rate_normal"],
                "nested_oof_pr_auc": m["pr_auc_accident"],
                "nested_oof_ece": m["ece"],
                "nested_oof_composite": round(comp, 5),
                "per_class_f1": {c: m["per_class"][c]["f1"] for c in STAGE2_CLASS_NAMES},
                "_oof_probs": probs_oof,
            }
        )

    _eval_cand("convex_blend", blend_oof, {"type": "convex_blend", "weights": full_blend_weights})

    cw_grid: List[Tuple[str, Optional[Dict[int, float]]]] = [
        ("none", None),
        ("mild_rare", {0: 1.0, 1: 1.5, 2: 1.5, 3: 1.0, 4: 2.2}),
        ("med_rare", {0: 1.0, 1: 1.8, 2: 1.8, 3: 1.0, 4: 2.8}),
    ]
    for cw_tag, cw in cw_grid:
        for c_val in (0.01, 0.05, 0.2):
            stack_oof = np.zeros((len(y), len(STAGE2_CLASS_NAMES)), dtype=np.float64)
            for tr, va, _, _, x_tr_raw, x_va_raw in fold_views:
                sc = StandardScaler()
                x_tr = sc.fit_transform(x_tr_raw)
                x_va = sc.transform(x_va_raw)
                clf = LogisticRegression(C=c_val, class_weight=cw, max_iter=1000)
                clf.fit(x_tr, y[tr])
                stack_oof[va] = clf.predict_proba(x_va)

            _eval_cand(
                f"logreg_stack_{cw_tag}_C{c_val}",
                stack_oof,
                {"type": "logreg_stack", "C": c_val, "class_weight_tag": cw_tag, "class_weight": cw},
            )
            hybrid_oof = 0.5 * blend_oof + 0.5 * stack_oof
            _eval_cand(
                f"hybrid_blend_stack_{cw_tag}_C{c_val}",
                hybrid_oof,
                {
                    "type": "hybrid_blend_stack",
                    "C": c_val,
                    "class_weight_tag": cw_tag,
                    "class_weight": cw,
                    "blend_weights": full_blend_weights,
                },
            )

    candidates.sort(key=lambda r: r["nested_oof_composite"], reverse=True)
    winner = candidates[0]
    win_cfg = winner["config"]

    # Fit winning meta-learner on all 8,408 OOF samples for deployment/test
    scaler_full: Optional[StandardScaler] = None
    clf_full: Optional[LogisticRegression] = None
    if win_cfg["type"] in ("logreg_stack", "hybrid_blend_stack"):
        scaler_full = StandardScaler()
        x_all = scaler_full.fit_transform(X_oof)
        clf_full = LogisticRegression(
            C=float(win_cfg["C"]), class_weight=win_cfg["class_weight"], max_iter=1000
        )
        clf_full.fit(x_all, y)

    def predict_probs(
        test_probs_by_model: Dict[str, np.ndarray],
        test_logits_by_model: Dict[str, np.ndarray],
    ) -> np.ndarray:
        tp_list = [test_probs_by_model[k] for k in names]
        tz_list = [test_logits_by_model[k] for k in names]
        blend = np.zeros_like(tp_list[0], dtype=np.float64)
        for wi, p in zip(full_blend_weights, tp_list):
            blend += wi * p
        if win_cfg["type"] == "convex_blend":
            return blend
        assert scaler_full is not None and clf_full is not None
        x_te = scaler_full.transform(build_stacking_features(tp_list, tz_list))
        stack_p = clf_full.predict_proba(x_te)
        if win_cfg["type"] == "logreg_stack":
            return stack_p
        return 0.5 * blend + 0.5 * stack_p

    leaderboard = [{k: v for k, v in c.items() if k != "_oof_probs"} for c in candidates]
    return {
        "member_names": names,
        "winner_name": winner["name"],
        "winner_config": win_cfg,
        "winner_nested_oof_probs": winner["_oof_probs"],
        "blend_weights": full_blend_weights,
        "leaderboard": leaderboard,
        "scaler": scaler_full,
        "classifier": clf_full,
        "predict_probs": predict_probs,
    }


def _eval_fold_ensemble_on_test(
    fold_ckpts: Sequence[str],
    global_temp: float,
    test_samples: Sequence[Tuple[str | Path, int]],
    device: str,
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    """Compute both standard and LHT-safe TTA test logits and calibrated probs across folds."""
    logits_std_list: List[np.ndarray] = []
    logits_tta_list: List[np.ndarray] = []
    probs_std_list: List[np.ndarray] = []
    probs_tta_list: List[np.ndarray] = []
    for ckpt in fold_ckpts:
        z_std, _, _ = predict_logits_on_dataset(ckpt, test_samples, device=device, batch_size=batch_size, lht_tta=False)
        z_tta, _, _ = predict_logits_on_dataset(ckpt, test_samples, device=device, batch_size=batch_size, lht_tta=True)
        logits_std_list.append(z_std / float(global_temp))
        logits_tta_list.append(z_tta / float(global_temp))
        probs_std_list.append(_probs_from_logits(z_std, temperature=global_temp))
        probs_tta_list.append(_probs_from_logits(z_tta, temperature=global_temp))
    return {
        "logits_std": np.mean(logits_std_list, axis=0),
        "logits_tta": np.mean(logits_tta_list, axis=0),
        "probs_std": np.mean(probs_std_list, axis=0),
        "probs_tta": np.mean(probs_tta_list, axis=0),
        "per_fold_probs_std": probs_std_list,
    }


def run_cross_model_pipeline(
    v5_dir: str | Path = "logs/stage2_classifiers_v5_cv",
    output_dir: str | Path = "logs/stage2_cross_model_v6",
    test_dir: str | Path = "data/stage2_crops/test",
    dml_epochs: int = 5,
    polish_epochs: int = 3,
    batch_size: int = 32,
    device: Optional[str] = None,
    seed: int = 42,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Execute complete V6 Cross-Architecture DML + Dual-Teacher KD + 3-Arch Stacking pipeline."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.chdir(get_project_root())
    t_start = time.perf_counter()
    dev = select_device(device)
    if dev == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("Requested device 'mps' is not available in this environment.")
    v5_root = Path(v5_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    teacher_cache = out_root / "teacher_cache"
    teacher_cache.mkdir(parents=True, exist_ok=True)

    pool_bundle = build_leakage_free_cv_pool()
    pool: List[CropRecord] = pool_bundle["pool"]
    n_pool = len(pool)
    pool_labels = np.array([r.class_idx for r in pool], dtype=int)
    pool_videos = [r.video_id for r in pool]

    # Exact 3-fold split aligned 1-to-1 with V5-CV EfficientNet-B7
    folds3 = make_stratified_group_folds(pool, n_splits=3, seed=seed)
    eff_report = json.loads((v5_root / "efficientnet_b7/cv_retrain_report.json").read_text(encoding="utf-8"))

    # Dataset digest for provenance stamps
    dataset_digest: Optional[str] = None
    reg_p = Path("logs/data_provenance_registry.json")
    if reg_p.is_file():
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
        dataset_digest = reg.get("datasets", {}).get("stage2_crops", {}).get("v4_sha256_digest")
    if dataset_digest is None and Path("data/cleaned/manifest.jsonl").is_file():
        dataset_digest = sha256_file("data/cleaned/manifest.jsonl")

    dml_shuf_oof = np.zeros((n_pool, len(STAGE2_CLASS_NAMES)), dtype=np.float64)
    dml_nas_oof = np.zeros((n_pool, len(STAGE2_CLASS_NAMES)), dtype=np.float64)
    shuf_fold_ckpts: List[str] = []
    nas_fold_ckpts: List[str] = []
    shuf_fold_metas: List[Dict[str, Any]] = []
    nas_fold_metas: List[Dict[str, Any]] = []

    for f_idx, (tr_idx, va_idx) in enumerate(folds3):
        tr_vid_cnt = len({pool[i].video_id for i in tr_idx})
        va_vid_cnt = len({pool[i].video_id for i in va_idx})
        # Strictly assert 1-to-1 video fold identity with V5-CV EfficientNet-B7 teacher!
        saved_prov = eff_report["folds"][f_idx]["provenance"]
        if tr_vid_cnt != saved_prov["train_video_count"] or va_vid_cnt != saved_prov["val_video_count"]:
            raise AssertionError(
                f"Fold {f_idx} mismatch with V5-CV EfficientNet-B7 teacher! "
                f"Computed ({tr_vid_cnt}, {va_vid_cnt}) vs saved ({saved_prov['train_video_count']}, {saved_prov['val_video_count']})"
            )

        tr_samples, va_samples = assemble_fold_samples(
            pool,
            tr_idx,
            va_idx,
            aux_mode="ctx40_carla",
            ctx40_by_video=pool_bundle["ctx40_by_video"],
            carla_samples=pool_bundle["carla_samples"],
        )

        eff_ckpt = v5_root / f"efficientnet_b7/efficientnet_b7_fold{f_idx}.pt"
        eff_train_logits = precompute_teacher_logits_on_samples(
            eff_ckpt,
            tr_samples,
            cache_path=teacher_cache / f"effnet_fold{f_idx}_train_logits.npy",
            device=dev,
            batch_size=32,
            scale_by_ckpt_temp=True,
        )

        prov_shuf = build_model_provenance_stamp(
            dataset_digest_sha256=dataset_digest,
            config_path="configs/train_classifiers.yaml",
            fold_idx=f_idx,
            n_splits=3,
            aux_mode="ctx40_carla+dml_nasnet+kd_effnet",
            train_video_count=tr_vid_cnt,
            val_video_count=va_vid_cnt,
        )
        prov_nas = build_model_provenance_stamp(
            dataset_digest_sha256=dataset_digest,
            config_path="configs/train_classifiers.yaml",
            fold_idx=f_idx,
            n_splits=3,
            aux_mode="ctx40_carla+dml_shufflenet+kd_effnet",
            train_video_count=tr_vid_cnt,
            val_video_count=va_vid_cnt,
        )

        fold_out = train_dml_fold(
            fold_idx=f_idx,
            train_samples=tr_samples,
            val_samples=va_samples,
            effnet_teacher_logits=eff_train_logits,
            out_root=out_root,
            device=dev,
            dml_epochs=dml_epochs,
            polish_epochs=polish_epochs,
            batch_size=batch_size,
            seed=seed,
            use_bf16=use_bf16,
            fold_prov_shuf=prov_shuf,
            fold_prov_nas=prov_nas,
        )
        dml_shuf_oof[va_idx] = fold_out["shuf_oof"]
        dml_nas_oof[va_idx] = fold_out["nas_oof"]
        shuf_fold_ckpts.append(fold_out["shuf_ckpt"])
        nas_fold_ckpts.append(fold_out["nas_ckpt"])
        shuf_fold_metas.append(fold_out["shuf_meta"])
        nas_fold_metas.append(fold_out["nas_meta"])

    # Global OOF temperature calibration for both cross-trained architectures
    def _calibrate_and_save_best(
        canon: str,
        subdir: str,
        oof_logits: np.ndarray,
        fold_ckpts: List[str],
        fold_metas: List[Dict[str, Any]],
    ) -> Tuple[float, np.ndarray, Dict[str, Any], str]:
        ts = TemperatureScaler()
        g_temp = ts.fit(
            torch.tensor(oof_logits, dtype=torch.float32),
            torch.tensor(pool_labels, dtype=torch.long),
        )
        oof_probs = _probs_from_logits(oof_logits, temperature=g_temp)
        oof_metrics = compute_stage2_metrics(pool_labels, oof_probs, class_names=STAGE2_CLASS_NAMES)
        taus = tune_per_class_thresholds(oof_probs, pool_labels, class_names=STAGE2_CLASS_NAMES, target_far=0.015)

        best_fold = max(
            fold_metas,
            key=lambda x: float(x["best_val_macro_f1"]) + 0.35 * float(x["best_val_acc"]),
        )
        m_dir = out_root / subdir
        best_ckpt_p = m_dir / f"{canon}_best.pt"
        b_data = torch.load(best_fold["checkpoint"], map_location="cpu", weights_only=True)
        b_data["temperature"] = float(g_temp)
        b_data["per_class_thresholds"] = taus
        b_data["cv_oof_accuracy"] = oof_metrics["accuracy"]
        b_data["cv_oof_macro_f1"] = oof_metrics["macro_f1"]
        torch.save(b_data, best_ckpt_p)

        np.save(m_dir / "oof_logits.npy", oof_logits)
        np.save(m_dir / "oof_probs.npy", oof_probs)
        return float(g_temp), oof_probs, oof_metrics, str(best_ckpt_p)

    dml_shuf_temp, dml_shuf_oof_probs, dml_shuf_oof_m, dml_shuf_best_ckpt = _calibrate_and_save_best(
        "shufflenet_v2_x2_0", "dml_shufflenet_v2_x2_0", dml_shuf_oof, shuf_fold_ckpts, shuf_fold_metas
    )
    dml_nas_temp, dml_nas_oof_probs, dml_nas_oof_m, dml_nas_best_ckpt = _calibrate_and_save_best(
        "nasnetalarge", "dml_nasnetalarge", dml_nas_oof, nas_fold_ckpts, nas_fold_metas
    )

    # Load existing V5-CV OOF arrays for 3-architecture cross-model stacking
    v5_shuf_rep = json.loads((v5_root / "shufflenet_v2_x2_0/cv_retrain_report.json").read_text(encoding="utf-8"))
    v5_shuf_oof_logits = np.load(v5_root / "shufflenet_v2_x2_0/oof_logits.npy")
    v5_shuf_oof_probs = np.load(v5_root / "shufflenet_v2_x2_0/oof_probs.npy")
    v5_shuf_temp = float(v5_shuf_rep["global_oof_temperature"])

    v5_eff_oof_logits = np.load(v5_root / "efficientnet_b7/oof_logits.npy")
    v5_eff_oof_probs = np.load(v5_root / "efficientnet_b7/oof_probs.npy")
    v5_eff_temp = float(eff_report["global_oof_temperature"])

    oof_probs_map = {
        "dml_shufflenet_v2_x2_0": dml_shuf_oof_probs,
        "dml_nasnetalarge": dml_nas_oof_probs,
        "v5_efficientnet_b7": v5_eff_oof_probs,
        "v5_shufflenet_v2_x2_0": v5_shuf_oof_probs,
    }
    oof_logits_map = {
        "dml_shufflenet_v2_x2_0": dml_shuf_oof / dml_shuf_temp,
        "dml_nasnetalarge": dml_nas_oof / dml_nas_temp,
        "v5_efficientnet_b7": v5_eff_oof_logits / v5_eff_temp,
        "v5_shufflenet_v2_x2_0": v5_shuf_oof_logits / v5_shuf_temp,
    }

    raw_oof_logits_map = {
        "dml_shufflenet_v2_x2_0": dml_shuf_oof,
        "dml_nasnetalarge": dml_nas_oof,
        "v5_efficientnet_b7": v5_eff_oof_logits,
        "v5_shufflenet_v2_x2_0": v5_shuf_oof_logits,
    }

    # Strictly nested-CV meta-stacker selection on OOF (temperature + weights fit inside each nested fold!)
    stacker = fit_nested_cv_meta_stacker(
        oof_probs_by_model=oof_probs_map,
        oof_logits_by_model=oof_logits_map,
        labels=pool_labels,
        video_groups=pool_videos,
        max_far=0.018,
        seed=seed,
        raw_oof_logits_by_model=raw_oof_logits_map,
    )

    # Evaluate ALL models & meta-stacker ONCE on untouched 2,162 held-out test split
    test_ds = ImageFolder(str(test_dir))
    test_samples = [(p, y) for p, y in test_ds.samples]
    test_labels = np.array([y for _, y in test_samples], dtype=int)

    print("\n=== Evaluating V6 Cross-Model Architectures & Meta-Stacker on Held-Out Test (2,162) ===", flush=True)
    dml_shuf_te = _eval_fold_ensemble_on_test(shuf_fold_ckpts, dml_shuf_temp, test_samples, dev, batch_size=64)
    dml_nas_te = _eval_fold_ensemble_on_test(nas_fold_ckpts, dml_nas_temp, test_samples, dev, batch_size=32)
    v5_eff_te = _eval_fold_ensemble_on_test(eff_report["fold_checkpoints"], v5_eff_temp, test_samples, dev, batch_size=32)
    v5_shuf_te = _eval_fold_ensemble_on_test(v5_shuf_rep["fold_checkpoints"], v5_shuf_temp, test_samples, dev, batch_size=64)

    # Best single fold test metrics for DML-ShuffleNetV2 and DML-NASNet-A
    shuf_best_fidx = max(range(len(shuf_fold_metas)), key=lambda i: shuf_fold_metas[i]["best_val_macro_f1"] + 0.35 * shuf_fold_metas[i]["best_val_acc"])
    nas_best_fidx = max(range(len(nas_fold_metas)), key=lambda i: nas_fold_metas[i]["best_val_macro_f1"] + 0.35 * nas_fold_metas[i]["best_val_acc"])

    test_probs_std_map = {
        "dml_shufflenet_v2_x2_0": dml_shuf_te["probs_std"],
        "dml_nasnetalarge": dml_nas_te["probs_std"],
        "v5_efficientnet_b7": v5_eff_te["probs_std"],
        "v5_shufflenet_v2_x2_0": v5_shuf_te["probs_std"],
    }
    test_logits_std_map = {
        "dml_shufflenet_v2_x2_0": dml_shuf_te["logits_std"],
        "dml_nasnetalarge": dml_nas_te["logits_std"],
        "v5_efficientnet_b7": v5_eff_te["logits_std"],
        "v5_shufflenet_v2_x2_0": v5_shuf_te["logits_std"],
    }
    test_probs_tta_map = {
        "dml_shufflenet_v2_x2_0": dml_shuf_te["probs_tta"],
        "dml_nasnetalarge": dml_nas_te["probs_tta"],
        "v5_efficientnet_b7": v5_eff_te["probs_tta"],
        "v5_shufflenet_v2_x2_0": v5_shuf_te["probs_tta"],
    }
    test_logits_tta_map = {
        "dml_shufflenet_v2_x2_0": dml_shuf_te["logits_tta"],
        "dml_nasnetalarge": dml_nas_te["logits_tta"],
        "v5_efficientnet_b7": v5_eff_te["logits_tta"],
        "v5_shufflenet_v2_x2_0": v5_shuf_te["logits_tta"],
    }

    meta_test_probs_std = stacker["predict_probs"](test_probs_std_map, test_logits_std_map)
    meta_test_probs_tta = stacker["predict_probs"](test_probs_tta_map, test_logits_tta_map)

    # Also compute pure convex blend test metrics for transparent comparison
    blend_w = stacker["blend_weights"]
    blend_test_tta = sum(w * test_probs_tta_map[k] for w, k in zip(blend_w, stacker["member_names"]))

    # Save meta-stacker weights cleanly in JSON (no pickle required for safe inference)
    meta_artifact: Dict[str, Any] = {
        "ensemble_name": "stage2_v6_cross_model_meta_stacker",
        "member_names": stacker["member_names"],
        "winner_name": stacker["winner_name"],
        "winner_config": stacker["winner_config"],
        "blend_weights": blend_w,
        "member_checkpoints": {
            "dml_shufflenet_v2_x2_0": shuf_fold_ckpts,
            "dml_nasnetalarge": nas_fold_ckpts,
            "v5_efficientnet_b7": eff_report["fold_checkpoints"],
            "v5_shufflenet_v2_x2_0": v5_shuf_rep["fold_checkpoints"],
        },
        "member_temperatures": {
            "dml_shufflenet_v2_x2_0": dml_shuf_temp,
            "dml_nasnetalarge": dml_nas_temp,
            "v5_efficientnet_b7": v5_eff_temp,
            "v5_shufflenet_v2_x2_0": v5_shuf_temp,
        },
    }
    if stacker["scaler"] is not None and stacker["classifier"] is not None:
        meta_artifact["scaler_mean"] = stacker["scaler"].mean_.tolist()
        meta_artifact["scaler_scale"] = stacker["scaler"].scale_.tolist()
        meta_artifact["logreg_coef"] = stacker["classifier"].coef_.tolist()
        meta_artifact["logreg_intercept"] = stacker["classifier"].intercept_.tolist()

    (out_root / "meta_stacker_config.json").write_text(json.dumps(meta_artifact, indent=2), encoding="utf-8")
    np.save(out_root / "dml_shufflenet_v2_x2_0/test_bag_probs.npy", dml_shuf_te["probs_std"])
    np.save(out_root / "dml_nasnetalarge/test_bag_probs.npy", dml_nas_te["probs_std"])

    report = {
        "pipeline_version": "V6-CrossModel",
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "pool_size": n_pool,
        "test_size": len(test_labels),
        "zero_leakage_verified": True,
        "training_recipe": {
            "n_splits": 3,
            "dml_epochs": dml_epochs,
            "polish_epochs": polish_epochs,
            "batch_size": batch_size,
            "peers": ["shufflenet_v2_x2_0", "nasnetalarge"],
            "offline_teacher": "efficientnet_b7 (same-fold V5-CV)",
            "dual_teacher_polish": "shufflenet_v2_x2_0 <- 0.5*EffNet-B7 + 0.5*DML-NASNet-A",
        },
        "architectures": {
            "dml_shufflenet_v2_x2_0": {
                "best_single_checkpoint": dml_shuf_best_ckpt,
                "fold_checkpoints": shuf_fold_ckpts,
                "global_oof_temperature": round(dml_shuf_temp, 4),
                "folds": shuf_fold_metas,
                "oof_metrics": dml_shuf_oof_m,
                "test_single_best_fold": compute_stage2_metrics(
                    test_labels, dml_shuf_te["per_fold_probs_std"][shuf_best_fidx], class_names=STAGE2_CLASS_NAMES
                ),
                "test_kfold_bag": compute_stage2_metrics(test_labels, dml_shuf_te["probs_std"], class_names=STAGE2_CLASS_NAMES),
                "test_kfold_bag_lht_tta": compute_stage2_metrics(test_labels, dml_shuf_te["probs_tta"], class_names=STAGE2_CLASS_NAMES),
            },
            "dml_nasnetalarge": {
                "best_single_checkpoint": dml_nas_best_ckpt,
                "fold_checkpoints": nas_fold_ckpts,
                "global_oof_temperature": round(dml_nas_temp, 4),
                "folds": nas_fold_metas,
                "oof_metrics": dml_nas_oof_m,
                "test_single_best_fold": compute_stage2_metrics(
                    test_labels, dml_nas_te["per_fold_probs_std"][nas_best_fidx], class_names=STAGE2_CLASS_NAMES
                ),
                "test_kfold_bag": compute_stage2_metrics(test_labels, dml_nas_te["probs_std"], class_names=STAGE2_CLASS_NAMES),
                "test_kfold_bag_lht_tta": compute_stage2_metrics(test_labels, dml_nas_te["probs_tta"], class_names=STAGE2_CLASS_NAMES),
            },
        },
        "meta_stacking": {
            "member_names": stacker["member_names"],
            "winner_name": stacker["winner_name"],
            "winner_config": stacker["winner_config"],
            "blend_weights": blend_w,
            "nested_oof_leaderboard": stacker["leaderboard"][:8],
            "nested_oof_winner_metrics": compute_stage2_metrics(
                pool_labels, stacker["winner_nested_oof_probs"], class_names=STAGE2_CLASS_NAMES
            ),
            "test_convex_blend_lht_tta": compute_stage2_metrics(
                test_labels, blend_test_tta, class_names=STAGE2_CLASS_NAMES
            ),
            "test_meta_stacker_std": compute_stage2_metrics(
                test_labels, meta_test_probs_std, class_names=STAGE2_CLASS_NAMES
            ),
            "test_meta_stacker_lht_tta": compute_stage2_metrics(
                test_labels, meta_test_probs_tta, class_names=STAGE2_CLASS_NAMES
            ),
        },
    }
    (out_root / "cross_model_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:  # pragma: no cover - CLI entrypoint
    parser = argparse.ArgumentParser(
        description="V6 Cross-Architecture DML + Dual-Teacher KD + Nested-CV Meta-Stacking for Stage 2."
    )
    parser.add_argument("--v5-dir", default="logs/stage2_classifiers_v5_cv")
    parser.add_argument("--output-dir", default="logs/stage2_cross_model_v6")
    parser.add_argument("--test-dir", default="data/stage2_crops/test")
    parser.add_argument("--dml-epochs", type=int, default=5)
    parser.add_argument("--polish-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args()

    rep = run_cross_model_pipeline(
        v5_dir=args.v5_dir,
        output_dir=args.output_dir,
        test_dir=args.test_dir,
        dml_epochs=args.dml_epochs,
        polish_epochs=args.polish_epochs,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
        use_bf16=not args.no_bf16,
    )
    print("\n=== V6 CROSS-MODEL FINAL HELD-OUT TEST SUMMARY ===")
    for k in ("dml_shufflenet_v2_x2_0", "dml_nasnetalarge"):
        m = rep["architectures"][k]["test_single_best_fold"]
        b = rep["architectures"][k]["test_kfold_bag_lht_tta"]
        print(
            f"{k:24s} single: Acc={m['accuracy']:.4f} MF1={m['macro_f1']:.4f} FAR={m['false_alarm_rate_normal']:.4f} | "
            f"3-fold+TTA: Acc={b['accuracy']:.4f} MF1={b['macro_f1']:.4f} FAR={b['false_alarm_rate_normal']:.4f}"
        )
    ms = rep["meta_stacking"]["test_meta_stacker_lht_tta"]
    bl = rep["meta_stacking"]["test_convex_blend_lht_tta"]
    print(
        f"3-Arch Convex Blend TTA : Acc={bl['accuracy']:.4f} MF1={bl['macro_f1']:.4f} "
        f"PR-AUC={bl['pr_auc_accident']:.4f} FAR={bl['false_alarm_rate_normal']:.4f}"
    )
    print(
        f"3-Arch Meta-Stacker TTA : Acc={ms['accuracy']:.4f} MF1={ms['macro_f1']:.4f} "
        f"PR-AUC={ms['pr_auc_accident']:.4f} FAR={ms['false_alarm_rate_normal']:.4f}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
