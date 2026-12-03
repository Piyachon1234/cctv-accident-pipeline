"""Unified leak-free 3-fold Stage 2 trainer: EffNet-B7 teacher + Cross-Model DML (ShuffleNetV2 <-> NASNet-A) + Nested-CV Meta-Stacker."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.common.config import STAGE2_CLASS_NAMES, load_jsonl
from src.training.stage2_models import (
    CropDataset,
    DualViewTeacherDataset,
    LogitAdjustedLoss,
    ModelEMA,
    TemperatureScaler,
    build_balanced_sampler,
    build_stage2_model,
    build_stage2_transforms,
    compute_ece,
    get_model_spec,
    seed_everything,
    select_device,
    set_frozen_batchnorm_eval,
    tune_per_class_thresholds,
)


def _clear_device_cache(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def _amp_ctx(device: str, use_bf16: bool) -> Any:
    if use_bf16 and device in ("mps", "cuda"):
        return torch.autocast(device_type=device, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _probs_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / max(float(temperature), 0.1)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def _score_val_logits(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    preds = logits.argmax(axis=1)
    acc = float(np.mean(preds == labels))
    per_f1 = f1_score(labels, preds, labels=list(range(len(STAGE2_CLASS_NAMES))), average=None, zero_division=0)
    mf1 = float(np.mean(per_f1))
    acc4_f1 = float(np.mean(per_f1[1:]))
    norm = labels == 0
    far = float(np.mean(preds[norm] != 0)) if np.any(norm) else 0.0
    return {
        "val_acc": round(acc, 5),
        "val_macro_f1": round(mf1, 5),
        "val_acc4_f1": round(acc4_f1, 5),
        "val_far": round(far, 5),
        "score": round(mf1 + 0.35 * acc - 0.15 * max(0.0, far - 0.025), 5),
    }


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
    """Task loss + detached peer KL (Deep Mutual Learning) + detached teacher KL (Knowledge Distillation)."""
    loss = task_criterion(student_logits, targets)
    t = float(temperature)
    log_s = F.log_softmax(student_logits / t, dim=-1)
    if peer_logits is not None and alpha_dml > 0.0:
        loss = loss + alpha_dml * F.kl_div(log_s, F.softmax(peer_logits.detach() / t, dim=-1), reduction="batchmean") * (t * t)
    if teacher_logits is not None and alpha_kd > 0.0:
        loss = loss + alpha_kd * F.kl_div(log_s, F.softmax(teacher_logits.detach() / t, dim=-1), reduction="batchmean") * (t * t)
    return loss


@torch.no_grad()
def evaluate_model_logits(model: nn.Module, loader: DataLoader, device: str, use_bf16: bool = True) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_z, all_y = [], []
    tot_ce, n = 0.0, 0
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        with _amp_ctx(device, use_bf16):
            z = model(x)
        z = z.float()
        tot_ce += float(F.cross_entropy(z, y, reduction="sum").item())
        n += int(y.size(0))
        all_z.append(z.cpu().numpy())
        all_y.append(y.cpu().numpy())
    return np.concatenate(all_z, axis=0), np.concatenate(all_y, axis=0), tot_ce / max(1, n)


def _eval_and_update_best(
    cands: Sequence[Tuple[str, nn.Module]],
    val_loader: DataLoader,
    device: str,
    use_bf16: bool,
    epoch: int,
    train_loss: float,
    best_box: Dict[str, Any],
) -> Dict[str, Any]:
    ep_best: Optional[Dict[str, Any]] = None
    ep_mod, ep_z, ep_y = None, None, None
    for tag, mod in cands:
        vl, vy, vce = evaluate_model_logits(mod, val_loader, device, use_bf16=use_bf16)
        ms = _score_val_logits(vl, vy)
        ms.update({"epoch": epoch, "source": tag, "train_loss": round(train_loss, 5), "val_ce": round(vce, 5)})
        if ep_best is None or ms["score"] > ep_best["score"]:
            ep_best, ep_mod, ep_z, ep_y = ms, mod, vl, vy
    assert ep_best is not None and ep_mod is not None
    if ep_best["score"] > best_box["score"]:
        best_box.update({
            "score": ep_best["score"],
            "metrics": dict(ep_best),
            "logits": ep_z,
            "labels": ep_y,
            "state": {k: v.detach().cpu().clone() for k, v in ep_mod.state_dict().items()},
        })
    return ep_best


def _save_stage2_ckpt(
    ckpt_path: Path, model_name: str, state: Dict[str, torch.Tensor], val_logits: np.ndarray, val_labels: np.ndarray, metrics: Dict[str, Any]
) -> Tuple[float, Dict[str, float]]:
    spec = get_model_spec(model_name)
    ts = TemperatureScaler()
    temp = ts.fit(torch.tensor(val_logits, dtype=torch.float32), torch.tensor(val_labels, dtype=torch.long))
    probs = _probs_from_logits(val_logits, temp)
    taus = tune_per_class_thresholds(probs, val_labels, STAGE2_CLASS_NAMES, target_far=0.015)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": spec.name,
        "state_dict": state,
        "class_names": list(STAGE2_CLASS_NAMES),
        "num_classes": len(STAGE2_CLASS_NAMES),
        "img_size": spec.vram_img_size,
        "vram_saving": True,
        "mean": list(spec.mean),
        "std": list(spec.std),
        "temperature": float(temp),
        "ece": float(compute_ece(probs, val_labels)),
        "per_class_thresholds": taus,
        "best_metrics": metrics,
    }, ckpt_path)
    return float(temp), taus


@torch.no_grad()
def predict_logits_from_ckpt(
    ckpt_path: str | Path, samples: Sequence[Tuple[str | Path, int]], device: str, batch_size: int = 64, scale_temp: bool = True
) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m_name = str(ckpt["model_name"])
    model = build_stage2_model(m_name, num_classes=len(STAGE2_CLASS_NAMES), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    tf = build_stage2_transforms(m_name, is_train=False, vram_saving=bool(ckpt.get("vram_saving", True)))
    loader = DataLoader(CropDataset(samples, tf), batch_size=batch_size, shuffle=False, num_workers=0)
    z, _, _ = evaluate_model_logits(model, loader, device, use_bf16=(device in ("mps", "cuda")))
    if scale_temp:
        z = z / max(float(ckpt.get("temperature", 1.0)), 0.1)
    return z.astype(np.float32)


def load_stage2_pool_with_groups(
    data_dir: str | Path = "data/stage2_crops",
    prov_path: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    splits: Sequence[str] = ("train", "val"),
) -> Tuple[List[Tuple[str, int]], List[str]]:
    """Load verified Stage 2 crops and exact video_id groups strictly from provenance JSONL."""
    cls_to_idx = {c: i for i, c in enumerate(STAGE2_CLASS_NAMES)}
    split_set = set(splits)
    prov_recs = load_jsonl(prov_path)
    if prov_recs:
        samples: List[Tuple[str, int]] = []
        groups: List[str] = []
        for rec in prov_recs:
            sp = str(rec.get("split", ""))
            cls_name = str(rec.get("class_name", ""))
            if sp not in split_set or cls_name not in cls_to_idx:
                continue
            cp = Path(str(rec.get("crop_path", "")))
            if not cp.exists():
                cp = Path(data_dir) / sp / cls_name / cp.name
            if cp.exists():
                samples.append((str(cp), cls_to_idx[cls_name]))
                groups.append(str(rec.get("video_id", cp.stem)))
        if samples:
            return samples, groups

    samples, groups = [], []
    for sp in splits:
        for c_idx, cls_name in enumerate(STAGE2_CLASS_NAMES):
            c_dir = Path(data_dir) / sp / cls_name
            if not c_dir.exists():
                continue
            for img_p in sorted(c_dir.glob("*.jpg")):
                samples.append((str(img_p), c_idx))
                groups.append(img_p.stem.rsplit("_c", 1)[0])
    return samples, groups


# ---------------------------------------------------------------------------
# Phase A: Fold-Matched EfficientNet-B7 Teacher
# ---------------------------------------------------------------------------

def _train_effnet_fold(
    fold_idx: int,
    train_samples: List[Tuple[str, int]],
    val_samples: List[Tuple[str, int]],
    ckpt_path: Path,
    device: str,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 3.5e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    seed_everything(seed + fold_idx * 31)
    use_bf16 = device == "cuda"
    print(f"[EffNet-B7 F{fold_idx}] Starting {epochs} epochs on {device} (train={len(train_samples)}, val={len(val_samples)})...", flush=True)
    tf_tr = build_stage2_transforms("efficientnet_b7", is_train=True, vram_saving=True)
    tf_ev = build_stage2_transforms("efficientnet_b7", is_train=False, vram_saving=True)
    y_tr = [y for _, y in train_samples]
    counts = np.bincount(y_tr, minlength=len(STAGE2_CLASS_NAMES)).astype(np.float64)
    priors = (np.maximum(counts, 1.0) ** 0.5)
    priors = (priors / priors.sum()).tolist()

    tr_loader = DataLoader(CropDataset(train_samples, tf_tr), batch_size=batch_size, sampler=build_balanced_sampler(y_tr, len(STAGE2_CLASS_NAMES), 0.5), num_workers=0)
    va_loader = DataLoader(CropDataset(val_samples, tf_ev), batch_size=batch_size * 2, shuffle=False, num_workers=0)

    model = build_stage2_model("efficientnet_b7", num_classes=len(STAGE2_CLASS_NAMES), pretrained=True, dropout=0.5).to(device)
    ema = ModelEMA(model, decay=0.992)
    crit = LogitAdjustedLoss(priors, tau=0.35, label_smoothing=0.05, focal_gamma=1.5)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-5)

    best: Dict[str, Any] = {"score": -1e9, "state": None, "logits": None, "labels": None, "metrics": {}}
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        set_frozen_batchnorm_eval(model)
        tot_l, seen = 0.0, 0
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, use_bf16):
                z = model(x)
            loss = crit(z.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            ema.update(model)
            tot_l += float(loss.item()) * int(y.size(0))
            seen += int(y.size(0))
        sched.step()
        cands = [("raw", model)] + ([("ema", ema.ema)] if ep >= 2 else [])
        em = _eval_and_update_best(cands, va_loader, device, use_bf16, ep, tot_l / max(1, seen), best)
        print(f"[EffNet-B7 F{fold_idx} Ep {ep}/{epochs} {time.perf_counter()-t0:.0f}s] acc={em['val_acc']:.4f} mf1={em['val_macro_f1']:.4f}", flush=True)

    temp, _ = _save_stage2_ckpt(ckpt_path, "efficientnet_b7", best["state"], best["logits"], best["labels"], best["metrics"])
    return best["logits"].astype(np.float32), {"fold": fold_idx, "checkpoint": str(ckpt_path), "temperature": temp, **best["metrics"]}


# ---------------------------------------------------------------------------
# Phase B: Cross-Model Online DML (ShuffleNetV2 <-> NASNet-A) + EffNet KD + Polish
# ---------------------------------------------------------------------------

def _train_dml_fold(
    fold_idx: int,
    train_samples: List[Tuple[str, int]],
    val_samples: List[Tuple[str, int]],
    effnet_ckpt: Path,
    shuf_ckpt: Path,
    nas_ckpt: Path,
    device: str,
    dml_epochs: int = 5,
    polish_epochs: int = 3,
    batch_size: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    seed_everything(seed + fold_idx * 101)
    use_bf16 = device in ("mps", "cuda")
    eff_tr_z = predict_logits_from_ckpt(effnet_ckpt, train_samples, device=device, batch_size=64, scale_temp=True)

    tf_s_tr, tf_s_ev = build_stage2_transforms("shufflenet_v2_x2_0", True), build_stage2_transforms("shufflenet_v2_x2_0", False)
    tf_n_tr, tf_n_ev = build_stage2_transforms("nasnetalarge", True), build_stage2_transforms("nasnetalarge", False)
    y_tr = [y for _, y in train_samples]
    counts = np.bincount(y_tr, minlength=len(STAGE2_CLASS_NAMES)).astype(np.float64)
    priors = (np.maximum(counts, 1.0) ** 0.5)
    priors = (priors / priors.sum()).tolist()
    crit = LogitAdjustedLoss(priors, tau=0.35, label_smoothing=0.05, focal_gamma=1.5)

    dml_loader = DataLoader(
        DualViewTeacherDataset(train_samples, tf_s_tr, tf_n_tr, eff_tr_z),
        batch_size=batch_size,
        sampler=build_balanced_sampler(y_tr, len(STAGE2_CLASS_NAMES), 0.5),
        num_workers=0,
    )
    val_s_loader = DataLoader(CropDataset(val_samples, tf_s_ev), batch_size=64, shuffle=False, num_workers=0)
    val_n_loader = DataLoader(CropDataset(val_samples, tf_n_ev), batch_size=32, shuffle=False, num_workers=0)

    m_s = build_stage2_model("shufflenet_v2_x2_0", len(STAGE2_CLASS_NAMES), True, 0.5).to(device)
    m_n = build_stage2_model("nasnetalarge", len(STAGE2_CLASS_NAMES), True, 0.5).to(device)
    ema_s, ema_n = ModelEMA(m_s, 0.992), ModelEMA(m_n, 0.992)
    opt_s = torch.optim.AdamW([p for p in m_s.parameters() if p.requires_grad], lr=5e-4, weight_decay=1.5e-2)
    opt_n = torch.optim.AdamW([p for p in m_n.parameters() if p.requires_grad], lr=3.5e-4, weight_decay=1.5e-2)
    sch_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=max(1, dml_epochs), eta_min=1e-5)
    sch_n = torch.optim.lr_scheduler.CosineAnnealingLR(opt_n, T_max=max(1, dml_epochs), eta_min=1e-5)

    best_s: Dict[str, Any] = {"score": -1e9, "state": None, "logits": None, "labels": None, "metrics": {}}
    best_n: Dict[str, Any] = {"score": -1e9, "state": None, "logits": None, "labels": None, "metrics": {}}

    for ep in range(1, dml_epochs + 1):
        t0 = time.perf_counter()
        m_s.train(); m_n.train()
        set_frozen_batchnorm_eval(m_s); set_frozen_batchnorm_eval(m_n)
        ls_tot = ln_tot = 0.0
        seen = 0
        for xs, xn, y, zt in dml_loader:
            xs, xn, y, zt = xs.to(device), xn.to(device), y.to(device), zt.to(device)
            opt_s.zero_grad(set_to_none=True); opt_n.zero_grad(set_to_none=True)
            with _amp_ctx(device, use_bf16):
                zs, zn = m_s(xs), m_n(xn)
            zs_f, zn_f = zs.float(), zn.float()
            loss_s = compute_dml_kd_loss(zs_f, y, crit, peer_logits=zn_f, teacher_logits=zt, alpha_dml=0.25, alpha_kd=0.20)
            loss_n = compute_dml_kd_loss(zn_f, y, crit, peer_logits=zs_f, teacher_logits=zt, alpha_dml=0.25, alpha_kd=0.20)
            loss_s.backward(); loss_n.backward()
            torch.nn.utils.clip_grad_norm_([p for p in m_s.parameters() if p.requires_grad], 1.0)
            torch.nn.utils.clip_grad_norm_([p for p in m_n.parameters() if p.requires_grad], 1.0)
            opt_s.step(); opt_n.step()
            ema_s.update(m_s); ema_n.update(m_n)
            bs = int(y.size(0))
            ls_tot += float(loss_s.item()) * bs
            ln_tot += float(loss_n.item()) * bs
            seen += bs
        sch_s.step(); sch_n.step()
        cs = [("raw", m_s)] + ([("ema", ema_s.ema)] if ep >= 2 else [])
        cn = [("raw", m_n)] + ([("ema", ema_n.ema)] if ep >= 2 else [])
        ms = _eval_and_update_best(cs, val_s_loader, device, use_bf16, ep, ls_tot / max(1, seen), best_s)
        mn = _eval_and_update_best(cn, val_n_loader, device, use_bf16, ep, ln_tot / max(1, seen), best_n)
        print(f"[DML F{fold_idx} Ep {ep}/{dml_epochs} {time.perf_counter()-t0:.0f}s] Shuf acc={ms['val_acc']:.4f} mf1={ms['val_macro_f1']:.4f} | NAS acc={mn['val_acc']:.4f} mf1={mn['val_macro_f1']:.4f}", flush=True)

    nas_t, _ = _save_stage2_ckpt(nas_ckpt, "nasnetalarge", best_n["state"], best_n["logits"], best_n["labels"], best_n["metrics"])
    del m_n, ema_n, opt_n
    if device == "mps":
        torch.mps.empty_cache()

    # Phase 2: Dual-Teacher ShuffleNetV2 Polish (0.5 EffNet-B7 + 0.5 DML-NASNet-A)
    if polish_epochs > 0:
        nas_tr_z = predict_logits_from_ckpt(nas_ckpt, train_samples, device=device, batch_size=32, scale_temp=True)
        dual_z = (0.5 * eff_tr_z + 0.5 * nas_tr_z).astype(np.float32)
        m_s.load_state_dict(best_s["state"])
        m_s.to(device)
        ema_s = ModelEMA(m_s, 0.992)
        opt_p2 = torch.optim.AdamW([p for p in m_s.parameters() if p.requires_grad], lr=2.2e-4, weight_decay=1.5e-2)
        sch_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=max(1, polish_epochs), eta_min=1e-5)
        p2_loader = DataLoader(DualViewTeacherDataset(train_samples, tf_s_tr, None, dual_z), batch_size=64, sampler=build_balanced_sampler(y_tr, len(STAGE2_CLASS_NAMES), 0.5), num_workers=0)
        for ep in range(1, polish_epochs + 1):
            m_s.train(); set_frozen_batchnorm_eval(m_s)
            tot_l, seen = 0.0, 0
            for xs, y, zd in p2_loader:
                xs, y, zd = xs.to(device), y.to(device), zd.to(device)
                opt_p2.zero_grad(set_to_none=True)
                with _amp_ctx(device, use_bf16):
                    zs = m_s(xs)
                loss = compute_dml_kd_loss(zs.float(), y, crit, teacher_logits=zd, alpha_dml=0.0, alpha_kd=0.40)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in m_s.parameters() if p.requires_grad], 1.0)
                opt_p2.step(); ema_s.update(m_s)
                tot_l += float(loss.item()) * int(y.size(0)); seen += int(y.size(0))
            sch_p2.step()
            em = _eval_and_update_best([("raw", m_s), ("ema", ema_s.ema)], val_s_loader, device, use_bf16, dml_epochs + ep, tot_l / max(1, seen), best_s)
            print(f"[Polish F{fold_idx} Ep {ep}/{polish_epochs}] Shuf acc={em['val_acc']:.4f} mf1={em['val_macro_f1']:.4f}", flush=True)

    shuf_t, _ = _save_stage2_ckpt(shuf_ckpt, "shufflenet_v2_x2_0", best_s["state"], best_s["logits"], best_s["labels"], best_s["metrics"])
    return {
        "shuf_logits": best_s["logits"].astype(np.float32),
        "nas_logits": best_n["logits"].astype(np.float32),
        "shuf_meta": {"fold": fold_idx, "checkpoint": str(shuf_ckpt), "temperature": shuf_t, **best_s["metrics"]},
        "nas_meta": {"fold": fold_idx, "checkpoint": str(nas_ckpt), "temperature": nas_t, **best_n["metrics"]},
    }


# ---------------------------------------------------------------------------
# Phase C: Strictly Leakage-Free Nested-CV Meta-Stacker
# ---------------------------------------------------------------------------

def build_stacking_features(probs_list: Sequence[np.ndarray], logits_list: Sequence[np.ndarray]) -> np.ndarray:
    feats = []
    for p, z in zip(probs_list, logits_list):
        ent = -np.sum(np.clip(p, 1e-7, 1.0) * np.log(np.clip(p, 1e-7, 1.0)), axis=1, keepdims=True)
        feats.extend([z, p, ent, p.max(axis=1, keepdims=True)])
    for i in range(len(probs_list)):
        for j in range(i + 1, len(probs_list)):
            feats.append(probs_list[i] - probs_list[j])
    return np.concatenate(feats, axis=1).astype(np.float64)


def fit_nested_cv_meta_stacker(
    raw_oof_logits: Dict[str, np.ndarray],
    labels: np.ndarray,
    video_groups: Sequence[str],
    max_far: float = 0.02,
    seed: int = 42,
) -> Dict[str, Any]:
    """Select optimal blend / logistic stacker via nested group-CV with strict per-fold temperature calibration."""
    names = list(raw_oof_logits.keys())
    k = len(names)
    rng = np.random.default_rng(seed)
    sgkf = StratifiedGroupKFold(n_splits=3)
    folds = list(sgkf.split(np.zeros(len(labels)), labels, video_groups))

    # Candidate convex weight vectors (dirichlet + uniform + singletons)
    weight_grid = [np.ones(k) / k] + [np.eye(k)[i] for i in range(k)] + list(rng.dirichlet(np.ones(k), size=80))

    # Per-fold strictly fitted temperature scaling (zero global OOF leakage)
    fold_temps: List[Dict[str, float]] = []
    for tr_idx, _ in folds:
        ft = {}
        y_t = torch.tensor(labels[tr_idx], dtype=torch.long)
        for nm in names:
            ts = TemperatureScaler()
            ft[nm] = ts.fit(torch.tensor(raw_oof_logits[nm][tr_idx], dtype=torch.float32), y_t)
        fold_temps.append(ft)

    def _eval_preds(probs: np.ndarray) -> Tuple[float, float, float, float]:
        preds = probs.argmax(axis=1)
        acc = float(np.mean(preds == labels))
        mf1 = float(f1_score(labels, preds, average="macro", zero_division=0))
        norm = labels == 0
        far = float(np.mean(preds[norm] != 0)) if np.any(norm) else 0.0
        pen = 0.25 * max(0.0, far - max_far)
        return mf1 + 0.35 * acc - pen, acc, mf1, far

    # Evaluate convex blends out-of-fold
    best_name, best_score, best_cfg, best_oof = "convex_blend", -1e9, {}, np.zeros((len(labels), len(STAGE2_CLASS_NAMES)))
    for w in weight_grid:
        oof_p = np.zeros((len(labels), len(STAGE2_CLASS_NAMES)), dtype=np.float64)
        for fi, (_, va_idx) in enumerate(folds):
            p_sum = sum(w[i] * _probs_from_logits(raw_oof_logits[nm][va_idx], fold_temps[fi][nm]) for i, nm in enumerate(names))
            oof_p[va_idx] = p_sum / np.maximum(p_sum.sum(axis=1, keepdims=True), 1e-12)
        sc, acc, mf1, far = _eval_preds(oof_p)
        if sc > best_score:
            best_score, best_name, best_oof = sc, "convex_blend", oof_p
            best_cfg = {"type": "convex_blend", "weights": [round(float(v), 5) for v in w], "oof_acc": round(acc, 5), "oof_macro_f1": round(mf1, 5), "oof_far": round(far, 5)}

    # Also test regularized logistic meta-stacker
    for c_val in (0.05, 0.2, 1.0):
        oof_p = np.zeros((len(labels), len(STAGE2_CLASS_NAMES)), dtype=np.float64)
        for fi, (tr_idx, va_idx) in enumerate(folds):
            tr_p = [_probs_from_logits(raw_oof_logits[nm][tr_idx], fold_temps[fi][nm]) for nm in names]
            va_p = [_probs_from_logits(raw_oof_logits[nm][va_idx], fold_temps[fi][nm]) for nm in names]
            tr_z = [raw_oof_logits[nm][tr_idx] / fold_temps[fi][nm] for nm in names]
            va_z = [raw_oof_logits[nm][va_idx] / fold_temps[fi][nm] for nm in names]
            scaler = StandardScaler().fit(build_stacking_features(tr_p, tr_z))
            clf = LogisticRegression(C=c_val, max_iter=500)
            clf.fit(scaler.transform(build_stacking_features(tr_p, tr_z)), labels[tr_idx])
            oof_p[va_idx] = clf.predict_proba(scaler.transform(build_stacking_features(va_p, va_z)))
        sc, acc, mf1, far = _eval_preds(oof_p)
        if sc > best_score:
            best_score, best_name, best_oof = sc, f"logreg_C{c_val}", oof_p
            best_cfg = {"type": "logreg", "C": c_val, "oof_acc": round(acc, 5), "oof_macro_f1": round(mf1, 5), "oof_far": round(far, 5)}

    # Fit final production parameters on full OOF
    full_temps = {}
    y_all = torch.tensor(labels, dtype=torch.long)
    for nm in names:
        ts = TemperatureScaler()
        full_temps[nm] = round(ts.fit(torch.tensor(raw_oof_logits[nm], dtype=torch.float32), y_all), 5)

    if best_cfg["type"] == "logreg":
        all_p = [_probs_from_logits(raw_oof_logits[nm], full_temps[nm]) for nm in names]
        all_z = [raw_oof_logits[nm] / full_temps[nm] for nm in names]
        X_all = build_stacking_features(all_p, all_z)
        scaler = StandardScaler().fit(X_all)
        clf = LogisticRegression(C=best_cfg["C"], max_iter=500).fit(scaler.transform(X_all), labels)
        best_cfg.update({
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coef": clf.coef_.tolist(),
            "intercept": clf.intercept_.tolist(),
        })

    taus = tune_per_class_thresholds(best_oof, labels, STAGE2_CLASS_NAMES, target_far=max_far)
    return {
        "winner_name": best_name,
        "member_names": names,
        "member_temperatures": full_temps,
        "winner_config": best_cfg,
        "per_class_thresholds": taus,
    }


def apply_meta_stacker(meta_cfg: Dict[str, Any], raw_logits_by_model: Dict[str, np.ndarray]) -> np.ndarray:
    """Apply saved convex-blend or logreg meta_stacker.json to raw logits dict -> (N, 5) probabilities."""
    names = list(meta_cfg["member_names"])
    temps = meta_cfg["member_temperatures"]
    wcfg = meta_cfg["winner_config"]
    probs_list = [_probs_from_logits(raw_logits_by_model[nm], temps[nm]) for nm in names]
    if wcfg["type"] == "convex_blend":
        weights = np.asarray(wcfg["weights"], dtype=np.float64)
        fused = sum(w * p for w, p in zip(weights, probs_list))
        return fused / np.maximum(fused.sum(axis=1, keepdims=True), 1e-12)
    z_list = [raw_logits_by_model[nm] / max(float(temps[nm]), 0.1) for nm in names]
    X = build_stacking_features(probs_list, z_list)
    X_s = (X - np.asarray(wcfg["scaler_mean"])) / np.maximum(np.asarray(wcfg["scaler_scale"]), 1e-9)
    logits = X_s @ np.asarray(wcfg["coef"]).T + np.asarray(wcfg["intercept"])
    return _probs_from_logits(logits, 1.0)


# ---------------------------------------------------------------------------
# Full End-to-End Stage 2 Orchestrator
# ---------------------------------------------------------------------------

def train_stage2_cross_model(
    data_dir: str | Path = "data/stage2_crops",
    prov_path: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    models_dir: str | Path = "models/stage2",
    report_path: str | Path = "logs/stage2_training_report.json",
    effnet_epochs: int = 8,
    dml_epochs: int = 5,
    polish_epochs: int = 3,
    batch_size: int = 32,
    device: Optional[str] = None,
    seed: int = 42,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train 3-fold EffNet-B7 -> 3-fold Cross-Model DML (ShuffleNetV2 <-> NASNet-A) -> Meta-Stacker."""
    t_start = time.perf_counter()
    dev = select_device(device)
    m_dir = Path(models_dir)
    m_dir.mkdir(parents=True, exist_ok=True)

    samples, groups = load_stage2_pool_with_groups(data_dir, prov_path, splits=("train", "val"))
    labels = np.array([y for _, y in samples], dtype=int)
    print(f"[Stage 2] Pool={len(samples)} crops across {len(set(groups))} video groups on device={dev}", flush=True)
    sgkf = StratifiedGroupKFold(n_splits=3)

    oof_eff = np.zeros((len(samples), len(STAGE2_CLASS_NAMES)), dtype=np.float32)
    oof_shuf = np.zeros_like(oof_eff)
    oof_nas = np.zeros_like(oof_eff)
    fold_logs: List[Dict[str, Any]] = []
    ckpts: Dict[str, List[str]] = {"efficientnet_b7": [], "shufflenet_v2_dml": [], "nasnetalarge_dml": []}

    def _reload_oof(ckpt_p: Path, va_s: List[Tuple[str, int]], fold_i: int) -> Tuple[np.ndarray, Dict[str, Any]]:
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        z = predict_logits_from_ckpt(ckpt_p, va_s, dev, batch_size=64, scale_temp=False)
        _clear_device_cache(dev)
        meta = {"fold": fold_i, "checkpoint": str(ckpt_p), "temperature": float(ckpt.get("temperature", 1.0)), **(ckpt.get("best_metrics") or {})}
        return z, meta

    for fi, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(samples)), labels, groups)):
        tr_s = [samples[i] for i in tr_idx]
        va_s = [samples[i] for i in va_idx]
        assert set(groups[i] for i in tr_idx).isdisjoint(groups[i] for i in va_idx), "Fold video_id overlap!"

        eff_p = m_dir / f"efficientnet_b7_fold{fi}.pt"
        shuf_p = m_dir / f"shufflenet_v2_dml_fold{fi}.pt"
        nas_p = m_dir / f"nasnetalarge_dml_fold{fi}.pt"

        if resume and eff_p.exists():
            print(f"[Stage 2 F{fi}] Resuming cached {eff_p.name}...", flush=True)
            eff_z, eff_meta = _reload_oof(eff_p, va_s, fi)
        else:
            eff_z, eff_meta = _train_effnet_fold(fi, tr_s, va_s, eff_p, dev, epochs=effnet_epochs, batch_size=batch_size, seed=seed)
            _clear_device_cache(dev)

        if resume and shuf_p.exists() and nas_p.exists():
            print(f"[Stage 2 F{fi}] Resuming cached {shuf_p.name} & {nas_p.name}...", flush=True)
            shuf_z, shuf_meta = _reload_oof(shuf_p, va_s, fi)
            nas_z, nas_meta = _reload_oof(nas_p, va_s, fi)
            dml_res = {"shuf_logits": shuf_z, "nas_logits": nas_z, "shuf_meta": shuf_meta, "nas_meta": nas_meta}
        else:
            dml_res = _train_dml_fold(fi, tr_s, va_s, eff_p, shuf_p, nas_p, dev, dml_epochs=dml_epochs, polish_epochs=polish_epochs, batch_size=batch_size, seed=seed)
            _clear_device_cache(dev)

        oof_eff[va_idx] = eff_z
        oof_shuf[va_idx] = dml_res["shuf_logits"]
        oof_nas[va_idx] = dml_res["nas_logits"]
        ckpts["efficientnet_b7"].append(str(eff_p))
        ckpts["shufflenet_v2_dml"].append(str(shuf_p))
        ckpts["nasnetalarge_dml"].append(str(nas_p))
        fold_logs.append({"fold": fi, "efficientnet_b7": eff_meta, "shufflenet_v2_dml": dml_res["shuf_meta"], "nasnetalarge_dml": dml_res["nas_meta"]})

    meta = fit_nested_cv_meta_stacker(
        {"shufflenet_v2_dml": oof_shuf, "nasnetalarge_dml": oof_nas, "efficientnet_b7": oof_eff},
        labels, groups, max_far=0.02, seed=seed,
    )
    meta["member_checkpoints"] = ckpts
    meta_path = m_dir / "meta_stacker.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    report = {
        "device": dev,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        "pool_size": len(samples),
        "meta_stacker_path": str(meta_path),
        "meta_stacker": {k: v for k, v in meta.items() if k != "winner_config"} | {
            "winner_summary": {k: v for k, v in meta["winner_config"].items() if k not in {"scaler_mean", "scaler_scale", "coef", "intercept"}}
        },
        "folds": fold_logs,
    }
    rp = Path(report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Train unified 3-fold Stage 2 Cross-Model + Meta-Stacker.")
    p.add_argument("--data-dir", default="data/stage2_crops")
    p.add_argument("--prov-path", default="data/cleaned/stage2_crops_provenance.jsonl")
    p.add_argument("--models-dir", default="models/stage2")
    p.add_argument("--effnet-epochs", type=int, default=8)
    p.add_argument("--dml-epochs", type=int, default=5)
    p.add_argument("--polish-epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default=None)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    print(json.dumps(train_stage2_cross_model(
        args.data_dir, args.prov_path, args.models_dir,
        effnet_epochs=args.effnet_epochs, dml_epochs=args.dml_epochs,
        polish_epochs=args.polish_epochs, batch_size=args.batch_size, device=args.device,
        resume=args.resume,
    ), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
