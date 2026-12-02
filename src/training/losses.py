"""Class-imbalance losses, post-hoc Temperature Scaling calibration, ECE,
and per-class confidence threshold tuning for Stage 2 classifiers.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.constants import STAGE2_CLASS_NAMES


def compute_class_weights(
    class_counts: Sequence[int],
    strategy: str = "effective_num",
    beta: float = 0.999,
) -> torch.Tensor:
    """Compute normalized per-class weights to counter 0_normal_traffic dominance."""
    counts = np.asarray(class_counts, dtype=np.float64)
    safe_counts = np.maximum(counts, 1.0)
    if strategy == "inverse_freq":
        weights = safe_counts.sum() / (len(safe_counts) * safe_counts)
    elif strategy == "effective_num":
        effective = 1.0 - np.power(beta, safe_counts)
        weights = (1.0 - beta) / np.maximum(effective, 1e-8)
    else:
        raise ValueError(f"Unknown class weight strategy: {strategy}")

    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def _focal_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    gamma: float = 0.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Shared multi-class CE / Focal Loss supporting both hard integer and soft Mixup targets."""
    if targets.ndim == 2:
        num_classes = logits.size(-1)
        smooth_t = (1.0 - label_smoothing) * targets + (label_smoothing / max(1, num_classes))
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs).clamp(min=1e-7, max=1.0)
        per_cls = -smooth_t * log_probs
        if weight is not None:
            per_cls = per_cls * weight.unsqueeze(0)
        ce_loss = per_cls.sum(dim=-1)
        if gamma > 0.0:
            pt = (targets * probs).sum(dim=-1).clamp(min=1e-7, max=1.0)
            return (torch.pow(1.0 - pt, gamma) * ce_loss).mean()
        return ce_loss.mean()

    ce_loss = F.cross_entropy(
        logits,
        targets,
        weight=weight,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    if gamma <= 0.0:
        return ce_loss.mean()
    log_pt = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    pt = torch.exp(log_pt).clamp(min=1e-7, max=1.0)
    return (torch.pow(1.0 - pt, gamma) * ce_loss).mean()


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights, label smoothing, and Mixup soft targets."""

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = self.alpha.to(logits.device) if self.alpha is not None else None
        return _focal_ce_loss(logits, targets, weight=weight, gamma=self.gamma, label_smoothing=self.label_smoothing)


class LogitAdjustedLoss(nn.Module):
    """Long-tail Logit-Adjusted Cross-Entropy / Focal Loss (Menon et al., ICLR 2021).

    Shifts training logits by ``tau * log(class_priors)`` to enforce wider decision margins
    for rare accident subtypes without oversampling memorization. Supports both hard integer
    targets and soft Mixup targets.
    """

    def __init__(
        self,
        class_priors: Sequence[float],
        tau: float = 0.5,
        label_smoothing: float = 0.0,
        focal_gamma: float = 0.0,
        weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        priors = torch.tensor(list(class_priors), dtype=torch.float32).clamp(min=1e-6)
        priors = priors / priors.sum()
        self.register_buffer("log_priors", torch.log(priors))
        self.tau = float(tau)
        self.label_smoothing = float(label_smoothing)
        self.focal_gamma = float(focal_gamma)
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adj_logits = logits + self.tau * self.log_priors.to(logits.device).unsqueeze(0)
        weight = self.weight.to(logits.device) if self.weight is not None else None
        return _focal_ce_loss(
            adj_logits, targets, weight=weight, gamma=self.focal_gamma, label_smoothing=self.label_smoothing
        )


class TemperatureScaler(nn.Module):
    """Single-parameter post-hoc Temperature Scaling for calibrated alert probabilities."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor([np.log(max(init_temp, 0.05))], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).clamp(min=0.05, max=20.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temp).clamp(min=0.05, max=20.0).to(logits.device)
        return logits / temp

    def fit(self, logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 50) -> float:
        """Optimize scalar temperature on validation logits using L-BFGS NLL minimization."""
        device = logits.device
        self.to(device)
        logits_det = logits.detach().float()
        labels_det = labels.detach().long()
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.05, max_iter=max_iter)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits_det), labels_det)
            loss.backward()
            return loss

        optimizer.step(_closure)
        return self.temperature


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) over multi-class predicted confidences."""
    if len(labels) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (
            (confidences >= lo) & (confidences <= hi)
            if i == 0
            else (confidences > lo) & (confidences <= hi)
        )
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def tune_per_class_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str] = STAGE2_CLASS_NAMES,
    target_far: float = 0.02,
    default_tau: float = 0.50,
) -> Dict[str, float]:
    """Tune confidence thresholds per accident class balancing F1 and normal-traffic FAR."""
    thresholds: Dict[str, float] = {}
    grid = np.linspace(0.25, 0.90, 27)
    normal_mask = labels == 0

    for idx, cls_name in enumerate(class_names):
        if idx == 0:
            thresholds[cls_name] = 0.0
            continue
        pos_mask = labels == idx
        if not np.any(pos_mask):
            thresholds[cls_name] = float(default_tau)
            continue

        cls_probs = probs[:, idx]
        pred_cls = np.argmax(probs, axis=1) == idx
        best_tau = default_tau
        best_score = -1.0

        for tau in grid:
            triggered = pred_cls & (cls_probs >= tau)
            tp = float(np.sum(triggered & pos_mask))
            fp = float(np.sum(triggered & ~pos_mask))
            fn = float(np.sum((~triggered) & pos_mask))
            far_normal = (
                float(np.sum(triggered & normal_mask)) / max(1, int(np.sum(normal_mask)))
                if np.any(normal_mask)
                else 0.0
            )
            prec = tp / max(1.0, tp + fp)
            rec = tp / max(1.0, tp + fn)
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            penalty = max(0.0, far_normal - target_far) * 2.0
            score = f1 - penalty
            if score > best_score:
                best_score = score
                best_tau = float(tau)

        thresholds[cls_name] = round(best_tau, 4)

    return thresholds
