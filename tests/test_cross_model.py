"""Unit tests for V6 Cross-Architecture DML + KD + Nested-CV Meta-Stacking."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image

from src.training.cross_model_train import (
    DualViewTeacherDataset,
    build_stacking_features,
    compute_dml_kd_loss,
    fit_nested_cv_meta_stacker,
)
from src.training.losses import FocalLoss
from src.training.train_classifier import build_stage2_transforms


def test_dual_view_dataset_emits_two_lht_safe_views_and_teacher(tmp_path: Path) -> None:
    samples = []
    for i in range(4):
        p = tmp_path / f"crop_{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 40, 80, 120)).save(p)
        samples.append((str(p), i % 5))

    teacher = np.random.randn(4, 5).astype(np.float32)
    tf_a = build_stage2_transforms("shufflenet_v2_x2_0", is_train=True, vram_saving=True)
    tf_b = build_stage2_transforms("nasnetalarge", is_train=True, vram_saving=True)

    ds = DualViewTeacherDataset(samples, transform_a=tf_a, transform_b=tf_b, teacher_logits=teacher)
    assert len(ds) == 4
    xa, xb, y, zt = ds[1]
    assert xa.shape == (3, 224, 224)
    assert xb.shape == (3, 224, 224)
    assert y == 1
    assert zt.shape == (5,)
    assert np.allclose(zt.numpy(), teacher[1])

    # NASNet-A uses TF [-1, 1] normalization so values should fall within [-1.01, 1.01]
    assert float(xb.min()) >= -1.05 and float(xb.max()) <= 1.05


def test_dml_kd_loss_detaches_peer_and_teacher_gradients() -> None:
    torch.manual_seed(0)
    z_a = torch.randn(8, 5, requires_grad=True)
    z_b = torch.randn(8, 5, requires_grad=True)
    z_t = torch.randn(8, 5, requires_grad=True)
    y = torch.randint(0, 5, (8,))
    crit = FocalLoss(gamma=2.0, label_smoothing=0.05)

    loss_a = compute_dml_kd_loss(
        z_a, y, crit, peer_logits=z_b, teacher_logits=z_t, alpha_dml=0.25, alpha_kd=0.20, temperature=3.0
    )
    assert torch.isfinite(loss_a)
    loss_a.backward()

    assert z_a.grad is not None and torch.isfinite(z_a.grad).all()
    # Critical DML invariant: peer and teacher MUST NOT receive gradients from student's loss
    assert z_b.grad is None
    assert z_t.grad is None


def test_nested_cv_meta_stacker_builds_valid_probs_and_beats_noise() -> None:
    rng = np.random.default_rng(123)
    n = 300
    # Class distribution mirroring imbalanced 5-class Stage 2
    y = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.55, 0.08, 0.09, 0.23, 0.05])
    groups = [f"vid_{i // 3}" for i in range(n)]

    def _make_model_logits(acc_strength: float, class_bonus: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        logits = rng.normal(0.0, 0.8, size=(n, 5))
        for i in range(n):
            logits[i, y[i]] += acc_strength + class_bonus[y[i]]
        ex = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = ex / ex.sum(axis=1, keepdims=True)
        return logits, probs

    za, pa = _make_model_logits(1.6, np.array([0.4, 0.8, 0.0, 0.3, 0.0]))
    zb, pb = _make_model_logits(1.5, np.array([0.4, 0.0, 0.9, 0.2, 0.7]))
    zc, pc = _make_model_logits(1.5, np.array([0.5, 0.3, 0.4, 0.5, 0.6]))

    feats = build_stacking_features([pa, pb, pc], [za, zb, zc])
    # Per model: 5 logits + 5 probs + 1 entropy + 1 max_p = 12; 3 models = 36; 3 pairs * 5 diffs = 15 -> 51
    assert feats.shape == (n, 51)

    res = fit_nested_cv_meta_stacker(
        oof_probs_by_model={"m_a": pa, "m_b": pb, "m_c": pc},
        oof_logits_by_model={"m_a": za, "m_b": zb, "m_c": zc},
        labels=y,
        video_groups=groups,
        max_far=0.05,
        seed=42,
        raw_oof_logits_by_model={"m_a": za * 1.4, "m_b": zb * 0.8, "m_c": zc * 1.2},
    )
    assert res["winner_name"]
    assert len(res["leaderboard"]) >= 10

    preds = res["predict_probs"]({"m_a": pa, "m_b": pb, "m_c": pc}, {"m_a": za, "m_b": zb, "m_c": zc})
    assert preds.shape == (n, 5)
    assert np.allclose(preds.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(preds >= 0.0) and np.all(preds <= 1.0)
    assert float(np.mean(preds.argmax(axis=1) == y)) >= 0.85
