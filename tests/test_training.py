"""Tests for Stage 1 LHT guard, Stage 2 transforms/models/losses, DML detach, and Nested-CV Meta-Stacker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.training.stage1_yolo import train_stage1_yolo
from src.training.stage2_models import (
    DualViewTeacherDataset,
    FocalLoss,
    LogitAdjustedLoss,
    ModelEMA,
    TemperatureScaler,
    build_stage2_model,
    build_stage2_transforms,
    set_frozen_batchnorm_eval,
)
from src.training.stage2_train import (
    apply_meta_stacker,
    build_stacking_features,
    compute_dml_kd_loss,
    fit_nested_cv_meta_stacker,
)


def test_lht_zero_flip_enforced_in_stage1_and_stage2() -> None:
    with pytest.raises(ValueError, match="fliplr=0.0"):
        train_stage1_yolo(fliplr=0.5)
    for name in ("shufflenet_v2_x2_0", "efficientnet_b7", "nasnetalarge"):
        tf = build_stage2_transforms(name, is_train=True, vram_saving=True)
        for op in tf.transforms:
            assert not isinstance(op, (transforms.RandomHorizontalFlip, transforms.RandomVerticalFlip))


def test_stage2_models_losses_ema_and_calibration() -> None:
    model = build_stage2_model("shufflenet_v2_x2_0", num_classes=5, pretrained=False)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert trainable and frozen
    model.train()
    set_frozen_batchnorm_eval(model)
    x = torch.randn(4, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (4, 5)

    y = torch.tensor([0, 1, 2, 3])
    y_soft = torch.softmax(torch.randn(4, 5), dim=-1)
    for crit in (FocalLoss(gamma=2.0, label_smoothing=0.05), LogitAdjustedLoss([0.6, 0.1, 0.1, 0.15, 0.05])):
        assert torch.isfinite(crit(logits, y))
        assert torch.isfinite(crit(logits, y_soft))

    ema = ModelEMA(model, decay=0.99)
    ema.update(model)
    ts = TemperatureScaler()
    t = ts.fit(torch.randn(32, 5) * 3.0, torch.randint(0, 5, (32,)))
    assert 0.15 <= t <= 10.0


def test_dual_view_dataset_and_dml_gradient_isolation(tmp_path: Path) -> None:
    samples = []
    for i in range(4):
        p = tmp_path / f"c{i}.jpg"
        Image.new("RGB", (64, 64), color=(i * 40, 80, 120)).save(p)
        samples.append((str(p), i % 5))
    teacher = np.random.randn(4, 5).astype(np.float32)
    ds = DualViewTeacherDataset(
        samples,
        build_stage2_transforms("shufflenet_v2_x2_0", is_train=False),
        build_stage2_transforms("nasnetalarge", is_train=False),
        teacher,
    )
    xa, xb, y, zt = ds[1]
    assert xa.shape == (3, 224, 224) and xb.shape == (3, 224, 224) and y == 1
    assert float(xb.min()) >= -1.05 and float(xb.max()) <= 1.05

    za = torch.randn(8, 5, requires_grad=True)
    zb = torch.randn(8, 5, requires_grad=True)
    zt_t = torch.randn(8, 5, requires_grad=True)
    loss = compute_dml_kd_loss(za, torch.randint(0, 5, (8,)), FocalLoss(), peer_logits=zb, teacher_logits=zt_t)
    loss.backward()
    assert za.grad is not None and zb.grad is None and zt_t.grad is None


def test_nested_cv_meta_stacker_and_apply() -> None:
    rng = np.random.default_rng(7)
    n = 240
    y = rng.choice(5, size=n, p=[0.55, 0.08, 0.09, 0.23, 0.05])
    groups = [f"v{i // 3}" for i in range(n)]

    def _mk(s: float) -> np.ndarray:
        z = rng.normal(0.0, 0.7, size=(n, 5))
        for i in range(n):
            z[i, y[i]] += s
        return z

    raw = {"shuf": _mk(1.8), "nas": _mk(1.6), "eff": _mk(1.7)}
    feats = build_stacking_features([np.full((n, 5), 0.2)] * 3, list(raw.values()))
    assert feats.shape == (n, 51)
    meta = fit_nested_cv_meta_stacker(raw, y, groups, max_far=0.05, seed=42)
    probs = apply_meta_stacker(meta, raw)
    assert probs.shape == (n, 5)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert float(np.mean(probs.argmax(axis=1) == y)) >= 0.85
