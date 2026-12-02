"""Automated tests for Stage 1 YOLOv26m config guards and Stage 2 model factory,
freeze rules, head replacements, transforms (no horizontal flip), losses, and mini training.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
import torchvision.transforms as T

from src.common.logging_utils import load_yaml_config
from src.training.losses import (
    FocalLoss,
    LogitAdjustedLoss,
    TemperatureScaler,
    compute_class_weights,
    compute_ece,
    tune_per_class_thresholds,
)
from src.training.cv_tune import (
    CropRecord,
    assemble_fold_samples,
    fit_ensemble_weights_oof,
    fit_oof_prior_offsets_nested,
    make_stratified_group_folds,
)
from src.training.train_classifier import (
    MODEL_SPECS,
    ModelEMA,
    assert_no_horizontal_flip,
    build_stage2_model,
    build_stage2_transforms,
    mixup_batch,
    set_frozen_batchnorm_eval,
    train_classifier,
    train_classifier_on_samples,
)
from src.training.train_yolo26m import (
    build_yolo_train_args,
    enforce_left_hand_traffic_safety,
    validate_dataset_yaml_for_mode,
)


def test_stage1_lht_fliplr_guard_and_single_cls_routing() -> None:
    cfg = load_yaml_config("configs/train_yolo26m.yaml")

    args_6 = build_yolo_train_args(cfg, single_cls=False, imgsz=1280, device="cpu")
    assert args_6["weights"] == "yolo26m.pt"
    assert args_6["train_args"]["freeze"] == 10
    assert args_6["train_args"]["fliplr"] == 0.0
    assert args_6["train_args"]["flipud"] == 0.0
    assert args_6["train_args"]["single_cls"] is False
    assert args_6["train_args"]["data"] == "configs/accident_data.yaml"

    args_1 = build_yolo_train_args(cfg, single_cls=True, imgsz=640, device="cpu")
    assert args_1["train_args"]["single_cls"] is True
    assert args_1["train_args"]["imgsz"] == 640
    assert args_1["train_args"]["data"] == "configs/accident_data_single_cls.yaml"

    with pytest.raises(ValueError, match="Left-Hand Traffic"):
        enforce_left_hand_traffic_safety({"fliplr": 0.5, "flipud": 0.0})

    with pytest.raises(ValueError, match="nc=1"):
        validate_dataset_yaml_for_mode("configs/accident_data.yaml", single_cls=True)


def test_stage2_transforms_forbid_horizontal_flip_and_match_norms() -> None:
    for m_name, spec in MODEL_SPECS.items():
        tf_train = build_stage2_transforms(m_name, is_train=True)
        tf_eval = build_stage2_transforms(m_name, is_train=False)
        assert_no_horizontal_flip(tf_train)
        assert_no_horizontal_flip(tf_eval)

        norm = [t for t in tf_eval.transforms if isinstance(t, T.Normalize)][0]
        assert tuple(norm.mean) == spec.mean
        assert tuple(norm.std) == spec.std

    # Injecting RandomHorizontalFlip must be caught immediately
    bad_tf = T.Compose([T.RandomHorizontalFlip(p=0.5), T.ToTensor()])
    with pytest.raises(ValueError, match="Left-Hand Traffic"):
        assert_no_horizontal_flip(bad_tf)

    with pytest.raises(ValueError, match="Left-Hand Traffic"):
        build_stage2_transforms(
            "shufflenet_v2_x2_0",
            is_train=True,
            config={"shared": {"horizontal_flip": True}},
        )


def test_efficientnet_b7_exact_spec_freeze_head_and_forward() -> None:
    model = build_stage2_model("efficientnet_b7", num_classes=5, pretrained=False)

    # features[:7] frozen, features[7:] trainable
    assert all(not p.requires_grad for p in model.features[:7].parameters())
    assert all(p.requires_grad for p in model.features[7:].parameters())

    # classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(2560, 5))
    assert isinstance(model.classifier, nn.Sequential)
    assert isinstance(model.classifier[0], nn.Dropout)
    assert model.classifier[0].p == 0.5
    assert isinstance(model.classifier[1], nn.Linear)
    assert model.classifier[1].in_features == 2560
    assert model.classifier[1].out_features == 5
    assert all(p.requires_grad for p in model.classifier.parameters())

    # Frozen BN check
    model.train()
    frozen_bn_cnt = set_frozen_batchnorm_eval(model)
    assert frozen_bn_cnt > 0
    for mod in model.features[:7].modules():
        if isinstance(mod, nn.BatchNorm2d):
            assert mod.training is False

    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    assert out.shape == (1, 5)


def test_nasnetalarge_exact_spec_freeze_head_and_forward() -> None:
    model = build_stage2_model("nasnetalarge", num_classes=5, pretrained=False)

    assert isinstance(model.last_linear, nn.Linear)
    assert model.last_linear.in_features == 4032
    assert model.last_linear.out_features == 5

    trainable_names = [
        name for name, p in model.named_parameters() if p.requires_grad
    ]
    assert len(trainable_names) > 0
    assert all(
        name.startswith(("cell_16.", "cell_17.", "last_linear."))
        for name in trainable_names
    )
    # Verify earlier cells are strictly frozen
    assert all(not p.requires_grad for p in model.cell_15.parameters())

    model.eval()
    for sz in (331, 224):
        out = model(torch.randn(1, 3, sz, sz))
        assert out.shape == (1, 5)


def test_shufflenet_v2_x2_0_exact_spec_freeze_head_and_forward() -> None:
    model = build_stage2_model("shufflenet_v2_x2_0", num_classes=5, pretrained=False)

    assert all(not p.requires_grad for p in model.conv1.parameters())
    assert all(not p.requires_grad for p in model.stage2.parameters())
    assert all(p.requires_grad for p in model.stage3.parameters())
    assert all(p.requires_grad for p in model.stage4.parameters())
    assert all(p.requires_grad for p in model.conv5.parameters())
    assert isinstance(model.fc, nn.Linear)
    assert model.fc.in_features == 2048
    assert model.fc.out_features == 5
    assert all(p.requires_grad for p in model.fc.parameters())

    model.eval()
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 5)


def test_losses_calibration_and_mini_training_loop(tmp_path: Path) -> None:
    weights = compute_class_weights([100, 10, 5, 10, 10])
    assert weights[2] > weights[0]

    focal = FocalLoss(alpha=weights, gamma=2.0)
    logits = torch.randn(8, 5, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3, 4, 0, 0, 1])
    loss = focal(logits, targets)
    loss.backward()
    assert torch.isfinite(loss)

    scaler = TemperatureScaler(init_temp=1.0)
    temp = scaler.fit(logits.detach(), targets)
    assert 0.05 <= temp <= 20.0

    probs = torch.softmax(logits.detach(), dim=-1).numpy()
    ece = compute_ece(probs, targets.numpy())
    assert 0.0 <= ece <= 1.0

    taus = tune_per_class_thresholds(probs, targets.numpy())
    assert taus["0_normal_traffic"] == 0.0
    assert all(0.25 <= taus[k] <= 0.90 for k in taus if k != "0_normal_traffic")

    # End-to-end 1-epoch mini training test with ShuffleNetV2 on synthetic crops
    classes = [
        "0_normal_traffic",
        "1_rear_end",
        "2_curve_runoff",
        "3_left_turn_merge",
        "4_red_light_crash",
    ]
    rng = np.random.default_rng(11)
    for split in ("train", "val"):
        for c_idx, cls_name in enumerate(classes):
            d = tmp_path / "crops" / split / cls_name
            d.mkdir(parents=True, exist_ok=True)
            for k in range(2):
                img = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                img[:, :, c_idx % 3] = 220
                cv2.imwrite(str(d / f"img_{k}.jpg"), img)

    summary = train_classifier(
        model_name="shufflenet_v2_x2_0",
        config_path="configs/train_classifiers.yaml",
        data_dir=tmp_path / "crops",
        output_dir=tmp_path / "ckpts",
        pretrained=False,
        epochs_override=1,
        batch_size_override=4,
        device="cpu",
    )
    assert Path(summary["checkpoint_path"]).exists()
    assert summary["img_size"] == 224
    assert summary["normalization"] == "ImageNet"


def test_cv_tuning_losses_ema_mixup_and_zero_leakage_folds(tmp_path: Path) -> None:
    # 1. LogitAdjustedLoss works on hard and soft Mixup targets
    la = LogitAdjustedLoss([0.6, 0.1, 0.1, 0.15, 0.05], tau=0.5, label_smoothing=0.05, focal_gamma=1.0)
    logits = torch.randn(8, 5, requires_grad=True)
    hard_t = torch.tensor([0, 1, 2, 3, 4, 0, 1, 3])
    loss_hard = la(logits, hard_t)
    loss_hard.backward()
    assert torch.isfinite(loss_hard)

    x_mix, y_mix = mixup_batch(torch.randn(8, 3, 16, 16), hard_t, num_classes=5, alpha=0.3)
    assert y_mix.shape == (8, 5)
    loss_soft = la(torch.randn(8, 5, requires_grad=True), y_mix)
    assert torch.isfinite(loss_soft)

    # 2. Affine degrees > 5.0 must be rejected (CCTV orientation guard)
    with pytest.raises(ValueError, match="affine_degrees"):
        build_stage2_transforms(
            "shufflenet_v2_x2_0", is_train=True, config={"shared": {"affine_degrees": 12.0}}
        )

    # 3. StratifiedGroupKFold + ctx40 fold isolation guarantees zero video leakage
    pool = []
    ctx40_by_vid = {}
    for vid_idx in range(25):
        cls_idx = vid_idx % 5
        vid = f"vid_{vid_idx:02d}"
        for k in range(2):
            p = tmp_path / f"{vid}_{k}.jpg"
            pool.append(CropRecord(str(p), cls_idx, vid, "train"))
        ctx40_by_vid[vid] = [(str(tmp_path / f"ctx40_{vid}.jpg"), cls_idx)]

    folds = make_stratified_group_folds(pool, n_splits=5, seed=42)
    assert len(folds) == 5
    for tr_idx, va_idx in folds:
        tr_vids = {pool[i].video_id for i in tr_idx}
        va_vids = {pool[i].video_id for i in va_idx}
        assert not (tr_vids & va_vids)
        tr_s, va_s = assemble_fold_samples(pool, tr_idx, va_idx, aux_mode="ctx40_only", ctx40_by_video=ctx40_by_vid)
        tr_paths = {p for p, _ in tr_s}
        for v in va_vids:
            assert str(tmp_path / f"ctx40_{v}.jpg") not in tr_paths

    # 4. Mini train_classifier_on_samples with LogitAdjusted + Mixup + EMA + head dropout
    classes = [
        "0_normal_traffic",
        "1_rear_end",
        "2_curve_runoff",
        "3_left_turn_merge",
        "4_red_light_crash",
    ]
    rng = np.random.default_rng(7)
    samples = []
    for c_idx in range(5):
        for k in range(3):
            img = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            img[:, :, c_idx % 3] = 230
            fp = tmp_path / f"c{c_idx}_{k}.jpg"
            cv2.imwrite(str(fp), img)
            samples.append((str(fp), c_idx))

    ckpt_p = tmp_path / "fold0.pt"
    out = train_classifier_on_samples(
        model_name="shufflenet_v2_x2_0",
        train_samples=samples[:10],
        val_samples=samples[10:],
        class_names=classes,
        pretrained=False,
        epochs=2,
        batch_size=4,
        loss_type="logit_adjusted",
        logit_adj_tau=0.5,
        mixup_alpha=0.2,
        ema_decay=0.99,
        head_dropout_p=0.2,
        device="cpu",
        save_checkpoint_path=ckpt_p,
    )
    assert ckpt_p.exists()
    assert out["val_logits"].shape == (5, 5)
    # Saved checkpoint must load cleanly into Stage2Verifier (strict state_dict keys)
    from src.inference.pipeline import Stage2Verifier

    ver = Stage2Verifier(checkpoint_path=ckpt_p, device="cpu")
    probs = ver.predict_probs(np.zeros((64, 64, 3), dtype=np.uint8))
    assert abs(sum(probs.values()) - 1.0) < 1e-4

    # 5. OOF ensemble weight + nested prior offset helper smoke check
    fake_p1 = np.full((50, 5), 0.1)
    y_fake = np.repeat(np.arange(5), 10)
    fake_p1[np.arange(50), y_fake] = 0.6
    w = fit_ensemble_weights_oof([fake_p1, fake_p1], y_fake)
    assert len(w) == 2 and abs(sum(w) - 1.0) < 1e-4
    off = fit_oof_prior_offsets_nested(fake_p1, y_fake, np.tile(np.arange(5), 10))
    assert len(off["offsets"]) == 5

