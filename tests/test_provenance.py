"""Automated tests for cryptographic Data & Model Provenance (build, verify, tamper detection, alert lineage)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src.common.constants import STAGE2_CLASS_NAMES
from src.common.provenance import (
    build_full_provenance_registry,
    build_model_provenance_stamp,
    build_stage2_crop_provenance,
    sha256_file,
    verify_provenance_registry,
)
from src.inference.alert_dispatcher import AlertDispatcher
from src.inference.pipeline import AccidentDetectionPipeline, Stage1Detector, Stage2Verifier
from src.training.train_classifier import build_stage2_model

from tests.test_inference import _create_zones_file


def _make_mini_project(root: Path) -> None:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs/train_classifiers.yaml").write_text("shared:\n  seed: 42\n", encoding="utf-8")
    (root / "data/cleaned").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    manifest_rows = []
    for split, vid_prefix in (("train", "vtr"), ("val", "vva"), ("test", "vte")):
        for idx, cls_name in enumerate(STAGE2_CLASS_NAMES):
            sid = f"s_{split}_{idx}"
            vid = f"{vid_prefix}_{idx}"
            crop_dir = root / "data/stage2_crops" / split / cls_name
            crop_dir.mkdir(parents=True, exist_ok=True)
            img = rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8)
            crop_p = crop_dir / f"{sid}_c0.jpg"
            cv2.imwrite(str(crop_p), img)

            # Stage 1 matching image & label
            s1_img = root / "data/stage1_yolo/images" / split / f"{sid}.jpg"
            s1_lbl = root / "data/stage1_yolo/labels" / split / f"{sid}.txt"
            s1_img.parent.mkdir(parents=True, exist_ok=True)
            s1_lbl.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(s1_img), img)
            s1_lbl.write_text("", encoding="utf-8")

            s1s_img = root / "data/stage1_yolo_single_cls/images" / split / f"{sid}.jpg"
            s1s_lbl = root / "data/stage1_yolo_single_cls/labels" / split / f"{sid}.txt"
            s1s_img.parent.mkdir(parents=True, exist_ok=True)
            s1s_lbl.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(s1s_img), img)
            s1s_lbl.write_text("", encoding="utf-8")

            manifest_rows.append(
                {
                    "sample_id": sid,
                    "video_id": vid,
                    "camera_id": f"cam_{idx}",
                    "source_dataset": "hf_cctv_accidents",
                    "split": split,
                    "accident_class": cls_name,
                    "is_synthetic": False,
                    "lighting_weather": "day",
                    "occlusion_ratio": 0.1,
                    "impact_label_source": "manual_gt",
                    "subtype_label_source": "manual_gt",
                    "sha256": sha256_file(crop_p),
                }
            )

    # Add train-only v4 aux (ctx40 + carla synthetic)
    v4_cls_dir = root / "data/stage2_crops_v4/train/1_rear_end"
    v4_cls_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(v4_cls_dir / "ctx40_s_train_1_imp0.jpg"),
        rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8),
    )
    cv2.imwrite(
        str(v4_cls_dir / "carla_Town03_rear-end_clear_01_f0005.jpg"),
        rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8),
    )

    (root / "data/cleaned/manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8"
    )


def test_provenance_registry_build_verify_and_tamper_detection(tmp_path: Path) -> None:
    _make_mini_project(tmp_path)
    reg = build_full_provenance_registry(project_root=tmp_path)
    assert reg["all_integrity_proofs_passed"] is True
    assert reg["datasets"]["stage2_crops"]["v3_crop_count"] == 15
    assert reg["datasets"]["stage2_crops"]["v4_total_crop_count"] == 17
    assert reg["datasets"]["stage2_crops"]["crop_type_counts"]["carla_synthetic"] == 1
    assert reg["datasets"]["stage2_crops"]["crop_type_counts"]["real_pad40_ctx"] == 1

    # Full-hash verification passes cleanly
    v_ok = verify_provenance_registry(project_root=tmp_path, full_hash_check=True)
    assert v_ok["valid"] is True and v_ok["violations"] == []

    # Tamper 1 byte in a crop -> verifier must catch SHA-256 mismatch immediately
    victim = tmp_path / "data/stage2_crops/test/1_rear_end/s_test_1_c0.jpg"
    victim.write_bytes(victim.read_bytes() + b"\x00")
    v_bad = verify_provenance_registry(project_root=tmp_path, full_hash_check=True)
    assert v_bad["valid"] is False
    assert any("SHA-256" in msg for msg in v_bad["violations"])

    # Tamper config -> verifier catches config checksum mismatch
    (tmp_path / "configs/train_classifiers.yaml").write_text("shared:\n  seed: 99\n", encoding="utf-8")
    v_cfg = verify_provenance_registry(project_root=tmp_path, full_hash_check=False)
    assert v_cfg["valid"] is False
    assert any("Config checksum" in msg for msg in v_cfg["violations"])


def test_provenance_catches_synthetic_leak_and_attaches_alert_model_lineage(tmp_path: Path) -> None:
    _make_mini_project(tmp_path)
    reg = build_full_provenance_registry(project_root=tmp_path)
    # Inject synthetic flag into a val record inside stage2_crops_provenance.jsonl
    crop_jsonl = tmp_path / "data/cleaned/stage2_crops_provenance.jsonl"
    rows = [json.loads(l) for l in crop_jsonl.read_text().splitlines() if l.strip()]
    for r in rows:
        if r["split"] == "val":
            r["is_synthetic"] = True
            break
    crop_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    # Even if an attacker recomputed the JSONL hash, verify catches synthetic-in-val
    reg_p = tmp_path / "logs/data_provenance_registry.json"
    reg["datasets"]["stage2_crops"]["output_jsonl_sha256"] = sha256_file(crop_jsonl)
    reg_p.write_text(json.dumps(reg), encoding="utf-8")
    v_syn = verify_provenance_registry(project_root=tmp_path)
    assert v_syn["valid"] is False
    assert any("Synthetic crop" in m for m in v_syn["violations"])

    # End-to-end model checkpoint -> Stage2Verifier -> AlertDispatcher alert lineage stamp
    model = build_stage2_model("shufflenet_v2_x2_0", num_classes=5, pretrained=False)
    ckpt_p = tmp_path / "shufflenet_v2_x2_0_best.pt"
    stamp = build_model_provenance_stamp(
        dataset_digest_sha256="deadbeef" * 8,
        config_path=tmp_path / "configs/train_classifiers.yaml",
        fold_idx=0,
        n_splits=5,
        aux_mode="ctx40_carla",
    )
    torch.save(
        {
            "model_name": "shufflenet_v2_x2_0",
            "state_dict": model.state_dict(),
            "class_names": list(STAGE2_CLASS_NAMES),
            "temperature": 1.0,
            "per_class_thresholds": {},
            "provenance": stamp,
        },
        ckpt_p,
    )
    ver = Stage2Verifier(checkpoint_path=ckpt_p, device="cpu")
    assert ver.provenance["dataset_digest_sha256"] == "deadbeef" * 8

    disp = AlertDispatcher(
        alerts_log_path=tmp_path / "alerts.jsonl",
        snapshots_dir=tmp_path / "snaps",
        dead_letter_path=tmp_path / "dead.jsonl",
        system_events_log_path=tmp_path / "events.jsonl",
    )
    pipe = AccidentDetectionPipeline(
        detector=Stage1Detector(custom_detector=lambda f, t: []),
        verifier=ver,
        zones_path=_create_zones_file(tmp_path / "zones.json"),
        alert_dispatcher=disp,
    )
    assert pipe.alert_dispatcher.model_provenance["stage2"]["file"] == "shufflenet_v2_x2_0_best.pt"
    assert pipe.alert_dispatcher.model_provenance["stage2"]["dataset_digest_sha256"] == "deadbeef" * 8
    payload = disp.dispatch(
        np.zeros((200, 200, 3), dtype=np.uint8),
        "test_cam",
        "1_rear_end",
        0.92,
        (10, 10, 80, 80),
        1.0,
        async_webhook=False,
    )
    assert payload is not None
    assert payload["model_provenance"]["stage2"]["sha256_prefix"] == sha256_file(ckpt_p)[:16]


def test_visual_near_dup_audit_detects_exact_and_near_duplicate_leak(tmp_path: Path) -> None:
    from src.common.provenance import audit_cross_split_visual_leakage

    s1 = tmp_path / "data/stage1_yolo"
    for sp in ("train", "val", "test"):
        (s1 / "images" / sp).mkdir(parents=True, exist_ok=True)

    # Distinct clean scenes
    rng = np.random.default_rng(7)
    tr_img = np.zeros((120, 160, 3), dtype=np.uint8)
    cv2.rectangle(tr_img, (10, 20), (80, 100), (200, 180, 160), -1)
    cv2.line(tr_img, (0, 110), (160, 10), (255, 255, 255), 3)

    te_clean = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    cv2.imwrite(str(s1 / "images/train/tr_0.jpg"), tr_img)
    cv2.imwrite(str(s1 / "images/test/te_clean.jpg"), te_clean)

    res_clean = audit_cross_split_visual_leakage(s1)
    assert res_clean["audited"] is True
    assert res_clean["exact_sha256_cross_split_duplicates"] == 0
    assert res_clean["near_dup_test_frames_vs_train_val"] == 0

    # Inject a slightly perturbed near-duplicate AND a horizontally flipped duplicate into test
    te_near = tr_img.copy()
    cv2.rectangle(te_near, (120, 80), (140, 100), (20, 20, 200), -1)
    te_flip = cv2.flip(tr_img, 1)
    cv2.imwrite(str(s1 / "images/test/te_near.jpg"), te_near)
    cv2.imwrite(str(s1 / "images/test/te_flip.jpg"), te_flip)

    res_leak = audit_cross_split_visual_leakage(s1)
    assert res_leak["near_dup_test_frames_vs_train_val"] == 2
    assert set(res_leak["flagged_test_sample_ids"]) == {"te_near", "te_flip"}
    assert any(m["horizontal_flip"] is True for m in res_leak["top_matches"])
