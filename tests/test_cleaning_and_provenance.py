"""Tests for data cleaning, PDPA blur, visual/flip dedup, leak-free splitting, and provenance."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.cleaning.build_datasets import crop_with_context, mine_hard_negative_boxes
from src.cleaning.clean_and_split import (
    PrivacySanitizer,
    assess_visual_quality,
    check_video_integrity,
    cluster_visually_similar_video_ids,
    deduplicate_images_with_flip_guard,
    leak_free_group_split,
    tag_lighting_condition,
    validate_yolo_label_file,
)
from src.common.config import STAGE2_CLASS_NAMES
from src.common.provenance import (
    audit_cross_split_visual_leakage,
    build_provenance_registry,
    verify_provenance_registry,
)


def _textured_img(seed: int = 0, size: tuple[int, int] = (128, 128)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(30, 220, size=(size[0], size[1], 3), dtype=np.uint8)
    cv2.rectangle(img, (10, 20), (60, 90), (240, 50, 20), -1)
    cv2.circle(img, (95, 45), 18, (20, 230, 90), -1)
    return img


def test_quality_lighting_and_pdpa_privacy_blur() -> None:
    dark = np.zeros((100, 100, 3), dtype=np.uint8)
    ok, reason, _, _ = assess_visual_quality(dark)
    assert not ok and reason == "underexposed_dark"
    assert tag_lighting_condition(dark) == "night"

    bright = _textured_img(1)
    ok2, _, _, _ = assess_visual_quality(bright)
    assert ok2 and tag_lighting_condition(bright) == "day"

    san = PrivacySanitizer()
    assert san.requires_blur("thai_live_cctv") and not san.requires_blur("cadp")
    out, cnt = san.sanitize_frame(bright, source_dataset="thai_live_cctv", vehicle_boxes_xyxy=[(10, 10, 110, 110)])
    assert cnt >= 1 and not np.array_equal(out, bright)


def test_flip_dedup_and_visual_clustering_prevent_cross_split_leakage(tmp_path: Path) -> None:
    img = _textured_img(7)
    p1, p2, p3 = tmp_path / "a.jpg", tmp_path / "b_flip.jpg", tmp_path / "c_other.jpg"
    cv2.imwrite(str(p1), img)
    cv2.imwrite(str(p2), cv2.flip(img, 1))
    cv2.imwrite(str(p3), _textured_img(99))

    recs = [
        {"sample_id": "a", "video_id": "v1", "image_path": str(p1), "accident_class": "1_rear_end", "source_dataset": "s"},
        {"sample_id": "b", "video_id": "v2", "image_path": str(p2), "accident_class": "1_rear_end", "source_dataset": "s"},
        {"sample_id": "c", "video_id": "v3", "image_path": str(p3), "accident_class": "0_normal_traffic", "source_dataset": "s"},
    ]
    kept, dropped = deduplicate_images_with_flip_guard(recs, check_horizontal_flip=True)
    assert len(kept) == 2 and len(dropped) == 1

    # Visual clustering merges distinct video_ids of flipped near-duplicates into one group
    stats = cluster_visually_similar_video_ids(recs, dhash_thresh=4, corr_thresh=0.85, check_horizontal_flip=True)
    assert stats["video_ids_merged"] >= 1
    assert recs[0]["video_id"] == recs[1]["video_id"] != recs[2]["video_id"]


def test_yolo_validation_crop_context_and_group_split(tmp_path: Path) -> None:
    lbl = tmp_path / "s.txt"
    lbl.write_text("0 0.5 0.5 0.4 0.4\n0 0.5 0.5 0.4 0.4\n9 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.001 0.001\nbad\n", encoding="utf-8")
    boxes, st = validate_yolo_label_file(lbl, 640, 360, write_back=True)
    assert len(boxes) == 1 and st["removed_duplicates"] == 1 and st["rejected"] == 3

    img = _textured_img(3, (200, 200))
    crop, box, reason = crop_with_context(img, (40, 40, 120, 120), pad_ratio=0.20)
    assert crop is not None and reason == "ok" and box == (24, 24, 136, 136)
    negs = mine_hard_negative_boxes([(10, 10, 60, 60), (45, 45, 95, 95)], 200, 200, max_crops=1)
    assert len(negs) == 1 and negs[0] == (10.0, 10.0, 95.0, 95.0)

    records = [
        {"sample_id": f"s{i}", "video_id": f"v{i // 2}", "accident_class": STAGE2_CLASS_NAMES[i % 5], "is_synthetic": (i == 0)}
        for i in range(40)
    ]
    sp = leak_free_group_split(records, seed=42)
    assert all(not r["is_synthetic"] for r in sp["val"] + sp["test"])
    v_tr = {r["video_id"] for r in sp["train"] if not r["is_synthetic"]}
    v_va = {r["video_id"] for r in sp["val"]}
    v_te = {r["video_id"] for r in sp["test"]}
    assert v_tr.isdisjoint(v_va) and v_tr.isdisjoint(v_te) and v_va.isdisjoint(v_te)


def test_video_integrity_and_provenance_audit(tmp_path: Path) -> None:
    bad = tmp_path / "empty.mp4"
    bad.write_bytes(b"")
    assert not check_video_integrity(bad).is_valid

    # Stage 1 visual leakage audit flags near-duplicate test frame
    for d in ("images/train", "images/val", "images/test"):
        (tmp_path / "s1" / d).mkdir(parents=True)
    img = _textured_img(5)
    cv2.imwrite(str(tmp_path / "s1/images/train/t1.jpg"), img)
    cv2.imwrite(str(tmp_path / "s1/images/test/e1.jpg"), cv2.flip(img, 1))
    audit = audit_cross_split_visual_leakage(tmp_path / "s1")
    assert audit["near_dup_test_frames_vs_train_val"] == 1

    # Clean split passes registry verification; tampering triggers violation
    cv2.imwrite(str(tmp_path / "s1/images/test/e1.jpg"), _textured_img(42))
    cfg_dir = tmp_path / "configs"; cfg_dir.mkdir()
    (cfg_dir / "a.yaml").write_text("k: 1\n", encoding="utf-8")
    man = tmp_path / "manifest.jsonl"
    man.write_text('{"sample_id":"t1","video_id":"v1","split":"train"}\n{"sample_id":"e1","video_id":"v2","split":"test"}\n', encoding="utf-8")
    reg_p = tmp_path / "reg.json"
    build_provenance_registry(man, tmp_path / "s1", tmp_path / "s2", tmp_path / "p.jsonl", tmp_path / "models", cfg_dir, reg_p)
    assert verify_provenance_registry(reg_p)["valid"] is True
    (cfg_dir / "a.yaml").write_text("k: 2\n", encoding="utf-8")
    assert verify_provenance_registry(reg_p)["valid"] is False
