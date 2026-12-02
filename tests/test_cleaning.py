"""Automated unit & integration tests for src/cleaning/ modules."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.cleaning.auto_labeler import (
    Yolo26AutoLabeler,
    assign_stage2_accident_subtype,
    classify_traffic_light_hsv,
)
from src.cleaning.crop_builder import (
    build_stage2_crops,
    compute_padded_bbox,
    crop_with_context,
    mine_hard_negative_interaction_boxes,
    validate_crop,
)
from src.cleaning.dataset_adapters import (
    parse_accident_benchmark_metadata,
    parse_cadp_vatic_file,
    parse_tumtraf_openlabel_file,
)
from src.cleaning.download_starter_datasets import check_disk_budget
from src.cleaning.frame_extractor import (
    PrivacySanitizer,
    apply_static_roi_mask,
    assess_visual_quality,
    evaluate_occlusion_scope,
    kfeavi_select_keyframes,
    tag_lighting_weather,
)
from src.cleaning.label_validator import (
    YoloBox,
    build_single_cls_dataset_view,
    group_aware_stratified_split,
    synchronize_images_and_labels,
    validate_yolo_label_file,
    verify_zero_leakage,
)
from src.cleaning.roi_generator import auto_generate_camera_rois
from src.cleaning.video_dedup_audit import (
    VideoRecord,
    audit_video_collection,
    check_video_integrity,
    deduplicate_images_with_flip_guard,
    deduplicate_videos,
    detect_compilation_artifacts,
    enforce_dashcam_isolation,
)
from src.common.constants import TRAFFIC_LIGHT_GREEN_ID, TRAFFIC_LIGHT_RED_ID
from src.common.logging_utils import AuditLogger


def _make_synthetic_video(
    path: Path,
    num_frames: int = 12,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    seed: int = 0,
    add_dark_intro: int = 0,
    scene_style: str = "highway",
) -> Path:
    rng = np.random.default_rng(seed)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    base_bg = np.zeros((height, width, 3), dtype=np.uint8)
    if scene_style == "highway":
        # Top dark sky, bright diagonal highway lanes on right
        base_bg[: height // 2, :] = (30, 50, 80)
        base_bg[height // 2 :, : width // 2] = (180, 180, 180)
        base_bg[height // 2 :, width // 2 :] = (90, 110, 130)
        cv2.line(base_bg, (0, height), (width, 0), (240, 240, 240), 12)
    else:
        # Distinct checkerboard / vertical barrier intersection scene
        base_bg[:, : width // 2] = (210, 180, 40)
        base_bg[:, width // 2 :] = (25, 35, 160)
        cv2.rectangle(base_bg, (20, 20), (width // 2 - 20, height - 20), (20, 20, 20), -1)
    base_bg = np.clip(
        base_bg.astype(np.int16) + rng.integers(-10, 10, size=base_bg.shape), 0, 255
    ).astype(np.uint8)

    for i in range(num_frames):
        if i < add_dark_intro:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            frame = base_bg.copy()
            x = (i * 15) % max(1, width - 50)
            cv2.rectangle(frame, (x, 60), (x + 45, 110), (255, 255, 255), -1)
            cv2.circle(frame, (width - 40 - (i * 8) % 100, 160), 18, (0, 0, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_corrupt_and_zero_byte_video_rejection_and_logging(tmp_path: Path) -> None:
    zero_vid = tmp_path / "zero.mp4"
    zero_vid.write_bytes(b"")

    garbage_vid = tmp_path / "corrupt.mp4"
    garbage_vid.write_bytes(b"not a valid video stream" * 100)

    valid_vid = _make_synthetic_video(tmp_path / "good.mp4", num_frames=10, seed=7)

    assert check_video_integrity(zero_vid, use_ffprobe=False).is_valid is False
    assert check_video_integrity(garbage_vid, use_ffprobe=False).is_valid is False
    assert check_video_integrity(valid_vid, use_ffprobe=False).is_valid is True

    logger = AuditLogger(
        report_path=tmp_path / "cleaning_report.json",
        dropped_csv_path=tmp_path / "dropped_samples.csv",
    )
    records = [
        VideoRecord("v_zero", str(zero_vid), "cadp"),
        VideoRecord("v_corrupt", str(garbage_vid), "accident_benchmark"),
        VideoRecord("v_good", str(valid_vid), "accident_benchmark"),
    ]
    kept = audit_video_collection(records, audit_logger=logger)
    logger.save()

    assert [r.video_id for r in kept] == ["v_good"]
    report = json.loads((tmp_path / "cleaning_report.json").read_text())
    assert report["action_totals"]["quarantined"] == 2

    rows = list(csv.DictReader((tmp_path / "dropped_samples.csv").open()))
    assert len(rows) == 2
    assert {r["sample_id"] for r in rows} == {"v_zero", "v_corrupt"}


def test_cross_dataset_duplicate_removal_and_dashcam_isolation(tmp_path: Path) -> None:
    clip_cadp = _make_synthetic_video(tmp_path / "cadp_dup.mp4", num_frames=12, seed=42, scene_style="highway")
    clip_acc = _make_synthetic_video(tmp_path / "acc_dup.mp4", num_frames=12, seed=42, scene_style="highway")
    clip_unique = _make_synthetic_video(tmp_path / "unique.mp4", num_frames=12, seed=99, scene_style="intersection")
    clip_ccd = _make_synthetic_video(tmp_path / "ccd_dash.mp4", num_frames=10, seed=5)

    logger = AuditLogger(
        report_path=tmp_path / "rep.json", dropped_csv_path=tmp_path / "drop.csv"
    )
    records = [
        VideoRecord("cadp_01", str(clip_cadp), "cadp", width=640, height=480),
        VideoRecord("acc_01", str(clip_acc), "accident_benchmark", width=640, height=480),
        VideoRecord("tum_01", str(clip_unique), "tumtraf_a", width=640, height=480),
        VideoRecord("ccd_01", str(clip_ccd), "ccd", viewpoint="dashcam"),
    ]
    primary, isolated = enforce_dashcam_isolation(records, audit_logger=logger)
    assert [r.video_id for r in isolated] == ["ccd_01"]

    kept, dropped = deduplicate_videos(primary, audit_logger=logger)
    kept_ids = {r.video_id for r in kept}
    dropped_ids = {r.video_id for r in dropped}
    assert kept_ids == {"acc_01", "tum_01"}
    assert dropped_ids == {"cadp_01"}


def test_compilation_artifacts_kfeavi_quality_privacy_and_roi(tmp_path: Path) -> None:
    # Compilation dark intro + split-screen detection
    rng = np.random.default_rng(1)
    good_frames = [
        rng.integers(50, 200, size=(120, 160, 3), dtype=np.uint8) for _ in range(6)
    ]
    intro_frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(2)]
    split_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    split_frame[:, :78] = 200
    split_frame[:, 82:] = 100
    cleaned_comp, comp_stats = detect_compilation_artifacts(
        intro_frames + good_frames + [split_frame]
    )
    assert comp_stats["trimmed_start"] == 2
    assert comp_stats["split_screen_dropped"] == 1

    # KFEAVI keyframe selection
    static_and_moving = [good_frames[0]] * 10 + good_frames[1:] + [good_frames[-1]] * 10
    sel_idx, kf_stats = kfeavi_select_keyframes(static_and_moving, fps=30.0)
    assert 0 in sel_idx
    assert len(sel_idx) < len(static_and_moving)
    assert kf_stats["mode"] == "kfeavi_beta"

    # Visual quality & lighting tagging
    black = np.zeros((100, 100, 3), dtype=np.uint8)
    assert assess_visual_quality(black).reason == "all_black_frame"
    white = np.full((100, 100, 3), 255, dtype=np.uint8)
    assert assess_visual_quality(white).reason == "all_white_overexposed_frame"

    sharp_day = np.full((120, 160, 3), 150, dtype=np.uint8)
    cv2.putText(sharp_day, "TRAFFIC", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    assert assess_visual_quality(sharp_day).is_valid is True
    assert tag_lighting_weather(sharp_day) == "day"

    night_img = np.full((120, 160, 3), 20, dtype=np.uint8)
    assert tag_lighting_weather(night_img) == "night"

    # Occlusion scope
    occ_ratio, is_heavy = evaluate_occlusion_scope(
        [(100, 100, 200, 200)], [(100, 100, 185, 200)], max_occlusion_ratio=0.70
    )
    assert occ_ratio > 0.70 and is_heavy is True

    # Privacy blur in-memory
    sanitizer = PrivacySanitizer()
    blurred, cnt = sanitizer.sanitize_frame(
        sharp_day, source_dataset="thai_live_cctv", explicit_regions_xywh=[(10, 30, 60, 50)]
    )
    assert cnt == 1
    assert not np.array_equal(blurred, sharp_day)

    # Static ROI masking
    mask_dir = tmp_path / "roi_masks"
    mask_dir.mkdir()
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[60:, :] = 255
    cv2.imwrite(str(mask_dir / "cam_01.png"), mask)
    masked, applied = apply_static_roi_mask(sharp_day, "cam_01", roi_masks_dir=mask_dir)
    assert applied is True
    assert np.all(masked[:60, :] == 0)


def test_yolo_label_validation_sync_and_single_cls_view(tmp_path: Path) -> None:
    imgs_dir = tmp_path / "images"
    lbls_dir = tmp_path / "labels"
    imgs_dir.mkdir()
    lbls_dir.mkdir()

    # Valid image + orphan label + negative image without label
    cv2.imwrite(str(imgs_dir / "frame1.jpg"), np.zeros((1000, 1000, 3), dtype=np.uint8))
    cv2.imwrite(str(imgs_dir / "neg_frame.jpg"), np.zeros((1000, 1000, 3), dtype=np.uint8))
    (lbls_dir / "orphan.txt").write_text("0 0.5 0.5 0.1 0.1\n")

    lbl_file = lbls_dir / "frame1.txt"
    lbl_file.write_text(
        "\n".join(
            [
                "0 0.50 0.50 0.012 0.010",  # 12x10 = 120 px^2 (<100 px side, valid distant car!)
                "0 0.50 0.50 0.012 0.010",  # exact duplicate -> removed (IoU=1.0 > 0.95)
                "2 0.20 0.20 0.005 0.005",  # 5x5 = 25 px^2 -> micro-noise filtered
                "9 0.30 0.30 0.10 0.10",    # invalid class 9 -> rejected
                "0 nan 0.50 0.10 0.10",     # NaN -> rejected
                "5 0.98 0.50 0.10 0.10",    # slightly OOB right -> clipped to [0, 1]
            ]
        )
        + "\n"
    )

    sync_stats = synchronize_images_and_labels(imgs_dir, lbls_dir)
    assert sync_stats["removed_orphans"] == 1
    assert not (lbls_dir / "orphan.txt").exists()
    assert (lbls_dir / "neg_frame.txt").exists()
    assert (lbls_dir / "neg_frame.txt").read_text() == ""

    boxes, stats = validate_yolo_label_file(
        lbl_file, img_width=1000, img_height=1000, single_cls=False, write_back=True
    )
    assert len(boxes) == 2  # distant car + clipped accident_impact
    assert stats["removed_duplicates"] == 1
    assert stats["rejected_micro_noise"] == 1
    assert stats["rejected_class"] == 1
    assert stats["clipped_oob"] == 1

    # Check single_cls dataset view ONLY preserves class 5 -> 0
    s1_6 = tmp_path / "s1_6"
    s1_1 = tmp_path / "s1_1"
    (s1_6 / "images" / "train").mkdir(parents=True)
    (s1_6 / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(str(s1_6 / "images" / "train" / "f1.jpg"), np.zeros((100, 100, 3), dtype=np.uint8))
    (s1_6 / "labels" / "train" / "f1.txt").write_text(
        "0 0.2 0.2 0.1 0.1\n5 0.6 0.6 0.2 0.2\n"
    )
    sc_stats = build_single_cls_dataset_view(s1_6, s1_1)
    assert sc_stats["impact_boxes_kept"] == 1
    assert (s1_1 / "labels" / "train" / "f1.txt").read_text().strip().startswith("0 0.6")


def test_zero_video_leakage_stratified_split() -> None:
    records = []
    # Create 20 videos across all 5 classes + 2 synthetic CARLA + 3 held-out Thai pool
    classes = [
        "0_normal_traffic",
        "1_rear_end",
        "2_curve_runoff",
        "3_left_turn_merge",
        "4_red_light_crash",
    ]
    for v_idx in range(20):
        vid = f"vid_{v_idx:02d}"
        cls_name = classes[v_idx % len(classes)]
        for f_idx in range(4):
            records.append(
                {
                    "sample_id": f"{vid}_f{f_idx}",
                    "video_id": vid,
                    "source_dataset": "accident_benchmark",
                    "accident_class": cls_name,
                    "is_synthetic": False,
                }
            )
    records.append(
        {
            "sample_id": "carla_01_f0",
            "video_id": "carla_01",
            "source_dataset": "accident_benchmark",
            "accident_class": "2_curve_runoff",
            "is_synthetic": True,
        }
    )
    records.append(
        {
            "sample_id": "thai_pool_01",
            "video_id": "thai_01",
            "source_dataset": "thai_cross_domain_test",
            "accident_class": "2_curve_runoff",
            "is_synthetic": False,
        }
    )

    splits = group_aware_stratified_split(records, seed=42)
    assert len(splits["thai_cross_domain_test"]) == 1
    assert all(r["video_id"] != "carla_01" for r in splits["val"] + splits["test"])
    assert any(r["video_id"] == "carla_01" for r in splits["train"])

    all_assigned = (
        splits["train"] + splits["val"] + splits["test"] + splits["thai_cross_domain_test"]
    )
    verify_zero_leakage(all_assigned, group_key="video_id")

    # Confirm verify_zero_leakage catches injected leakage
    bad = list(all_assigned) + [{**splits["train"][0], "split": "test"}]
    with pytest.raises(ValueError, match="leakage"):
        verify_zero_leakage(bad, group_key="video_id")


def test_stage2_crop_padding_clamping_and_quality_filter(tmp_path: Path) -> None:
    # +20% padding and strict boundary clamping
    px1, py1, px2, py2 = compute_padded_bbox((5, 10, 105, 110), img_w=200, img_h=200, pad_ratio=0.20)
    # width=100 -> pad=20 -> 5-20 clamped to 0; 105+20=125
    assert (px1, py1, px2, py2) == (0, 0, 125, 130)

    # Minimum 32x32 crop quality filter
    tiny = np.random.randint(0, 255, size=(20, 40, 3), dtype=np.uint8)
    ok_tiny, reason_tiny = validate_crop(tiny, min_size_px=32)
    assert ok_tiny is False and "32px" in reason_tiny

    # Full crop_with_context & Stage 2 ImageFolder build
    img = np.random.default_rng(3).integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    img_path = tmp_path / "sample.jpg"
    cv2.imwrite(str(img_path), img)

    crop, _, reason = crop_with_context(img, (50, 50, 150, 150), pad_ratio=0.20)
    assert crop is not None and reason == "ok"
    assert crop.shape[:2] == (140, 140)  # 100 + 2*20

    # Hard negative interaction box mining
    hn_boxes = mine_hard_negative_interaction_boxes(
        [(20, 20, 80, 80), (65, 30, 130, 90)], img_w=320, img_h=240
    )
    assert len(hn_boxes) == 1
    assert hn_boxes[0] == (20.0, 20.0, 130.0, 90.0)

    manifest = [
        {
            "sample_id": "s1",
            "source_dataset": "cadp",
            "split": "train",
            "accident_class": "3_left_turn_merge",
            "image_path": str(img_path),
            "boxes_xyxy": [{"class_id": 5, "xyxy": [40, 40, 120, 120]}],
        }
    ]
    out_root = tmp_path / "stage2_crops"
    stats = build_stage2_crops(manifest, output_root=out_root)
    assert stats["written"] == 1
    assert (out_root / "train" / "3_left_turn_merge" / "s1_c0.jpg").exists()


def test_hsv_traffic_light_and_auto_labeler_fusion() -> None:
    # Red BGR signal crop -> class 3
    red_crop = np.zeros((32, 16, 3), dtype=np.uint8)
    cv2.circle(red_crop, (8, 8), 5, (0, 0, 255), -1)
    assert classify_traffic_light_hsv(red_crop) == TRAFFIC_LIGHT_RED_ID

    # Green BGR signal crop -> class 4
    green_crop = np.zeros((32, 16, 3), dtype=np.uint8)
    cv2.circle(green_crop, (8, 24), 5, (0, 255, 0), -1)
    assert classify_traffic_light_hsv(green_crop) == TRAFFIC_LIGHT_GREEN_ID

    # Yellow BGR signal crop -> class 4 (Tier 1 green/yellow spec)
    yellow_crop = np.zeros((32, 16, 3), dtype=np.uint8)
    cv2.circle(yellow_crop, (8, 16), 5, (0, 255, 255), -1)
    assert classify_traffic_light_hsv(yellow_crop) == TRAFFIC_LIGHT_GREEN_ID

    # Unlit dark signal crop -> None
    dark_crop = np.full((32, 16, 3), 20, dtype=np.uint8)
    assert classify_traffic_light_hsv(dark_crop) is None

    # Auto-labeler fusion: COCO car(2), motorcycle(3), bus(5), traffic light(9) + GT impact(5)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.circle(frame, (520, 40), 10, (0, 0, 255), -1)  # red signal inside box

    def mock_coco_preds(_img: np.ndarray):
        return [
            (2, 0.9, (100.0, 200.0, 200.0, 280.0)),   # car -> 0
            (3, 0.85, (240.0, 220.0, 290.0, 290.0)),  # motorcycle -> 1
            (5, 0.88, (320.0, 180.0, 440.0, 320.0)),  # bus -> 2 (heavy_vehicle)
            (9, 0.80, (505.0, 20.0, 535.0, 70.0)),    # traffic light -> 3 (red)
        ]

    labeler = Yolo26AutoLabeler(custom_predict_fn=mock_coco_preds)
    gt_impact = [YoloBox(5, 0.30, 0.50, 0.15, 0.15)]
    fused, info = labeler.label_frame(frame, existing_gt_boxes=gt_impact)
    class_ids = {b.class_id for b in fused}
    assert class_ids == {0, 1, 2, 3, 5}
    assert info["impact_label_source"] == "gt_box"

    # Subtype assignment: red light present -> 4_red_light_crash (auto heuristic)
    sub_cls, sub_src = assign_stage2_accident_subtype(
        {"accident_class": "1_rear_end", "subtype_label_source": "pending_auto_heuristic"},
        fused,
        zone_cfg=None,
        img_w=640,
        img_h=480,
    )
    assert sub_cls == "4_red_light_crash"
    assert sub_src == "auto_geometric_heuristic"

    # Explicit gt_metadata must never be overwritten
    sub_gt, src_gt = assign_stage2_accident_subtype(
        {"accident_class": "2_curve_runoff", "subtype_label_source": "gt_metadata"},
        fused,
        zone_cfg=None,
        img_w=640,
        img_h=480,
    )
    assert sub_gt == "2_curve_runoff"
    assert src_gt == "gt_metadata"


def test_flip_duplicate_guard_parsers_roi_and_disk_budget(tmp_path: Path) -> None:
    # Image flip duplicate detection (protects LHT against flipped HF/Roboflow copies)
    img = np.zeros((160, 240, 3), dtype=np.uint8)
    img[:, :100] = (200, 180, 50)
    cv2.rectangle(img, (20, 40), (90, 120), (0, 255, 255), -1)
    flipped = cv2.flip(img, 1)
    distinct = np.zeros((160, 240, 3), dtype=np.uint8)
    distinct[:80, :] = (10, 40, 220)
    cv2.circle(distinct, (120, 120), 35, (255, 255, 255), -1)

    p_orig = tmp_path / "orig.jpg"
    p_flip = tmp_path / "orig_aug_flip.jpg"
    p_dist = tmp_path / "distinct.jpg"
    cv2.imwrite(str(p_orig), img)
    cv2.imwrite(str(p_flip), flipped)
    cv2.imwrite(str(p_dist), distinct)

    logger = AuditLogger(report_path=tmp_path / "r.json", dropped_csv_path=tmp_path / "d.csv")
    kept, dropped = deduplicate_images_with_flip_guard(
        [
            {"sample_id": "orig_0", "source_dataset": "hf_cctv", "image_path": str(p_orig)},
            {"sample_id": "orig_0_aug_flip", "source_dataset": "hf_cctv", "image_path": str(p_flip)},
            {"sample_id": "dist_1", "source_dataset": "hf_cctv", "image_path": str(p_dist)},
        ],
        audit_logger=logger,
    )
    assert {r["sample_id"] for r in kept} == {"orig_0", "dist_1"}
    assert [r["sample_id"] for r in dropped] == ["orig_0_aug_flip"]
    assert any(ev.reason == "horizontal_flip_duplicate" for ev in logger.records)

    # Dataset format parsers: CADP VATIC, ACCIDENT metadata, TUMTraf-A OpenLABEL
    vatic = tmp_path / "cadp_vatic.txt"
    vatic.write_text('1 100 100 200 200 5 0 0 0 "Car"\n2 50 50 120 120 5 1 0 0 "Car"\n')
    parsed_vatic = parse_cadp_vatic_file(vatic, img_w=640, img_h=480)
    assert len(parsed_vatic[5]) == 1 and parsed_vatic[5][0].class_id == 0

    acc_csv = tmp_path / "labels.csv"
    acc_csv.write_text("video_id,collision_type,is_synthetic\nv1,rollover,false\nv2,t-bone,true\n")
    parsed_acc = parse_accident_benchmark_metadata(acc_csv)
    assert parsed_acc[0]["accident_class"] == "2_curve_runoff"
    assert parsed_acc[1]["accident_class"] == "4_red_light_crash"
    assert parsed_acc[1]["is_synthetic"] is True

    ol_json = tmp_path / "tumtraf.json"
    ol_json.write_text(
        json.dumps(
            {
                "openlabel": {
                    "frames": {
                        "0": {
                            "objects": {
                                "obj1": {
                                    "object_data": {
                                        "type": "truck",
                                        "bbox": [{"val": [320.0, 240.0, 120.0, 80.0]}],
                                    }
                                }
                            }
                        }
                    }
                }
            }
        )
    )
    parsed_ol = parse_tumtraf_openlabel_file(ol_json, img_w=640, img_h=480)
    assert parsed_ol[0][0].class_id == 2

    # Auto ROI generation
    zones_path = tmp_path / "zones.json"
    masks_dir = tmp_path / "masks"
    roi_res = auto_generate_camera_rois(
        [{"sample_id": "orig_0", "camera_id": "cam_auto_1", "width": 240, "height": 160, "image_path": str(p_orig)}],
        boxes_by_sample={"orig_0": [YoloBox(0, 0.5, 0.6, 0.2, 0.2)]},
        zones_path=zones_path,
        roi_masks_dir=masks_dir,
        previews_dir=tmp_path / "roi_prev",
    )
    assert "cam_auto_1" in roi_res["cameras_updated"]
    assert (masks_dir / "cam_auto_1.png").exists()
    assert json.loads(zones_path.read_text())["cameras"]["cam_auto_1"]["auto_generated"] is True

    # Disk budget guard
    ok_b, free_gb, used_gb = check_disk_budget(tmp_path, downloaded_bytes=0, max_download_gb=4.5, min_free_gb=1.0)
    assert ok_b is True and free_gb > 0
    ok_over, _, _ = check_disk_budget(
        tmp_path, downloaded_bytes=int(4.4 * 1024**3), max_download_gb=4.5, min_free_gb=1.0, incoming_bytes=int(0.5 * 1024**3)
    )
    assert ok_over is False


def test_visual_scene_clustering_and_near_dup_guard_prevent_cross_split_leakage(tmp_path: Path) -> None:
    from src.cleaning.video_dedup_audit import (
        cluster_visually_similar_video_ids,
        deduplicate_images_with_flip_guard,
    )

    # Create a structured asymmetric CCTV-like scene (road + building + car)
    base_img = np.zeros((160, 240, 3), dtype=np.uint8)
    base_img[:60, :] = (180, 160, 140)
    base_img[60:, :] = (70, 70, 75)
    cv2.rectangle(base_img, (20, 75), (90, 130), (220, 220, 230), -1)
    cv2.line(base_img, (0, 145), (240, 65), (240, 240, 240), 3)

    # Sibling frame 0.5s later: small moving car patch added (same background, corr ~0.90)
    sib_img = base_img.copy()
    cv2.rectangle(sib_img, (150, 95), (185, 125), (30, 30, 200), -1)

    # Near-identical copy (tiny noise, corr > 0.99) and horizontal flip copy
    near_copy = np.clip(base_img.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    flip_copy = cv2.flip(base_img, 1)

    # Distinct scene
    other_img = np.full((160, 240, 3), 40, dtype=np.uint8)
    cv2.circle(other_img, (180, 40), 35, (250, 240, 100), -1)
    cv2.rectangle(other_img, (10, 10), (110, 150), (120, 200, 90), -1)

    p_base = tmp_path / "hf_a_0001.jpg"
    p_sib = tmp_path / "hf_b_0099.jpg"
    p_near = tmp_path / "hf_a_near.jpg"
    p_flip = tmp_path / "hf_a_flip.jpg"
    p_other = tmp_path / "hf_c_0001.jpg"
    cv2.imwrite(str(p_base), base_img)
    cv2.imwrite(str(p_sib), sib_img)
    cv2.imwrite(str(p_near), near_copy)
    cv2.imwrite(str(p_flip), flip_copy)
    cv2.imwrite(str(p_other), other_img)

    # 1. Near-duplicate + horizontal flip guard drops near_copy and flip_copy
    kept, dropped = deduplicate_images_with_flip_guard(
        [
            {"sample_id": "base", "source_dataset": "hf_a", "image_path": str(p_base)},
            {"sample_id": "near", "source_dataset": "hf_a", "image_path": str(p_near)},
            {"sample_id": "flip", "source_dataset": "hf_a", "image_path": str(p_flip)},
            {"sample_id": "other", "source_dataset": "hf_c", "image_path": str(p_other)},
        ],
        phash_thresh=0,  # Force near-dup dHash+corr branch to catch near_copy & flip_copy
        dhash_thresh=0,
        near_dup_dhash_thresh=4,
        near_dup_corr_thresh=0.92,
    )
    assert {r["sample_id"] for r in kept} == {"base", "other"}
    assert {r["sample_id"] for r in dropped} == {"near", "flip"}

    # 2. Visual scene clustering merges sibling frames from DIFFERENT synthetic video_ids
    recs = [
        {"sample_id": "s_base", "video_id": "hf_a_vid_0001", "source_dataset": "hf_a", "image_path": str(p_base)},
        {"sample_id": "s_sib", "video_id": "hf_b_vid_0099", "source_dataset": "hf_b", "image_path": str(p_sib)},
        {"sample_id": "s_other", "video_id": "hf_c_vid_0005", "source_dataset": "hf_c", "image_path": str(p_other)},
    ]
    stats = cluster_visually_similar_video_ids(recs, dhash_thresh=4, corr_thresh=0.85)
    assert stats["merges_applied"] == 1
    assert recs[0]["video_id"] == recs[1]["video_id"]
    assert recs[1]["original_video_id"] == "hf_b_vid_0099"
    assert recs[2]["video_id"] != recs[0]["video_id"]
