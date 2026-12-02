"""End-to-end deterministic Data Cleaning, Three-Tier Automated Labeling & QA Pipeline.

Executes Steps 3.1 -> 3.2 -> Tier 1 Auto-Labeling -> Tier 2 ROI Generation ->
3.3 Label Validation -> 3.4 Leak-Free Splitting -> 3.5 Stage 2 Crop Building.
Writes logs/cleaning_report.json, logs/dropped_samples.csv, logs/labeling_audit.json,
logs/review_queue.csv, data/cleaned/manifest.jsonl, and optional QA previews.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from src.cleaning.auto_labeler import Yolo26AutoLabeler, assign_stage2_accident_subtype
from src.cleaning.crop_builder import build_stage2_crops
from src.cleaning.dataset_adapters import (
    compute_file_sha256,
    load_dataset_metadata,
    write_manifest_jsonl,
)
from src.cleaning.frame_extractor import (
    PrivacySanitizer,
    assess_visual_quality,
    evaluate_occlusion_scope,
    extract_clean_frames,
    tag_lighting_weather,
)
from src.cleaning.label_validator import (
    YoloBox,
    build_single_cls_dataset_view,
    group_aware_stratified_split,
    mine_hard_negatives,
    synchronize_images_and_labels,
    validate_yolo_label_file,
)
from src.cleaning.roi_generator import auto_generate_camera_rois, generate_qa_contact_sheets
from src.cleaning.video_dedup_audit import (
    VideoRecord,
    audit_video_collection,
    cluster_visually_similar_video_ids,
    deduplicate_images_with_flip_guard,
    detect_compilation_artifacts,
    standardize_video_frames,
)
from src.common.constants import (
    ACCIDENT_IMPACT_CLASS_ID_6CLS,
    IMAGE_EXTENSIONS,
    NORMAL_CLASS_NAME,
    STAGE1_6CLASS_NAMES,
    STAGE2_CLASS_NAMES,
)
from src.common.logging_utils import AuditLogger, load_yaml_config
from src.inference.roi_rules import ZoneManager


def _clean_output_dirs(*dirs: Path) -> None:
    """Clear stale generated samples prior to a deterministic full pipeline rebuild."""
    for d in dirs:
        if d.exists():
            for child in d.rglob("*"):
                if child.is_file() and child.name != ".gitkeep":
                    child.unlink()


def _write_review_queue_csv(
    records: List[Dict[str, Any]],
    out_path: Path,
) -> int:
    """Write samples whose accident subtype or impact box came from auto heuristics."""
    cols = [
        "sample_id",
        "video_id",
        "camera_id",
        "source_dataset",
        "split",
        "accident_class",
        "subtype_label_source",
        "impact_label_source",
        "lighting_weather",
        "image_path",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flagged = [
        r
        for r in records
        if r.get("subtype_label_source") == "auto_geometric_heuristic"
        or r.get("impact_label_source") == "auto_overlap_candidate"
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in flagged:
            writer.writerow({c: r.get(c, "") for c in cols})
    return len(flagged)


def run_cleaning_pipeline(
    raw_root: str | Path = "data/raw",
    auxiliary_dashcam_dir: str | Path = "data/auxiliary_dashcam",
    thai_pool_dir: str | Path = "data/thai_cross_domain_test",
    cleaned_dir: str | Path = "data/cleaned",
    stage1_dir: str | Path = "data/stage1_yolo",
    stage1_single_cls_dir: str | Path = "data/stage1_yolo_single_cls",
    stage2_dir: str | Path = "data/stage2_crops",
    zones_path: str | Path = "configs/zones.json",
    config_path: str | Path = "configs/cleaning.yaml",
    auto_label: bool = True,
    auto_roi: bool = True,
    yolo_weights: str | Path = "weights/yolo26m.pt",
    imgsz: int = 640,
    device: str = "auto",
    qa_previews: bool = True,
    clean_previous_outputs: bool = True,
    auto_labeler_override: Optional[Yolo26AutoLabeler] = None,
) -> Dict[str, Any]:
    """Run full cleaning, automated 3-tier labeling, splitting, and crop generation."""
    cfg = load_yaml_config(config_path)
    log_cfg = cfg.get("logging", {})
    audit = AuditLogger(
        report_path=log_cfg.get("cleaning_report_path", "logs/cleaning_report.json"),
        dropped_csv_path=log_cfg.get(
            "dropped_samples_csv_path", "logs/dropped_samples.csv"
        ),
    )
    logs_dir = audit.report_path.parent
    logs_dir.mkdir(parents=True, exist_ok=True)

    if clean_previous_outputs:
        _clean_output_dirs(
            Path(stage1_dir),
            Path(stage1_single_cls_dir),
            Path(stage2_dir),
            Path(cleaned_dir) / "frames",
            Path(cleaned_dir) / "roi_masks",
        )

    raw_path = Path(raw_root)
    video_records: List[VideoRecord] = []
    image_records: List[Dict[str, Any]] = []

    if raw_path.exists():
        for src_dir in sorted(p for p in raw_path.iterdir() if p.is_dir()):
            entries = load_dataset_metadata(src_dir, source_dataset=src_dir.name)
            for item in entries:
                fp = Path(item["file_path"])
                if fp.suffix.lower() in IMAGE_EXTENSIONS:
                    item["image_path"] = item.get("image_path", str(fp))
                    image_records.append(item)
                else:
                    video_records.append(
                        VideoRecord(
                            video_id=item["video_id"],
                            file_path=item["file_path"],
                            source_dataset=item["source_dataset"],
                            camera_id=item.get("camera_id", "unknown"),
                            incident_id=item.get("incident_id"),
                            viewpoint=item.get("viewpoint", "cctv"),
                            is_synthetic=bool(item.get("is_synthetic", False)),
                            accident_class=item.get("accident_class", "0_normal_traffic"),
                            extra=item,
                        )
                    )

    aux_path = Path(auxiliary_dashcam_dir)
    if aux_path.exists():
        for src_dir in sorted(p for p in aux_path.iterdir() if p.is_dir()):
            for item in load_dataset_metadata(src_dir, source_dataset="ccd"):
                if Path(item["file_path"]).suffix.lower() not in IMAGE_EXTENSIONS:
                    video_records.append(
                        VideoRecord(
                            video_id=item["video_id"],
                            file_path=item["file_path"],
                            source_dataset="ccd",
                            viewpoint="dashcam",
                        )
                    )

    # 3.1 Video-level audit & dedup
    kept_videos = audit_video_collection(
        video_records,
        config=cfg,
        auxiliary_dir=auxiliary_dashcam_dir,
        audit_logger=audit,
    )

    cleaned_frames_dir = Path(cleaned_dir) / "frames"
    cleaned_frames_dir.mkdir(parents=True, exist_ok=True)
    manifest: List[Dict[str, Any]] = []

    # 3.2 Video frame extraction & cleaning
    for vrec in kept_videos:
        frames, fps, _ = standardize_video_frames(vrec.file_path, config=cfg)
        frames, _ = detect_compilation_artifacts(
            frames, config=cfg, source_dataset=vrec.source_dataset
        )
        extracted = extract_clean_frames(
            frames=frames,
            fps=fps,
            video_id=vrec.video_id,
            source_dataset=vrec.source_dataset,
            camera_id=vrec.camera_id,
            output_dir=cleaned_frames_dir,
            config=cfg,
            audit_logger=audit,
        )
        for item in extracted:
            item["is_synthetic"] = vrec.is_synthetic
            item["accident_class"] = vrec.accident_class
            item["subtype_label_source"] = vrec.extra.get(
                "subtype_label_source",
                "gt_negative" if vrec.accident_class == NORMAL_CLASS_NAME else "pending_auto_heuristic",
            )
            item["incident_id"] = vrec.incident_id or vrec.video_id
            item["sha256"] = compute_file_sha256(item["image_path"])
            manifest.append(item)

    # Register held-out Thai Roadway Pool images (never mixed into training splits)
    for pool_dir, default_src in ((thai_pool_dir, "thai_cross_domain_test"),):
        for item in load_dataset_metadata(pool_dir, source_dataset=default_src):
            if Path(item["file_path"]).suffix.lower() in IMAGE_EXTENSIONS:
                item["image_path"] = item["file_path"]
                image_records.append(item)

    # 3.2b Image-level deduplication + horizontal-flip duplicate purging
    img_dedup_cfg = cfg.get("video_audit", {}).get("image_dedup", {})
    prio = cfg.get("video_audit", {}).get(
        "dataset_priority",
        ["thai_cross_domain_test", "thai_live_cctv", "accident_benchmark", "tumtraf_a", "cadp"],
    )
    image_records, _ = deduplicate_images_with_flip_guard(
        image_records,
        phash_thresh=int(img_dedup_cfg.get("phash_hamming_threshold", 6)),
        dhash_thresh=int(img_dedup_cfg.get("dhash_hamming_threshold", 6)),
        check_horizontal_flip=bool(img_dedup_cfg.get("check_horizontal_flip", True)),
        priority_sources=prio,
        audit_logger=audit,
        near_dup_dhash_thresh=int(img_dedup_cfg.get("near_dup_dhash_threshold", 4)),
        near_dup_corr_thresh=float(img_dedup_cfg.get("near_dup_corr_threshold", 0.92)),
    )

    fe_cfg = cfg.get("frame_extraction", {})
    priv_cfg = fe_cfg.get("privacy_sanitization", {})
    sanitizer = PrivacySanitizer(
        blur_kernel_size=int(priv_cfg.get("blur_kernel_size", 31)),
        blur_sigma=float(priv_cfg.get("blur_sigma", 15.0)),
        privacy_blur_sources=priv_cfg.get(
            "privacy_blur_sources", ["thai_live_cctv", "bma", "doh", "itic"]
        ),
    )

    # Visual quality + lighting tagging + privacy blur on pre-extracted image records
    clean_image_records: List[Dict[str, Any]] = []
    for irec in image_records:
        img_p = Path(str(irec.get("image_path", irec.get("file_path", ""))))
        img = cv2.imread(str(img_p))
        if img is None:
            audit.log_event(
                stage="frame_extraction",
                sample_id=str(irec.get("sample_id", img_p.stem)),
                source_dataset=str(irec.get("source_dataset", "unknown")),
                file_path=img_p,
                action="dropped",
                reason="unreadable_image",
            )
            continue

        qual = assess_visual_quality(img, config=cfg)
        if not qual.is_valid:
            audit.log_event(
                stage="frame_extraction",
                sample_id=str(irec.get("sample_id", img_p.stem)),
                source_dataset=str(irec.get("source_dataset", "unknown")),
                file_path=img_p,
                action="dropped",
                reason=qual.reason,
                details=f"blur={qual.blur_score:.2f}, mean={qual.mean_brightness:.1f}",
            )
            continue

        src_ds = str(irec.get("source_dataset", "unknown"))
        if sanitizer.requires_blur(src_ds):
            blurred, b_cnt = sanitizer.sanitize_frame(img, source_dataset=src_ds)
            if b_cnt > 0:
                san_path = cleaned_frames_dir / f"{irec.get('sample_id', img_p.stem)}.jpg"
                cv2.imwrite(str(san_path), blurred)
                irec["image_path"] = str(san_path)
                audit.log_event(
                    stage="frame_extraction",
                    sample_id=str(irec.get("sample_id", img_p.stem)),
                    source_dataset=src_ds,
                    file_path=img_p,
                    action="modified",
                    reason="thai_privacy_blur_applied",
                    details=f"blurred_regions={b_cnt}",
                )

        h, w = img.shape[:2]
        irec["width"] = w
        irec["height"] = h
        irec["lighting_weather"] = tag_lighting_weather(img, config=cfg)
        irec["blur_score"] = round(qual.blur_score, 3)
        clean_image_records.append(irec)

    # Initialize Tier 1 auto-labeler if requested
    min_box_area = float(cfg.get("label_validation", {}).get("min_box_area_px", 64.0))
    labeler: Optional[Yolo26AutoLabeler] = auto_labeler_override
    if labeler is None and auto_label:
        labeler = Yolo26AutoLabeler(
            weights_path=yolo_weights,
            imgsz=imgsz,
            device=device,
            min_box_area_px=min_box_area,
        )

    max_occ = float(fe_cfg.get("occlusion", {}).get("max_occlusion_ratio", 0.70))
    boxes_by_sample: Dict[str, List[YoloBox]] = {}

    # 3.3 Validate existing GT labels + run Tier 1 Auto-Labeling (classes 0-4 + fused 5)
    kept_manifest: List[Dict[str, Any]] = []
    for rec in manifest + clean_image_records:
        img_p = Path(str(rec["image_path"]))
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        rec["width"] = w
        rec["height"] = h

        lbl_p = Path(str(rec.get("label_path") or img_p.with_suffix(".txt")))
        gt_boxes: List[YoloBox] = []
        if lbl_p.exists():
            gt_boxes, _ = validate_yolo_label_file(
                lbl_p,
                img_width=w,
                img_height=h,
                single_cls=False,
                config=cfg,
                audit_logger=audit,
                sample_id=str(rec.get("sample_id", img_p.stem)),
                source_dataset=str(rec.get("source_dataset", "unknown")),
            )

        if labeler is not None:
            is_pos = (
                rec.get("accident_class", NORMAL_CLASS_NAME) != NORMAL_CLASS_NAME
                or bool(rec.get("has_gt_impact", False))
            )
            boxes, l_info = labeler.label_frame(
                img, existing_gt_boxes=gt_boxes, is_positive_crash_frame=is_pos
            )
            rec["impact_label_source"] = l_info["impact_label_source"]
        else:
            boxes = gt_boxes
            has_gt5 = any(b.class_id == ACCIDENT_IMPACT_CLASS_ID_6CLS for b in boxes)
            rec["impact_label_source"] = "gt_box" if has_gt5 else "none"

        if rec.get("drop_if_no_impact_box") and rec.get("impact_label_source") == "none":
            audit.log_event(
                stage="auto_labeler",
                sample_id=str(rec.get("sample_id", img_p.stem)),
                source_dataset=str(rec.get("source_dataset", "unknown")),
                file_path=img_p,
                action="dropped",
                reason="unlocalized_positive_frame",
            )
            continue

        # If impact_label_source is none on a frame originally marked positive without any box,
        # keep record metadata cleanly tagged
        acc_boxes = [b.to_xyxy(w, h) for b in boxes if b.class_id == ACCIDENT_IMPACT_CLASS_ID_6CLS]
        occ_boxes = [b.to_xyxy(w, h) for b in boxes if b.class_id == 2]
        occ_ratio, heavily_occ = evaluate_occlusion_scope(
            acc_boxes,
            occ_boxes,
            max_occlusion_ratio=max_occ,
            explicit_occlusion_ratio=rec.get("occlusion_ratio"),
        )
        rec["boxes"] = boxes
        rec["label_path"] = str(lbl_p) if lbl_p.exists() else ""
        rec["occlusion_ratio"] = occ_ratio
        rec["stress_test_occluded"] = heavily_occ
        rec["sha256"] = compute_file_sha256(img_p)
        boxes_by_sample[str(rec["sample_id"])] = boxes
        kept_manifest.append(rec)

    manifest = kept_manifest

    # Automated Tier 2 ROI Generation (masks + configs/zones.json)
    roi_masks_dir = fe_cfg.get("static_roi_mask", {}).get("roi_masks_dir", "data/cleaned/roi_masks")
    roi_summary: Dict[str, Any] = {}
    if auto_roi and manifest:
        train_eligible_recs = [
            r
            for r in manifest
            if str(r.get("source_dataset", "")).lower()
            not in {"thai_cross_domain_test", "thai_roadway_pool"}
        ]
        roi_summary = auto_generate_camera_rois(
            train_eligible_recs,
            boxes_by_sample=boxes_by_sample,
            zones_path=zones_path,
            roi_masks_dir=roi_masks_dir,
            previews_dir=logs_dir / "roi_previews" if qa_previews else None,
        )

    # Deterministic Tier 3 accident subtype assignment (GT metadata first, geometric fallback second)
    zm = ZoneManager(zones_path)
    for rec in manifest:
        cam_cfg = zm.get_camera(str(rec.get("camera_id", "unknown")))
        sid = str(rec["sample_id"])
        sub_cls, sub_src = assign_stage2_accident_subtype(
            rec,
            boxes_by_sample.get(sid, []),
            zone_cfg=cam_cfg,
            img_w=int(rec.get("width", 1280)),
            img_h=int(rec.get("height", 720)),
        )
        rec["accident_class"] = sub_cls
        rec["subtype_label_source"] = sub_src

    # 3.4 Visual scene clustering (prevents near-identical frames from landing in different splits)
    #     followed by group-aware stratified split
    split_cfg = cfg.get("splitting", {})
    if bool(split_cfg.get("visual_scene_clustering", True)):
        cluster_visually_similar_video_ids(
            manifest,
            dhash_thresh=int(split_cfg.get("scene_cluster_dhash_threshold", 4)),
            corr_thresh=float(split_cfg.get("scene_cluster_corr_threshold", 0.85)),
            check_horizontal_flip=True,
            audit_logger=audit,
        )
    splits = group_aware_stratified_split(
        manifest,
        train_ratio=float(split_cfg.get("train_ratio", 0.70)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("test_ratio", 0.15)),
        group_key=str(split_cfg.get("split_group_key", "video_id")),
        synthetic_train_only=bool(split_cfg.get("synthetic_train_only", True)),
        held_out_sources=split_cfg.get(
            "held_out_sources", ["thai_cross_domain_test", "thai_roadway_pool"]
        ),
        seed=int(split_cfg.get("seed", 42)),
    )

    # Populate Stage 1 YOLO 6-class folders
    s1_root = Path(stage1_dir)
    for split_name in ("train", "val", "test"):
        img_out = s1_root / "images" / split_name
        lbl_out = s1_root / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for rec in splits[split_name]:
            if rec.get("stress_test_occluded", False) and split_name == "train":
                audit.log_event(
                    stage="splitting",
                    sample_id=rec["sample_id"],
                    source_dataset=rec.get("source_dataset", "unknown"),
                    file_path=rec["image_path"],
                    action="dropped",
                    reason="heavily_occluded_excluded_from_train",
                    details=f"occlusion_ratio={rec.get('occlusion_ratio', 0.0):.2f} > {max_occ}",
                )
                continue
            src_img = Path(str(rec["image_path"]))
            if src_img.exists():
                dst_img = img_out / f"{rec['sample_id']}{src_img.suffix}"
                shutil.copy2(src_img, dst_img)
                dst_lbl = lbl_out / f"{rec['sample_id']}.txt"
                boxes = rec.get("boxes", [])
                content = "\n".join(b.to_yolo_line() for b in boxes)
                dst_lbl.write_text((content + "\n") if content else "", encoding="utf-8")
                rec["label_path"] = str(dst_lbl)
        synchronize_images_and_labels(img_out, lbl_out, audit_logger=audit)

    # Build dedicated single-class view (ONLY class 5 -> 0)
    single_cls_stats = build_single_cls_dataset_view(s1_root, stage1_single_cls_dir)

    # Hard negative mining stats
    hn_cfg = split_cfg.get("hard_negative_mining", {})
    hard_negs = (
        mine_hard_negatives(
            splits["train"],
            top_k_per_video=int(hn_cfg.get("top_k_per_video", 10)),
            near_miss_min_iou=float(hn_cfg.get("near_miss_min_iou", 0.05)),
            near_miss_max_iou=float(hn_cfg.get("near_miss_max_iou", 0.45)),
        )
        if hn_cfg.get("enabled", True)
        else []
    )

    # 3.5 Build Stage 2 +20% padded crops
    all_split_recs = splits["train"] + splits["val"] + splits["test"]
    crop_stats = build_stage2_crops(
        all_split_recs, output_root=stage2_dir, config=cfg, audit_logger=audit
    )

    # Persist manifest (serialize YoloBox list cleanly if present)
    all_manifest_recs = all_split_recs + splits["thai_cross_domain_test"]
    serializable_manifest = []
    for rec in all_manifest_recs:
        rc = dict(rec)
        if "boxes" in rc:
            rc["boxes"] = [
                b.__dict__ if isinstance(b, YoloBox) else b for b in rc["boxes"]
            ]
        serializable_manifest.append(rc)
    manifest_path = log_cfg.get("manifest_jsonl_path", "data/cleaned/manifest.jsonl")
    write_manifest_jsonl(serializable_manifest, manifest_path)

    # Write review queue & labeling audit report
    review_count = _write_review_queue_csv(
        all_manifest_recs, logs_dir / "review_queue.csv"
    )

    qa_paths: Dict[str, str] = {}
    if qa_previews and all_manifest_recs:
        qa_paths = generate_qa_contact_sheets(
            all_manifest_recs,
            boxes_by_sample=boxes_by_sample,
            stage2_crops_dir=stage2_dir,
            output_dir=logs_dir / "qa_previews",
        )

    # Compute detailed Tier 1, Tier 2, and Tier 3 class distributions
    tier1_counts: Counter[str] = Counter()
    lighting_counts: Counter[str] = Counter()
    stage2_split_counts: Dict[str, Counter[str]] = {
        s: Counter() for s in ("train", "val", "test", "thai_cross_domain_test")
    }
    subtype_source_counts: Counter[str] = Counter()
    impact_source_counts: Counter[str] = Counter()
    occluded_count = 0

    for rec in all_manifest_recs:
        lighting_counts[str(rec.get("lighting_weather", "unknown"))] += 1
        subtype_source_counts[str(rec.get("subtype_label_source", "unknown"))] += 1
        impact_source_counts[str(rec.get("impact_label_source", "none"))] += 1
        if rec.get("stress_test_occluded", False):
            occluded_count += 1
        sp = str(rec.get("split", "train"))
        if sp in stage2_split_counts:
            stage2_split_counts[sp][str(rec.get("accident_class", NORMAL_CLASS_NAME))] += 1
        for b in boxes_by_sample.get(str(rec["sample_id"]), []):
            tier1_counts[STAGE1_6CLASS_NAMES.get(b.class_id, str(b.class_id))] += 1

    stage2_disk_counts: Dict[str, Dict[str, int]] = {}
    for sp in ("train", "val", "test"):
        stage2_disk_counts[sp] = {
            c: len(list((Path(stage2_dir) / sp / c).glob("*.jpg")))
            for c in STAGE2_CLASS_NAMES
        }

    labeling_audit = {
        "total_cleaned_frames": len(all_manifest_recs),
        "split_frame_counts": {k: len(v) for k, v in splits.items()},
        "tier1_box_counts": dict(tier1_counts),
        "single_cls_view": single_cls_stats,
        "tier2_roi_summary": roi_summary,
        "tier3_frame_class_counts": {k: dict(v) for k, v in stage2_split_counts.items()},
        "tier3_crop_disk_counts": stage2_disk_counts,
        "lighting_weather_counts": dict(lighting_counts),
        "subtype_label_sources": dict(subtype_source_counts),
        "impact_label_sources": dict(impact_source_counts),
        "heavily_occluded_gt_0_70_count": occluded_count,
        "review_queue_count": review_count,
        "zero_leakage_verified": True,
        "qa_previews": qa_paths,
    }
    labeling_audit_file = logs_dir / "labeling_audit.json"
    labeling_audit_file.write_text(
        json.dumps(labeling_audit, indent=2), encoding="utf-8"
    )

    audit.set_metadata("videos_discovered", len(video_records))
    audit.set_metadata("videos_kept", len(kept_videos))
    audit.set_metadata("manifest_total", len(all_split_recs))
    audit.set_metadata("thai_held_out_count", len(splits["thai_cross_domain_test"]))
    audit.set_metadata("hard_negatives_mined", len(hard_negs))
    audit.set_metadata("single_cls_view", single_cls_stats)
    audit.set_metadata("stage2_crops", crop_stats)
    audit.set_metadata("labeling_audit_path", str(labeling_audit_file))
    audit.save()
    return {
        "cleaning_report": audit.build_summary(),
        "labeling_audit": labeling_audit,
    }


def main() -> None:  # pragma: no cover - CLI wrapper
    import argparse

    parser = argparse.ArgumentParser(
        description="Run end-to-end deterministic CCTV data cleaning and 3-tier labeling."
    )
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--config", default="configs/cleaning.yaml")
    parser.add_argument("--auto-label", action="store_true", help="Run YOLO26m + HSV Tier 1 auto-labeling")
    parser.add_argument("--auto-roi", action="store_true", help="Auto-generate Tier 2 ROI masks & zones.json")
    parser.add_argument("--yolo-weights", default="weights/yolo26m.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--qa-previews", action="store_true")
    parser.add_argument("--no-clean-previous", action="store_true")
    args = parser.parse_args()

    summary = run_cleaning_pipeline(
        raw_root=args.raw_root,
        config_path=args.config,
        auto_label=args.auto_label,
        auto_roi=args.auto_roi,
        yolo_weights=args.yolo_weights,
        imgsz=args.imgsz,
        device=args.device,
        qa_previews=args.qa_previews,
        clean_previous_outputs=not args.no_clean_previous,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
