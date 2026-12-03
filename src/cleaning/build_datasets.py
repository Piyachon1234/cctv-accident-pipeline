"""Build leak-free Stage 1 YOLO dataset and Stage 2 context-padded crops from cleaned manifest."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.cleaning.clean_and_split import (
    YoloBox,
    cluster_visually_similar_video_ids,
    compute_iou_xyxy,
    leak_free_group_split,
)
from src.common.config import (
    ACCIDENT_IMPACT_CLASS_ID,
    NORMAL_CLASS_NAME,
    STAGE2_CLASS_NAMES,
    VEHICLE_CLASS_IDS,
    load_jsonl,
    save_jsonl,
)

MINORITY_CLASSES_CTX40 = {"1_rear_end", "2_curve_runoff", "4_red_light_crash"}


def compute_padded_bbox(
    bbox_xyxy: Sequence[float], img_w: int, img_h: int, pad_ratio: float = 0.20
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy[:4])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return (
        max(0, int(np.floor(x1 - bw * pad_ratio))),
        max(0, int(np.floor(y1 - bh * pad_ratio))),
        min(int(img_w), int(np.ceil(x2 + bw * pad_ratio))),
        min(int(img_h), int(np.ceil(y2 + bh * pad_ratio))),
    )


def crop_with_context(
    frame_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    pad_ratio: float = 0.20,
    min_size_px: int = 32,
    max_aspect_ratio: float = 6.0,
) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int], str]:
    """Extract padded, clamped crop and reject corrupt/tiny/uniform/extreme-aspect crops."""
    img_h, img_w = frame_bgr.shape[:2]
    box = compute_padded_bbox(bbox_xyxy, img_w, img_h, pad_ratio)
    px1, py1, px2, py2 = box
    if px2 <= px1 or py2 <= py1:
        return None, box, "zero_area_crop"
    crop = frame_bgr[py1:py2, px1:px2]
    h, w = crop.shape[:2]
    if crop.size == 0 or not np.isfinite(crop).all():
        return None, box, "corrupt_crop"
    if h < min_size_px or w < min_size_px:
        return None, box, f"below_min_size_{min_size_px}px"
    if max(w / float(h), h / float(w)) > max_aspect_ratio:
        return None, box, "extreme_aspect_ratio"
    if float(np.std(crop)) < 1.5:
        return None, box, "flat_uniform_crop"
    return crop.copy(), box, "ok"


def mine_hard_negative_boxes(
    vehicle_boxes: Sequence[Sequence[float]], img_w: int, img_h: int, max_crops: int = 2
) -> List[Tuple[float, float, float, float]]:
    """Prefer closely interacting/overlapping vehicle pairs on normal traffic frames."""
    if not vehicle_boxes:
        return []
    diag = max(1.0, float(np.hypot(img_w, img_h)))
    pairs: List[Tuple[float, Tuple[float, float, float, float]]] = []
    for i in range(len(vehicle_boxes)):
        for j in range(i + 1, len(vehicle_boxes)):
            b1, b2 = vehicle_boxes[i], vehicle_boxes[j]
            iou = compute_iou_xyxy(b1, b2)
            dist = float(np.hypot((b1[0] + b1[2] - b2[0] - b2[2]) / 2.0, (b1[1] + b1[3] - b2[1] - b2[3]) / 2.0))
            if iou > 0.0 or dist < 0.25 * diag:
                score = 3.0 * iou + max(0.0, 1.0 - 4.0 * dist / diag)
                pairs.append((score, (min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3]))))
    if pairs:
        pairs.sort(key=lambda x: -x[0])
        return [b for _, b in pairs[:max_crops]]
    by_area = sorted(vehicle_boxes, key=lambda b: -(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])))
    return [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in by_area[:max_crops]]


def _extract_record_boxes(rec: Dict[str, Any], img_w: int, img_h: int) -> Tuple[List[YoloBox], List[Tuple[float, float, float, float]], List[Tuple[float, float, float, float]]]:
    yboxes: List[YoloBox] = []
    impacts: List[Tuple[float, float, float, float]] = []
    vehicles: List[Tuple[float, float, float, float]] = []
    for b in rec.get("boxes", []):
        yb = YoloBox(int(b["class_id"]), float(b["x_center"]), float(b["y_center"]), float(b["width"]), float(b["height"]))
        yboxes.append(yb)
        xy = yb.to_xyxy(img_w, img_h)
        if yb.class_id == ACCIDENT_IMPACT_CLASS_ID:
            impacts.append(xy)
        elif yb.class_id in VEHICLE_CLASS_IDS:
            vehicles.append(xy)
    return yboxes, impacts, vehicles


def rebuild_leak_free_datasets(
    manifest_path: str | Path = "data/cleaned/manifest.jsonl",
    stage1_dir: str | Path = "data/stage1_yolo",
    stage2_dir: str | Path = "data/stage2_crops",
    carla_source_dir: Optional[str | Path] = "data/stage2_crops_v4.nosync/train",
    provenance_out: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    report_out: str | Path = "logs/dataset_split_report.json",
    dhash_thresh: int = 4,
    corr_thresh: float = 0.85,
    seed: int = 42,
    preserve_splits: bool = False,
) -> Dict[str, Any]:
    """Re-cluster visually near-duplicate frames, re-split with zero leakage, and rebuild Stage 1 + Stage 2."""
    records = [r for r in load_jsonl(manifest_path) if Path(str(r.get("image_path", ""))).exists()]
    if preserve_splits:
        cluster_stats = {"preserved_existing_splits": True, "records_checked": len(records)}
        all_records = records
    else:
        cluster_stats = cluster_visually_similar_video_ids(
            records, dhash_thresh=dhash_thresh, corr_thresh=corr_thresh, check_horizontal_flip=True
        )
        split_map = leak_free_group_split(records, ratios=(0.70, 0.15, 0.15), seed=seed)
        all_records = split_map["train"] + split_map["val"] + split_map["test"]

    # Reset Stage 1 and Stage 2 directories cleanly
    s1_root, s2_root = Path(stage1_dir), Path(stage2_dir)
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            d = s1_root / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        for cls_name in STAGE2_CLASS_NAMES:
            d = s2_root / split / cls_name
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    s1_counts: Counter = Counter()
    s2_counts: Dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    crop_prov: List[Dict[str, Any]] = []

    for rec in all_records:
        split = rec["split"]
        sid = str(rec["sample_id"])
        img_src = Path(str(rec["image_path"]))
        img = cv2.imread(str(img_src))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        yboxes, impacts, vehicles = _extract_record_boxes(rec, img_w, img_h)

        # Stage 1 image + 6-class YOLO label
        s1_img = s1_root / "images" / split / f"{sid}{img_src.suffix or '.jpg'}"
        s1_lbl = s1_root / "labels" / split / f"{sid}.txt"
        shutil.copy2(img_src, s1_img)
        txt = "\n".join(b.to_yolo_line() for b in yboxes)
        s1_lbl.write_text(txt + ("\n" if txt else ""), encoding="utf-8")
        rec["label_path"] = str(s1_lbl)
        s1_counts[split] += 1

        # Stage 2 crops (skip heavily occluded stress-test frames from training)
        acc_cls = str(rec.get("accident_class", NORMAL_CLASS_NAME))
        if acc_cls not in STAGE2_CLASS_NAMES or (rec.get("stress_test_occluded", False) and split == "train"):
            continue
        targets = mine_hard_negative_boxes(vehicles, img_w, img_h, max_crops=2) if acc_cls == NORMAL_CLASS_NAME else impacts
        pad_variants = [(0.20, "")]
        if split == "train" and acc_cls in MINORITY_CLASSES_CTX40:
            pad_variants.append((0.40, "_ctx40"))

        for idx, box in enumerate(targets):
            for pad_ratio, suffix in pad_variants:
                crop, _, _ = crop_with_context(img, box, pad_ratio=pad_ratio)
                if crop is None:
                    continue
                crop_path = s2_root / split / acc_cls / f"{sid}_c{idx}{suffix}.jpg"
                cv2.imwrite(str(crop_path), crop)
                s2_counts[split][acc_cls] += 1
                crop_prov.append({
                    "crop_path": str(crop_path),
                    "split": split,
                    "class_name": acc_cls,
                    "sample_id": sid,
                    "video_id": str(rec["video_id"]),
                    "source_dataset": str(rec.get("source_dataset", "unknown")),
                    "is_synthetic": bool(rec.get("is_synthetic", False)),
                })

    # Optional CARLA synthetic train-only minority augmentation (strictly train split only)
    carla_added = 0
    if carla_source_dir and Path(carla_source_dir).exists():
        for cls_name in STAGE2_CLASS_NAMES:
            src_cls = Path(carla_source_dir) / cls_name
            if not src_cls.exists():
                continue
            for cf in sorted(src_cls.glob("carla_*.jpg")):
                dst = s2_root / "train" / cls_name / cf.name
                shutil.copy2(cf, dst)
                s2_counts["train"][cls_name] += 1
                carla_added += 1
                clip_vid = "_".join(cf.stem.split("_")[:-2]) or cf.stem
                crop_prov.append({
                    "crop_path": str(dst),
                    "split": "train",
                    "class_name": cls_name,
                    "sample_id": cf.stem,
                    "video_id": clip_vid,
                    "source_dataset": "carla_synthetic",
                    "is_synthetic": True,
                })

    save_jsonl(manifest_path, all_records)
    save_jsonl(provenance_out, crop_prov)

    report = {
        "visual_clustering": cluster_stats,
        "stage1_counts": dict(s1_counts),
        "stage2_counts": {s: dict(c) for s, c in s2_counts.items()},
        "carla_synthetic_train_added": carla_added,
    }
    rp = Path(report_out)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Rebuild leak-free Stage 1 & Stage 2 datasets.")
    p.add_argument("--manifest", default="data/cleaned/manifest.jsonl")
    p.add_argument("--stage1-dir", default="data/stage1_yolo")
    p.add_argument("--stage2-dir", default="data/stage2_crops")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preserve-splits", action="store_true")
    args = p.parse_args()
    print(json.dumps(rebuild_leak_free_datasets(
        args.manifest, args.stage1_dir, args.stage2_dir, seed=args.seed, preserve_splits=args.preserve_splits
    ), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
