"""Stage 1 YOLO annotation validation, synchronization, duplicate-box removal,
leak-free group-aware stratified splitting, hard-negative mining, and single-class view.

Reference: Technical Specification Sections 3.3 & 3.4
"""

from __future__ import annotations

import math
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.common.constants import (
    ACCIDENT_IMPACT_CLASS_ID_6CLS,
    IMAGE_EXTENSIONS,
    STAGE2_CLASS_NAMES,
    VEHICLE_CLASS_IDS,
)
from src.common.logging_utils import AuditLogger


@dataclass
class YoloBox:
    """Validated YOLO normalized bounding box."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_xyxy(self, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
        bw = self.width * img_w
        bh = self.height * img_h
        cx = self.x_center * img_w
        cy = self.y_center * img_h
        return (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)

    def pixel_area(self, img_w: int, img_h: int) -> float:
        return (self.width * img_w) * (self.height * img_h)

    def to_yolo_line(self) -> str:
        return (
            f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} "
            f"{self.width:.6f} {self.height:.6f}"
        )


def compute_iou_xyxy(
    box_a: Sequence[float], box_b: Sequence[float]
) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(0.0, (float(box_a[2]) - float(box_a[0])) * (float(box_a[3]) - float(box_a[1])))
    area_b = max(0.0, (float(box_b[2]) - float(box_b[0])) * (float(box_b[3]) - float(box_b[1])))
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _clip_yolo_box(
    xc: float, yc: float, w: float, h: float
) -> Optional[Tuple[float, float, float, float]]:
    """Clip a normalized YOLO box to [0.0, 1.0] bounds; return None if area collapses."""
    x1 = max(0.0, min(1.0, xc - w / 2.0))
    y1 = max(0.0, min(1.0, yc - h / 2.0))
    x2 = max(0.0, min(1.0, xc + w / 2.0))
    y2 = max(0.0, min(1.0, yc + h / 2.0))
    nw = x2 - x1
    nh = y2 - y1
    if nw <= 1e-6 or nh <= 1e-6:
        return None
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, nw, nh)


def validate_yolo_label_file(
    label_path: str | Path,
    img_width: int,
    img_height: int,
    single_cls: bool = False,
    config: Optional[Dict[str, Any]] = None,
    audit_logger: Optional[AuditLogger] = None,
    sample_id: Optional[str] = None,
    source_dataset: str = "unknown",
    write_back: bool = False,
) -> Tuple[List[YoloBox], Dict[str, int]]:
    """Validate YOLO .txt lines: schema, class range, finiteness, bounds, micro-noise, IoU dedup."""
    cfg = (config or {}).get("label_validation", config or {})
    clip_bounds = bool(cfg.get("clip_out_of_bounds", True))
    min_area_px = float(cfg.get("min_box_area_px", 64.0))
    dup_iou_thresh = float(cfg.get("duplicate_iou_threshold", 0.95))

    valid_classes = {0} if single_cls else {0, 1, 2, 3, 4, 5}
    path = Path(label_path)
    sid = sample_id or path.stem
    stats = {
        "total_lines": 0,
        "kept": 0,
        "rejected_schema": 0,
        "rejected_class": 0,
        "rejected_non_finite_or_dim": 0,
        "rejected_oob": 0,
        "clipped_oob": 0,
        "rejected_micro_noise": 0,
        "removed_duplicates": 0,
    }

    if not path.exists():
        return [], stats

    raw_text = path.read_text(encoding="utf-8")
    parsed_boxes: List[YoloBox] = []

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        stats["total_lines"] += 1
        parts = line.split()
        if len(parts) != 5:
            stats["rejected_schema"] += 1
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="label_validation",
                    sample_id=sid,
                    source_dataset=source_dataset,
                    file_path=path,
                    action="dropped",
                    reason="invalid_yolo_schema",
                    details=f"line={line_no}: expected 5 tokens, got {len(parts)}",
                )
            continue

        try:
            cls_float = float(parts[0])
            if not math.isfinite(cls_float) or not cls_float.is_integer():
                raise ValueError("non-integer class_id")
            cls_id = int(cls_float)
            xc, yc, w, h = (float(p) for p in parts[1:])
        except ValueError:
            stats["rejected_schema"] += 1
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="label_validation",
                    sample_id=sid,
                    source_dataset=source_dataset,
                    file_path=path,
                    action="dropped",
                    reason="unparseable_yolo_values",
                    details=f"line={line_no}: '{line}'",
                )
            continue

        if cls_id not in valid_classes:
            stats["rejected_class"] += 1
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="label_validation",
                    sample_id=sid,
                    source_dataset=source_dataset,
                    file_path=path,
                    action="dropped",
                    reason="invalid_class_id",
                    details=f"line={line_no}: class_id={cls_id} not in {sorted(valid_classes)}",
                )
            continue

        if not all(math.isfinite(v) for v in (xc, yc, w, h)) or w <= 0.0 or h <= 0.0:
            stats["rejected_non_finite_or_dim"] += 1
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="label_validation",
                    sample_id=sid,
                    source_dataset=source_dataset,
                    file_path=path,
                    action="dropped",
                    reason="non_finite_or_non_positive_dim",
                    details=f"line={line_no}: ({xc}, {yc}, {w}, {h})",
                )
            continue

        x1 = xc - w / 2.0
        y1 = yc - h / 2.0
        x2 = xc + w / 2.0
        y2 = yc + h / 2.0
        is_oob = (
            xc < 0.0
            or xc > 1.0
            or yc < 0.0
            or yc > 1.0
            or x1 < 0.0
            or y1 < 0.0
            or x2 > 1.0
            or y2 > 1.0
            or w > 1.0
            or h > 1.0
        )
        if is_oob:
            if not clip_bounds:
                stats["rejected_oob"] += 1
                if audit_logger is not None:
                    audit_logger.log_event(
                        stage="label_validation",
                        sample_id=sid,
                        source_dataset=source_dataset,
                        file_path=path,
                        action="dropped",
                        reason="out_of_bounds_box",
                        details=f"line={line_no}: ({xc}, {yc}, {w}, {h})",
                    )
                continue
            clipped = _clip_yolo_box(xc, yc, w, h)
            if clipped is None:
                stats["rejected_oob"] += 1
                continue
            xc, yc, w, h = clipped
            stats["clipped_oob"] += 1
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="label_validation",
                    sample_id=sid,
                    source_dataset=source_dataset,
                    file_path=path,
                    action="modified",
                    reason="clipped_out_of_bounds_box",
                    details=f"line={line_no}",
                )

        box = YoloBox(class_id=cls_id, x_center=xc, y_center=yc, width=w, height=h)
        px_area = box.pixel_area(img_width, img_height)
        if px_area < min_area_px:
            stats["rejected_micro_noise"] += 1
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="label_validation",
                    sample_id=sid,
                    source_dataset=source_dataset,
                    file_path=path,
                    action="dropped",
                    reason="micro_noise_box",
                    details=f"line={line_no}: area_px={px_area:.2f} < {min_area_px}",
                )
            continue

        parsed_boxes.append(box)

    # Deduplicate same-class boxes with IoU > 0.95
    deduped: List[YoloBox] = []
    for box in parsed_boxes:
        box_xyxy = box.to_xyxy(img_width, img_height)
        is_dup = False
        for existing in deduped:
            if existing.class_id != box.class_id:
                continue
            iou = compute_iou_xyxy(box_xyxy, existing.to_xyxy(img_width, img_height))
            if iou > dup_iou_thresh:
                is_dup = True
                stats["removed_duplicates"] += 1
                if audit_logger is not None:
                    audit_logger.log_event(
                        stage="label_validation",
                        sample_id=sid,
                        source_dataset=source_dataset,
                        file_path=path,
                        action="dropped",
                        reason="duplicate_gt_box",
                        details=f"class_id={box.class_id}, iou={iou:.4f} > {dup_iou_thresh}",
                    )
                break
        if not is_dup:
            deduped.append(box)

    stats["kept"] = len(deduped)

    if write_back:
        content = "\n".join(b.to_yolo_line() for b in deduped)
        if content:
            content += "\n"
        path.write_text(content, encoding="utf-8")

    return deduped, stats


def synchronize_images_and_labels(
    images_dir: str | Path,
    labels_dir: str | Path,
    verified_negative_stems: Optional[Iterable[str]] = None,
    remove_orphaned_labels: bool = True,
    create_empty_for_negatives: bool = True,
    audit_logger: Optional[AuditLogger] = None,
) -> Dict[str, int]:
    """Remove orphaned .txt labels and ensure empty .txt exists for verified negatives."""
    img_root = Path(images_dir)
    lbl_root = Path(labels_dir)
    lbl_root.mkdir(parents=True, exist_ok=True)

    img_stems = {
        p.stem
        for p in img_root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    } if img_root.exists() else set()

    removed_orphans = 0
    for lbl_path in sorted(lbl_root.glob("*.txt")):
        if lbl_path.stem not in img_stems and remove_orphaned_labels:
            lbl_path.unlink()
            removed_orphans += 1
            if audit_logger is not None:
                audit_logger.log_event(
                    stage="label_validation",
                    sample_id=lbl_path.stem,
                    source_dataset="stage1_yolo",
                    file_path=lbl_path,
                    action="dropped",
                    reason="orphaned_label_file",
                    details="No matching image found",
                )

    created_empty = 0
    neg_stems = (
        set(verified_negative_stems)
        if verified_negative_stems is not None
        else img_stems
    )
    if create_empty_for_negatives:
        for stem in sorted(img_stems & neg_stems):
            lbl_path = lbl_root / f"{stem}.txt"
            if not lbl_path.exists():
                lbl_path.write_text("", encoding="utf-8")
                created_empty += 1

    return {
        "images_found": len(img_stems),
        "removed_orphans": removed_orphans,
        "created_empty_negative_labels": created_empty,
    }


def verify_zero_leakage(
    records: Sequence[Dict[str, Any]],
    group_key: str = "video_id",
) -> None:
    """Raise ValueError if any group spans multiple splits (train/val/test/held_out)."""
    group_splits: Dict[str, set[str]] = defaultdict(set)
    for rec in records:
        grp = str(rec.get(group_key) or rec.get("video_id") or rec.get("sample_id"))
        split = str(rec.get("split", ""))
        if split:
            group_splits[grp].add(split)

    leaked = {g: sorted(s) for g, s in group_splits.items() if len(s) > 1}
    if leaked:
        raise ValueError(f"Group leakage detected across splits for {group_key}: {leaked}")


def group_aware_stratified_split(
    records: Sequence[Dict[str, Any]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    group_key: str = "video_id",
    class_key: str = "accident_class",
    synthetic_train_only: bool = True,
    held_out_sources: Sequence[str] = ("thai_cross_domain_test", "thai_roadway_pool"),
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Split records into train/val/test/thai_cross_domain_test with zero group leakage."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-4:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    held_out_set = {s.lower() for s in held_out_sources}
    splits: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
        "thai_cross_domain_test": [],
    }

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    held_out_records: List[Dict[str, Any]] = []

    for rec in records:
        src = str(rec.get("source_dataset", "")).lower()
        if src in held_out_set:
            rec_copy = dict(rec)
            rec_copy["split"] = "thai_cross_domain_test"
            held_out_records.append(rec_copy)
        else:
            grp = str(rec.get(group_key) or rec.get("video_id") or rec["sample_id"])
            groups[grp].append(dict(rec))

    splits["thai_cross_domain_test"] = held_out_records

    # Separate synthetic-only groups if synthetic_train_only is True
    real_groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    rng = np.random.default_rng(seed)

    for grp_id in sorted(groups.keys()):
        items = groups[grp_id]
        has_synth = any(bool(it.get("is_synthetic", False)) for it in items)
        if synthetic_train_only and has_synth:
            for it in items:
                it["split"] = "train"
                splits["train"].append(it)
        else:
            real_groups.append((grp_id, items))

    # Shuffle real groups deterministically and sort larger/rarer groups first
    perm = rng.permutation(len(real_groups))
    shuffled_groups = [real_groups[i] for i in perm]

    class_totals: Counter[str] = Counter()
    for _, items in shuffled_groups:
        for it in items:
            class_totals[str(it.get(class_key, "0_normal_traffic"))] += 1

    # Prioritize groups containing rarer accident classes
    def group_priority(entry: Tuple[str, List[Dict[str, Any]]]) -> Tuple[int, int]:
        _, items = entry
        min_cls_freq = min(
            class_totals[str(it.get(class_key, "0_normal_traffic"))] for it in items
        )
        return (min_cls_freq, -len(items))

    ordered_groups = sorted(shuffled_groups, key=group_priority)

    target_ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    total_real_items = sum(len(items) for _, items in ordered_groups)
    split_item_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_class_counts: Dict[str, Counter[str]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }

    for _, items in ordered_groups:
        grp_cls = Counter(str(it.get(class_key, "0_normal_traffic")) for it in items)
        best_split = "train"
        best_score = float("inf")

        for s_name in ("train", "val", "test"):
            if target_ratios[s_name] <= 0.0:
                continue
            # Minimize normalized fill ratio (current+added)/desired so all splits
            # grow proportionally at target_ratios (70% / 15% / 15%) across every class.
            new_total = split_item_counts[s_name] + len(items)
            desired_total = max(1e-6, target_ratios[s_name] * max(1, total_real_items))
            overall_fill = new_total / desired_total
            overall_over = max(0.0, new_total - desired_total) / desired_total

            cls_fill = 0.0
            cls_over = 0.0
            for c_name, cnt in grp_cls.items():
                c_tot = max(1, class_totals[c_name])
                desired_c = max(0.5, target_ratios[s_name] * c_tot)
                new_c = split_class_counts[s_name][c_name] + cnt
                cls_fill += new_c / desired_c
                cls_over += max(0.0, new_c - desired_c) / desired_c

            score = 2.0 * (cls_fill + 2.0 * cls_over) + (overall_fill + 2.0 * overall_over)
            if score < best_score:
                best_score = score
                best_split = s_name

        for it in items:
            it["split"] = best_split
            splits[best_split].append(it)
        split_item_counts[best_split] += len(items)
        split_class_counts[best_split].update(grp_cls)

    all_assigned = (
        splits["train"]
        + splits["val"]
        + splits["test"]
        + splits["thai_cross_domain_test"]
    )
    verify_zero_leakage(all_assigned, group_key=group_key)
    return splits


def build_single_cls_dataset_view(
    stage1_6class_dir: str | Path,
    stage1_single_cls_dir: str | Path,
    impact_class_id: int = ACCIDENT_IMPACT_CLASS_ID_6CLS,
) -> Dict[str, int]:
    """Create a single-class Stage 1 dataset keeping ONLY class 5 (accident_impact) -> 0."""
    src_root = Path(stage1_6class_dir)
    dst_root = Path(stage1_single_cls_dir)
    stats = {"frames_copied": 0, "impact_boxes_kept": 0, "negative_empty_files": 0}

    for split in ("train", "val", "test"):
        src_img_dir = src_root / "images" / split
        src_lbl_dir = src_root / "labels" / split
        dst_img_dir = dst_root / "images" / split
        dst_lbl_dir = dst_root / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        if not src_img_dir.exists():
            continue

        for img_path in sorted(src_img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            shutil.copy2(img_path, dst_img_dir / img_path.name)
            stats["frames_copied"] += 1

            src_lbl = src_lbl_dir / f"{img_path.stem}.txt"
            dst_lbl = dst_lbl_dir / f"{img_path.stem}.txt"
            kept_lines: List[str] = []
            if src_lbl.exists():
                for line in src_lbl.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    if int(float(parts[0])) == impact_class_id:
                        kept_lines.append(
                            f"0 {parts[1]} {parts[2]} {parts[3]} {parts[4]}"
                        )
                        stats["impact_boxes_kept"] += 1
            if not kept_lines:
                stats["negative_empty_files"] += 1
            dst_lbl.write_text(
                ("\n".join(kept_lines) + "\n") if kept_lines else "",
                encoding="utf-8",
            )

    return stats


def mine_hard_negatives(
    frame_records: Sequence[Dict[str, Any]],
    top_k_per_video: int = 10,
    near_miss_min_iou: float = 0.05,
    near_miss_max_iou: float = 0.45,
) -> List[Dict[str, Any]]:
    """Select near-miss and high-density normal traffic frames as hard negatives."""
    by_video: Dict[str, List[Tuple[float, Dict[str, Any]]]] = defaultdict(list)

    for rec in frame_records:
        if rec.get("accident_class", "0_normal_traffic") != "0_normal_traffic":
            continue
        boxes = rec.get("boxes", [])
        img_w = int(rec.get("width", 1280))
        img_h = int(rec.get("height", 720))

        veh_xyxy = []
        for b in boxes:
            cls_id = int(b["class_id"]) if isinstance(b, dict) else int(b.class_id)
            if cls_id not in VEHICLE_CLASS_IDS:
                continue
            if isinstance(b, dict):
                yb = YoloBox(cls_id, b["x_center"], b["y_center"], b["width"], b["height"])
            else:
                yb = b
            veh_xyxy.append(yb.to_xyxy(img_w, img_h))

        near_miss_hits = 0
        for i in range(len(veh_xyxy)):
            for j in range(i + 1, len(veh_xyxy)):
                iou = compute_iou_xyxy(veh_xyxy[i], veh_xyxy[j])
                if near_miss_min_iou <= iou <= near_miss_max_iou:
                    near_miss_hits += 1

        score = 5.0 * near_miss_hits + 0.5 * len(veh_xyxy)
        vid = str(rec.get("video_id", "unknown"))
        by_video[vid].append((score, rec))

    mined: List[Dict[str, Any]] = []
    for vid in sorted(by_video.keys()):
        ranked = sorted(by_video[vid], key=lambda x: -x[0])
        for score, rec in ranked[:top_k_per_video]:
            rec_out = dict(rec)
            rec_out["hard_negative_score"] = score
            mined.append(rec_out)
    return mined


def main() -> None:  # pragma: no cover - CLI wrapper
    import argparse
    from src.common.logging_utils import load_yaml_config

    parser = argparse.ArgumentParser(
        description="Validate Stage 1 YOLO labels, synchronize images, and build single-class view."
    )
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--single-cls", action="store_true")
    parser.add_argument("--config", default="configs/cleaning.yaml")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    logger = AuditLogger()
    sync_stats = synchronize_images_and_labels(
        args.images_dir, args.labels_dir, audit_logger=logger
    )
    lbl_files = sorted(Path(args.labels_dir).glob("*.txt"))
    for lf in lbl_files:
        validate_yolo_label_file(
            lf,
            img_width=args.width,
            img_height=args.height,
            single_cls=args.single_cls,
            config=cfg,
            audit_logger=logger,
            write_back=True,
        )
    logger.save()
    print(f"Synchronized and validated {len(lbl_files)} label files: {sync_stats}")


if __name__ == "__main__":  # pragma: no cover
    main()
