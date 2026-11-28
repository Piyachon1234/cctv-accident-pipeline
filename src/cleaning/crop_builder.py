"""Stage 2 +20% context-preserving crop extraction, hard-negative interaction
mining, and minimum usable crop quality filtering.

Reference: Technical Specification Section 3.5 & Tier 3
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.cleaning.label_validator import YoloBox, compute_iou_xyxy
from src.common.constants import (
    ACCIDENT_IMPACT_CLASS_ID_6CLS,
    NORMAL_CLASS_NAME,
    STAGE2_CLASS_NAMES,
    VEHICLE_CLASS_IDS,
)
from src.common.logging_utils import AuditLogger


def compute_padded_bbox(
    bbox_xyxy: Sequence[float],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.20,
) -> Tuple[int, int, int, int]:
    """Expand bbox by +pad_ratio on all sides and clamp strictly to [0, img_w] x [0, img_h]."""
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy[:4])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_w = bw * pad_ratio
    pad_h = bh * pad_ratio

    px1 = max(0, int(np.floor(x1 - pad_w)))
    py1 = max(0, int(np.floor(y1 - pad_h)))
    px2 = min(int(img_w), int(np.ceil(x2 + pad_w)))
    py2 = min(int(img_h), int(np.ceil(y2 + pad_h)))
    return px1, py1, px2, py2


def validate_crop(
    crop_bgr: Optional[np.ndarray],
    min_size_px: int = 32,
    max_aspect_ratio: float = 6.0,
) -> Tuple[bool, str]:
    """Verify crop is non-corrupt, meets minimum 32x32 size, and avoids extreme aspect distortion."""
    if crop_bgr is None or crop_bgr.size == 0:
        return False, "empty_or_corrupt_crop"
    if not np.isfinite(crop_bgr).all():
        return False, "non_finite_crop_pixels"

    h, w = crop_bgr.shape[:2]
    if h < min_size_px or w < min_size_px:
        return False, f"below_min_size_{min_size_px}px"

    aspect = max(w / float(h), h / float(w))
    if aspect > max_aspect_ratio:
        return False, f"extreme_aspect_ratio_{aspect:.2f}"

    if float(np.std(crop_bgr)) < 1.5:
        return False, "flat_uniform_crop"

    return True, "ok"


def crop_with_context(
    frame_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    pad_ratio: float = 0.20,
    min_size_px: int = 32,
    max_aspect_ratio: float = 6.0,
) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int], str]:
    """Extract a +20% padded, boundary-clamped crop and validate its quality."""
    img_h, img_w = frame_bgr.shape[:2]
    px1, py1, px2, py2 = compute_padded_bbox(
        bbox_xyxy, img_w=img_w, img_h=img_h, pad_ratio=pad_ratio
    )
    if px2 <= px1 or py2 <= py1:
        return None, (px1, py1, px2, py2), "zero_area_crop"
    crop = frame_bgr[py1:py2, px1:px2]
    ok, reason = validate_crop(
        crop, min_size_px=min_size_px, max_aspect_ratio=max_aspect_ratio
    )
    if not ok:
        return None, (px1, py1, px2, py2), reason
    return crop.copy(), (px1, py1, px2, py2), "ok"


def mine_hard_negative_interaction_boxes(
    vehicle_boxes_xyxy: Sequence[Sequence[float]],
    img_w: int,
    img_h: int,
    max_crops: int = 2,
) -> List[Tuple[float, float, float, float]]:
    """Generate candidate interaction/near-miss boxes on 0_normal_traffic frames."""
    if not vehicle_boxes_xyxy:
        return []

    scored_unions: List[Tuple[float, Tuple[float, float, float, float]]] = []
    n = len(vehicle_boxes_xyxy)
    for i in range(n):
        for j in range(i + 1, n):
            b1 = vehicle_boxes_xyxy[i]
            b2 = vehicle_boxes_xyxy[j]
            iou = compute_iou_xyxy(b1, b2)
            c1x, c1y = (b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0
            c2x, c2y = (b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0
            dist = float(np.hypot(c1x - c2x, c1y - c2y))
            norm_diag = max(1.0, float(np.hypot(img_w, img_h)))
            # Prefer overlapping/close vehicle pairs (near-misses & perspective overlaps)
            proximity_score = 3.0 * iou + max(0.0, 1.0 - 4.0 * dist / norm_diag)
            if iou > 0.0 or dist < 0.25 * norm_diag:
                ux1 = min(float(b1[0]), float(b2[0]))
                uy1 = min(float(b1[1]), float(b2[1]))
                ux2 = max(float(b1[2]), float(b2[2]))
                uy2 = max(float(b1[3]), float(b2[3]))
                scored_unions.append((proximity_score, (ux1, uy1, ux2, uy2)))

    if scored_unions:
        scored_unions.sort(key=lambda x: -x[0])
        return [box for _, box in scored_unions[:max_crops]]

    # Fallback: largest single vehicle boxes as hard negatives
    by_area = sorted(
        vehicle_boxes_xyxy,
        key=lambda b: -max(0.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))),
    )
    return [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in by_area[:max_crops]]


def build_stage2_crops(
    manifest_records: Sequence[Dict[str, Any]],
    output_root: str | Path = "data/stage2_crops",
    config: Optional[Dict[str, Any]] = None,
    audit_logger: Optional[AuditLogger] = None,
) -> Dict[str, int]:
    """Generate +20% padded Stage 2 ImageFolder crops preserving group-aware splits."""
    cfg = (config or {}).get("stage2_crops", config or {})
    pad_ratio = float(cfg.get("pad_ratio", 0.20))
    min_size_px = int(cfg.get("min_crop_size_px", 32))
    max_aspect = float(cfg.get("max_aspect_ratio", 6.0))
    max_neg_crops = int(cfg.get("max_hard_negative_crops_per_frame", 2))

    out_dir = Path(output_root)
    for split in ("train", "val", "test"):
        for cls_name in STAGE2_CLASS_NAMES:
            (out_dir / split / cls_name).mkdir(parents=True, exist_ok=True)

    counts: Dict[str, int] = {"written": 0, "rejected": 0}
    for rec in manifest_records:
        split = str(rec.get("split", "train"))
        if split not in ("train", "val", "test"):
            continue
        if rec.get("stress_test_occluded", False) and split == "train":
            continue

        accident_cls = str(rec.get("accident_class", NORMAL_CLASS_NAME))
        if accident_cls not in STAGE2_CLASS_NAMES:
            continue

        img_path = Path(str(rec["image_path"]))
        frame = cv2.imread(str(img_path))
        if frame is None:
            counts["rejected"] += 1
            continue
        img_h, img_w = frame.shape[:2]

        # Collect boxes either from explicit xyxy list or YOLO label file
        impact_boxes: List[Tuple[float, float, float, float]] = []
        vehicle_boxes: List[Tuple[float, float, float, float]] = []

        if "boxes_xyxy" in rec:
            for b in rec["boxes_xyxy"]:
                cid = int(b["class_id"])
                xyxy = tuple(float(v) for v in b["xyxy"])
                if cid == ACCIDENT_IMPACT_CLASS_ID_6CLS:
                    impact_boxes.append(xyxy)
                elif cid in VEHICLE_CLASS_IDS:
                    vehicle_boxes.append(xyxy)
        elif rec.get("label_path") and Path(str(rec["label_path"])).exists():
            lbl_lines = Path(str(rec["label_path"])).read_text(encoding="utf-8").splitlines()
            for ln in lbl_lines:
                parts = ln.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(float(parts[0]))
                yb = YoloBox(
                    cid, float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                )
                xyxy = yb.to_xyxy(img_w, img_h)
                if cid == ACCIDENT_IMPACT_CLASS_ID_6CLS:
                    impact_boxes.append(xyxy)
                elif cid in VEHICLE_CLASS_IDS:
                    vehicle_boxes.append(xyxy)

        if accident_cls == NORMAL_CLASS_NAME:
            target_boxes = mine_hard_negative_interaction_boxes(
                vehicle_boxes, img_w=img_w, img_h=img_h, max_crops=max_neg_crops
            )
        else:
            target_boxes = impact_boxes

        sid = str(rec.get("sample_id", img_path.stem))
        src = str(rec.get("source_dataset", "unknown"))
        for idx, box in enumerate(target_boxes):
            crop, _, reason = crop_with_context(
                frame,
                box,
                pad_ratio=pad_ratio,
                min_size_px=min_size_px,
                max_aspect_ratio=max_aspect,
            )
            if crop is None:
                counts["rejected"] += 1
                if audit_logger is not None:
                    audit_logger.log_event(
                        stage="stage2_crop_builder",
                        sample_id=f"{sid}_c{idx}",
                        source_dataset=src,
                        file_path=img_path,
                        action="dropped",
                        reason=reason,
                        details=f"class={accident_cls}",
                    )
                continue

            crop_path = out_dir / split / accident_cls / f"{sid}_c{idx}.jpg"
            cv2.imwrite(str(crop_path), crop)
            counts["written"] += 1

    return counts


def main() -> None:  # pragma: no cover - CLI wrapper
    import argparse
    import json
    from src.common.logging_utils import load_yaml_config

    parser = argparse.ArgumentParser(
        description="Build +20% padded Stage 2 crops from cleaned manifest."
    )
    parser.add_argument("--manifest", default="data/cleaned/manifest.jsonl")
    parser.add_argument("--output-root", default="data/stage2_crops")
    parser.add_argument("--config", default="configs/cleaning.yaml")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    logger = AuditLogger()
    records: List[Dict[str, Any]] = []
    m_path = Path(args.manifest)
    if m_path.exists():
        for line in m_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    stats = build_stage2_crops(
        records, output_root=args.output_root, config=cfg, audit_logger=logger
    )
    logger.save()
    print(f"Stage 2 crop build finished: {stats}")


if __name__ == "__main__":  # pragma: no cover
    main()
