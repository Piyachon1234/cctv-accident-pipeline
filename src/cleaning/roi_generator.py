"""Automated Tier 2 static ROI mask generation, zones.json updating,
and visual QA contact-sheet / ROI overlay preview rendering.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.cleaning.label_validator import YoloBox
from src.common.constants import (
    STAGE1_6CLASS_NAMES,
    STAGE2_CLASS_NAMES,
    TRAFFIC_LIGHT_GREEN_ID,
    TRAFFIC_LIGHT_RED_ID,
    VEHICLE_CLASS_IDS,
)

TIER1_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (255, 180, 0),    # car: cyan-blue
    1: (255, 0, 255),    # motorcycle: magenta
    2: (0, 165, 255),    # heavy_vehicle: orange
    3: (0, 0, 255),      # traffic_light_red: red
    4: (0, 220, 0),      # traffic_light_green: green
    5: (0, 255, 255),    # accident_impact: yellow
}


def _rect_poly(x1: int, y1: int, x2: int, y2: int) -> List[List[int]]:
    return [[int(x1), int(y1)], [int(x2), int(y1)], [int(x2), int(y2)], [int(x1), int(y2)]]


def auto_generate_camera_rois(
    manifest_records: Sequence[Dict[str, Any]],
    boxes_by_sample: Dict[str, List[YoloBox]],
    zones_path: str | Path = "configs/zones.json",
    roi_masks_dir: str | Path = "data/cleaned/roi_masks",
    previews_dir: Optional[str | Path] = "logs/roi_previews",
) -> Dict[str, Any]:
    """Generate per-camera binary road ROI masks and update Tier 2 configs/zones.json."""
    by_cam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in manifest_records:
        cam_id = str(rec.get("camera_id") or "unknown")
        by_cam[cam_id].append(rec)

    mask_root = Path(roi_masks_dir)
    mask_root.mkdir(parents=True, exist_ok=True)
    prev_root = Path(previews_dir) if previews_dir else None
    if prev_root is not None:
        prev_root.mkdir(parents=True, exist_ok=True)

    zp = Path(zones_path)
    if zp.exists():
        zones_data = json.loads(zp.read_text(encoding="utf-8"))
    else:
        zones_data = {"schema_version": "1.1", "cameras": {}}
    cameras_dict = zones_data.setdefault("cameras", {})

    generated_cameras: List[str] = []
    for cam_id in sorted(by_cam.keys()):
        recs = by_cam[cam_id]
        # Representative resolution from first valid record
        img_w = int(recs[0].get("width", 1280))
        img_h = int(recs[0].get("height", 720))

        activity_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        veh_count = 0
        tl_boxes: List[Tuple[float, float, float, float]] = []

        for rec in recs:
            sid = str(rec["sample_id"])
            rw = int(rec.get("width", img_w))
            rh = int(rec.get("height", img_h))
            for b in boxes_by_sample.get(sid, []):
                x1, y1, x2, y2 = b.to_xyxy(rw, rh)
                sx1 = max(0, min(img_w, int(round(x1 * img_w / max(1, rw)))))
                sy1 = max(0, min(img_h, int(round(y1 * img_h / max(1, rh)))))
                sx2 = max(0, min(img_w, int(round(x2 * img_w / max(1, rw)))))
                sy2 = max(0, min(img_h, int(round(y2 * img_h / max(1, rh)))))
                if b.class_id in VEHICLE_CLASS_IDS and sx2 > sx1 and sy2 > sy1:
                    activity_mask[sy1:sy2, sx1:sx2] = 255
                    veh_count += 1
                elif b.class_id in (TRAFFIC_LIGHT_RED_ID, TRAFFIC_LIGHT_GREEN_ID):
                    tl_boxes.append((sx1, sy1, sx2, sy2))

        # Ensure a clean road-region mask even when sample count per camera is sparse
        if veh_count >= 5:
            k_size = max(15, int(min(img_w, img_h) * 0.08) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
            road_mask = cv2.morphologyEx(activity_mask, cv2.MORPH_CLOSE, kernel)
            road_mask = cv2.dilate(road_mask, kernel, iterations=1)
        else:
            road_mask = np.zeros((img_h, img_w), dtype=np.uint8)
            road_mask[int(0.18 * img_h) :, :] = 255

        mask_file = mask_root / f"{cam_id}.png"
        cv2.imwrite(str(mask_file), road_mask)

        # Derive bounding road envelope from road_mask
        ys, xs = np.where(road_mask > 0)
        if len(xs) > 0 and len(ys) > 0:
            rx1, rx2 = int(np.min(xs)), int(np.max(xs))
            ry1, ry2 = int(np.min(ys)), int(np.max(ys))
        else:
            rx1, ry1, rx2, ry2 = int(0.05 * img_w), int(0.20 * img_h), int(0.95 * img_w), int(0.96 * img_h)

        margin_x = max(10, int(0.08 * (rx2 - rx1)))
        margin_y = max(10, int(0.08 * (ry2 - ry1)))

        curve_poly = _rect_poly(
            rx1 + margin_x, ry1 + margin_y, max(rx1 + margin_x + 10, rx2 - margin_x), ry2
        )
        left_merge_poly = _rect_poly(
            rx1, int(ry1 + 0.40 * (ry2 - ry1)), int(rx1 + 0.42 * (rx2 - rx1)), ry2
        )
        inter_poly = _rect_poly(
            int(rx1 + 0.20 * (rx2 - rx1)),
            int(ry1 + 0.15 * (ry2 - ry1)),
            int(rx1 + 0.80 * (rx2 - rx1)),
            int(ry1 + 0.85 * (ry2 - ry1)),
        )

        tl_roi = None
        if tl_boxes:
            tx1 = max(0, int(min(b[0] for b in tl_boxes)) - 15)
            ty1 = max(0, int(min(b[1] for b in tl_boxes)) - 15)
            tx2 = min(img_w, int(max(b[2] for b in tl_boxes)) + 15)
            ty2 = min(img_h, int(max(b[3] for b in tl_boxes)) + 15)
            tl_roi = _rect_poly(tx1, ty1, tx2, ty2)

        # Only populate/update if not manually human-verified
        existing = cameras_dict.get(cam_id, {})
        if not existing.get("verified_by_human", False):
            cameras_dict[cam_id] = {
                "description": f"Auto-generated Tier 2 ROI template for {cam_id}",
                "roi_mask_path": str(mask_file),
                "fps_nominal": 10.0,
                "boundary_margin_px": 8.0,
                "homography_matrix": None,
                "auto_generated": True,
                "verified_by_human": False,
                "Curve_Boundary_Zone": curve_poly,
                "Left_Turn_Merge_Zone": left_merge_poly,
                "Intersection_Conflict_Zone": inter_poly,
                "traffic_light_roi": tl_roi,
            }
            generated_cameras.append(cam_id)

        if prev_root is not None:
            sample_img = cv2.imread(str(recs[0].get("image_path", "")))
            if sample_img is not None:
                vis = cv2.resize(sample_img, (img_w, img_h))
                for poly, col, lbl in (
                    (curve_poly, (0, 255, 255), "Curve"),
                    (left_merge_poly, (255, 0, 255), "LeftMerge"),
                    (inter_poly, (0, 165, 255), "Intersection"),
                ):
                    pts = np.asarray(poly, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(vis, [pts], True, col, 2)
                    cv2.putText(vis, lbl, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                cv2.imwrite(str(prev_root / f"{cam_id}_roi.jpg"), vis)

    zp.parent.mkdir(parents=True, exist_ok=True)
    zp.write_text(json.dumps(zones_data, indent=2), encoding="utf-8")
    return {
        "cameras_processed": len(by_cam),
        "cameras_updated": generated_cameras,
        "zones_path": str(zp),
        "roi_masks_dir": str(mask_root),
    }


def generate_qa_contact_sheets(
    manifest_records: Sequence[Dict[str, Any]],
    boxes_by_sample: Dict[str, List[YoloBox]],
    stage2_crops_dir: str | Path = "data/stage2_crops",
    output_dir: str | Path = "logs/qa_previews",
    max_tiles: int = 12,
) -> Dict[str, str]:
    """Render visual Tier 1 6-class box grid and Tier 3 Stage 2 crop grid for inspection."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    # 1. Tier 1 Sample Grid (prioritize accident frames + normal frames)
    pos_recs = [r for r in manifest_records if r.get("accident_class") != "0_normal_traffic"]
    neg_recs = [r for r in manifest_records if r.get("accident_class") == "0_normal_traffic"]
    picked = pos_recs[: max_tiles // 2 + 2] + neg_recs[: max_tiles // 2]
    picked = picked[:max_tiles]

    tile_w, tile_h = 320, 200
    cols = 4
    if picked:
        rows = max(1, int(np.ceil(len(picked) / cols)))
        canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
        for idx, rec in enumerate(picked):
            img = cv2.imread(str(rec.get("image_path", "")))
            if img is None:
                continue
            ih, iw = img.shape[:2]
            vis = img.copy()
            for b in boxes_by_sample.get(str(rec["sample_id"]), []):
                x1, y1, x2, y2 = (int(round(v)) for v in b.to_xyxy(iw, ih))
                col = TIER1_COLORS.get(b.class_id, (200, 200, 200))
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                cname = STAGE1_6CLASS_NAMES.get(b.class_id, str(b.class_id))
                cv2.putText(
                    vis, cname, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1
                )
            tile = cv2.resize(vis, (tile_w, tile_h))
            cv2.putText(
                tile,
                f"{rec.get('accident_class')} | {rec.get('lighting_weather', '')}",
                (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            r_idx, c_idx = divmod(idx, cols)
            canvas[r_idx * tile_h : (r_idx + 1) * tile_h, c_idx * tile_w : (c_idx + 1) * tile_w] = tile
        t1_path = out / "tier1_labeled_samples.jpg"
        cv2.imwrite(str(t1_path), canvas)
        saved["tier1_grid"] = str(t1_path)

    # 2. Tier 3 Stage 2 Crop Grid (3 crops per class across 5 classes)
    crops_root = Path(stage2_crops_dir)
    if crops_root.exists():
        crop_size = 160
        grid_rows = len(STAGE2_CLASS_NAMES)
        grid_cols = 4
        crop_canvas = np.full((grid_rows * crop_size, grid_cols * crop_size, 3), 24, dtype=np.uint8)
        any_crop = False
        for r_idx, cls_name in enumerate(STAGE2_CLASS_NAMES):
            found = sorted((crops_root / "train" / cls_name).glob("*.jpg"))
            if not found:
                found = sorted((crops_root / "val" / cls_name).glob("*.jpg"))
            for c_idx, cp in enumerate(found[:grid_cols]):
                c_img = cv2.imread(str(cp))
                if c_img is None:
                    continue
                any_crop = True
                tile = cv2.resize(c_img, (crop_size, crop_size))
                cv2.putText(
                    tile,
                    cls_name[:16],
                    (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (0, 255, 255),
                    1,
                )
                crop_canvas[
                    r_idx * crop_size : (r_idx + 1) * crop_size,
                    c_idx * crop_size : (c_idx + 1) * crop_size,
                ] = tile
        if any_crop:
            t3_path = out / "tier3_stage2_crops_grid.jpg"
            cv2.imwrite(str(t3_path), crop_canvas)
            saved["tier3_crops_grid"] = str(t3_path)

    return saved
