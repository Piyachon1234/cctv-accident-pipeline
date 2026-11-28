"""Automated Three-Tier Labeling: pretrained YOLO26m detection (classes 0-4) +
HSV traffic-light state classification + GT 5: accident_impact fusion +
deterministic Stage 2 subtype heuristic assignment for human-review queuing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.cleaning.label_validator import YoloBox, compute_iou_xyxy
from src.common.constants import (
    ACCIDENT_CLASSES,
    ACCIDENT_IMPACT_CLASS_ID_6CLS,
    NORMAL_CLASS_NAME,
    TRAFFIC_LIGHT_GREEN_ID,
    TRAFFIC_LIGHT_RED_ID,
    VEHICLE_CLASS_IDS,
    select_device,
)
from src.inference.roi_rules import CameraZoneConfig, ZoneManager

# COCO class ID -> Tier 1 Dataset A class ID
COCO_TO_TIER1_VEHICLE: Dict[int, int] = {
    2: 0,  # car -> 0: car
    3: 1,  # motorcycle -> 1: motorcycle
    5: 2,  # bus -> 2: heavy_vehicle
    7: 2,  # truck -> 2: heavy_vehicle
}
COCO_TRAFFIC_LIGHT_ID = 9


def classify_traffic_light_hsv(crop_bgr: np.ndarray) -> Optional[int]:
    """Classify cropped traffic light into 3: traffic_light_red or 4: traffic_light_green (green/yellow).

    Returns None when the crop is too small, unlit, or color-ambiguous.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    h, w = crop_bgr.shape[:2]
    if h < 6 or w < 4:
        return None

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    red_mask = ((hue <= 12) | (hue >= 165)) & (sat >= 75) & (val >= 90)
    # Tier 1 spec groups green and yellow under 4: traffic_light_green
    green_yellow_mask = (hue >= 18) & (hue <= 98) & (sat >= 65) & (val >= 90)

    red_cnt = int(np.sum(red_mask))
    gy_cnt = int(np.sum(green_yellow_mask))
    min_active = max(4, int(0.02 * h * w))

    if max(red_cnt, gy_cnt) < min_active:
        return None
    if red_cnt >= 1.5 * gy_cnt:
        return TRAFFIC_LIGHT_RED_ID
    if gy_cnt >= 1.5 * red_cnt:
        return TRAFFIC_LIGHT_GREEN_ID
    return None


def _xyxy_to_yolo(
    xyxy: Sequence[float], cls_id: int, img_w: int, img_h: int
) -> Optional[YoloBox]:
    x1 = max(0.0, min(float(img_w), float(xyxy[0])))
    y1 = max(0.0, min(float(img_h), float(xyxy[1])))
    x2 = max(0.0, min(float(img_w), float(xyxy[2])))
    y2 = max(0.0, min(float(img_h), float(xyxy[3])))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1.0 or bh <= 1.0:
        return None
    return YoloBox(
        class_id=int(cls_id),
        x_center=max(0.0, min(1.0, (x1 + bw / 2.0) / img_w)),
        y_center=max(0.0, min(1.0, (y1 + bh / 2.0) / img_h)),
        width=max(0.0, min(1.0, bw / img_w)),
        height=max(0.0, min(1.0, bh / img_h)),
    )


def infer_overlap_impact_boxes(
    boxes: Sequence[YoloBox],
    img_w: int,
    img_h: int,
    min_iou: float = 0.12,
    max_clusters: int = 5,
) -> List[YoloBox]:
    """For positive crash frames lacking GT boxes, propose all disjoint collision clusters.

    Builds an overlap graph among vehicles (IoU >= min_iou), finds connected
    components so simultaneous accidents in different lanes remain separate boxes,
    and returns union boxes ranked by peak pairwise IoU.
    """
    veh = [b for b in boxes if b.class_id in VEHICLE_CLASS_IDS]
    n = len(veh)
    if n < 2:
        return []

    xyxys = [v.to_xyxy(img_w, img_h) for v in veh]
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            iou = compute_iou_xyxy(xyxys[i], xyxys[j])
            if iou >= min_iou:
                adj[i].append((j, iou))
                adj[j].append((i, iou))

    visited = [False] * n
    clusters: List[Tuple[float, Tuple[float, float, float, float]]] = []
    for i in range(n):
        if visited[i] or not adj[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: List[int] = []
        peak_iou = 0.0
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb, iou_val in adj[cur]:
                if iou_val > peak_iou:
                    peak_iou = iou_val
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        if len(comp) >= 2:
            union = (
                min(xyxys[idx][0] for idx in comp),
                min(xyxys[idx][1] for idx in comp),
                max(xyxys[idx][2] for idx in comp),
                max(xyxys[idx][3] for idx in comp),
            )
            clusters.append((peak_iou, union))

    clusters.sort(key=lambda item: item[0], reverse=True)
    out: List[YoloBox] = []
    for _, union in clusters[: max(1, int(max_clusters))]:
        yb = _xyxy_to_yolo(union, ACCIDENT_IMPACT_CLASS_ID_6CLS, img_w, img_h)
        if yb is not None:
            out.append(yb)
    return out


def infer_overlap_impact_box(
    boxes: Sequence[YoloBox],
    img_w: int,
    img_h: int,
    min_iou: float = 0.12,
) -> Optional[YoloBox]:
    """For positive crash frames lacking a GT box, propose the strongest impact box."""
    clusters = infer_overlap_impact_boxes(
        boxes, img_w=img_w, img_h=img_h, min_iou=min_iou, max_clusters=1
    )
    return clusters[0] if clusters else None


class Yolo26AutoLabeler:
    """Runs pretrained YOLO26m + HSV light classifier and fuses with GT accident boxes."""

    def __init__(
        self,
        weights_path: str | Path = "weights/yolo26m.pt",
        conf: float = 0.25,
        imgsz: int = 640,
        device: Optional[str] = None,
        min_box_area_px: float = 64.0,
        custom_predict_fn: Optional[
            Callable[[np.ndarray], List[Tuple[int, float, Tuple[float, float, float, float]]]]
        ] = None,
    ) -> None:
        self.weights_path = str(weights_path)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = select_device(device)
        self.min_box_area_px = float(min_box_area_px)
        self.custom_predict_fn = custom_predict_fn
        self._model = None

    def _ensure_model(self) -> Any:
        if self._model is None and self.custom_predict_fn is None:
            from ultralytics import YOLO

            self._model = YOLO(self.weights_path)
        return self._model

    def predict_raw_coco(
        self, frame_bgr: np.ndarray
    ) -> List[Tuple[int, float, Tuple[float, float, float, float]]]:
        """Return [(coco_cls_id, conf, (x1, y1, x2, y2)), ...]."""
        if self.custom_predict_fn is not None:
            return self.custom_predict_fn(frame_bgr)

        model = self._ensure_model()
        results = model.predict(
            frame_bgr,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        out: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_np = boxes.xyxy.cpu().numpy()
            conf_np = boxes.conf.cpu().numpy()
            cls_np = boxes.cls.cpu().numpy().astype(int)
            for box, cf, cid in zip(xyxy_np, conf_np, cls_np):
                out.append(
                    (
                        int(cid),
                        float(cf),
                        (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    )
                )
        return out

    def label_frame(
        self,
        frame_bgr: np.ndarray,
        existing_gt_boxes: Optional[Sequence[YoloBox]] = None,
        is_positive_crash_frame: bool = False,
    ) -> Tuple[List[YoloBox], Dict[str, Any]]:
        """Auto-label classes 0-4, preserve/fuse GT class 5: accident_impact, and clean boxes."""
        img_h, img_w = frame_bgr.shape[:2]
        raw_preds = self.predict_raw_coco(frame_bgr)

        auto_boxes: List[YoloBox] = []
        for coco_cls, _, xyxy in raw_preds:
            tier1_cls: Optional[int] = None
            if coco_cls in COCO_TO_TIER1_VEHICLE:
                tier1_cls = COCO_TO_TIER1_VEHICLE[coco_cls]
            elif coco_cls == COCO_TRAFFIC_LIGHT_ID:
                x1 = max(0, int(round(xyxy[0])))
                y1 = max(0, int(round(xyxy[1])))
                x2 = min(img_w, int(round(xyxy[2])))
                y2 = min(img_h, int(round(xyxy[3])))
                if x2 > x1 and y2 > y1:
                    tier1_cls = classify_traffic_light_hsv(frame_bgr[y1:y2, x1:x2])

            if tier1_cls is None:
                continue
            yb = _xyxy_to_yolo(xyxy, tier1_cls, img_w, img_h)
            if yb is not None and yb.pixel_area(img_w, img_h) >= self.min_box_area_px:
                auto_boxes.append(yb)

        gt_list = list(existing_gt_boxes or [])
        fused: List[YoloBox] = []

        # Always retain ground-truth boxes first (especially 5: accident_impact)
        for gb in gt_list:
            if gb.pixel_area(img_w, img_h) >= self.min_box_area_px:
                fused.append(gb)

        # Merge non-duplicate auto-labeled 0-4 boxes
        for ab in auto_boxes:
            ab_xyxy = ab.to_xyxy(img_w, img_h)
            overlaps_gt = any(
                existing.class_id == ab.class_id
                and compute_iou_xyxy(ab_xyxy, existing.to_xyxy(img_w, img_h)) > 0.50
                for existing in fused
            )
            if not overlaps_gt:
                fused.append(ab)

        # Deduplicate near-identical same-class boxes (> 0.95 IoU)
        deduped: List[YoloBox] = []
        for box in fused:
            b_xyxy = box.to_xyxy(img_w, img_h)
            is_dup = any(
                ex.class_id == box.class_id
                and compute_iou_xyxy(b_xyxy, ex.to_xyxy(img_w, img_h)) > 0.95
                for ex in deduped
            )
            if not is_dup:
                deduped.append(box)

        has_gt_impact = any(b.class_id == ACCIDENT_IMPACT_CLASS_ID_6CLS for b in gt_list)
        impact_source = "gt_box" if has_gt_impact else "none"
        if is_positive_crash_frame and not has_gt_impact:
            cand_impacts = infer_overlap_impact_boxes(deduped, img_w, img_h)
            if cand_impacts:
                deduped.extend(cand_impacts)
                impact_source = "auto_overlap_candidate"

        return deduped, {
            "auto_objects_added": len(auto_boxes),
            "gt_boxes_preserved": len(gt_list),
            "final_box_count": len(deduped),
            "impact_label_source": impact_source,
        }


def assign_stage2_accident_subtype(
    record: Dict[str, Any],
    boxes: Sequence[YoloBox],
    zone_cfg: Optional[CameraZoneConfig],
    img_w: int,
    img_h: int,
) -> Tuple[str, str]:
    """Assign 5-class Stage 2 label prioritizing GT metadata over geometric heuristics."""
    cur_cls = str(record.get("accident_class", NORMAL_CLASS_NAME))
    cur_src = str(record.get("subtype_label_source", ""))

    if cur_src == "gt_metadata" and cur_cls in ACCIDENT_CLASSES:
        return cur_cls, "gt_metadata"

    impacts = [b for b in boxes if b.class_id == ACCIDENT_IMPACT_CLASS_ID_6CLS]
    vehicles = [b for b in boxes if b.class_id in VEHICLE_CLASS_IDS]
    red_lights = [b for b in boxes if b.class_id == TRAFFIC_LIGHT_RED_ID]

    has_positive_signal = bool(impacts)
    if not has_positive_signal:
        neg_src = (
            cur_src
            if cur_src == "gt_negative"
            else ("gt_negative" if cur_cls == NORMAL_CLASS_NAME else "auto_no_impact_box_negative")
        )
        return NORMAL_CLASS_NAME, neg_src

    # Choose primary impact box or union of vehicles
    if impacts:
        imp_xyxy = impacts[0].to_xyxy(img_w, img_h)
        imp_cx = impacts[0].x_center
        imp_aspect = (impacts[0].width * img_w) / max(1.0, impacts[0].height * img_h)
    else:
        imp_xyxy = (0.25 * img_w, 0.25 * img_h, 0.75 * img_w, 0.75 * img_h)
        imp_cx = 0.5
        imp_aspect = 1.0

    # Heuristic 1: Red-light crash ONLY when a traffic light signal is detected
    has_signal_in_frame = any(
        b.class_id in (TRAFFIC_LIGHT_RED_ID, TRAFFIC_LIGHT_GREEN_ID) for b in boxes
    )
    in_intersection = (
        zone_cfg is not None
        and zone_cfg.intersection_conflict_zone is not None
        and ZoneManager.bbox_intersects_polygon(
            imp_xyxy, zone_cfg.intersection_conflict_zone
        )
    )
    if red_lights or (has_signal_in_frame and in_intersection and len(vehicles) >= 2):
        return "4_red_light_crash", "auto_geometric_heuristic"

    # Heuristic 2: Left-turn merge (Thailand left-hand merge corridor)
    in_left_merge = (
        zone_cfg is not None
        and zone_cfg.left_turn_merge_zone is not None
        and ZoneManager.bbox_intersects_polygon(imp_xyxy, zone_cfg.left_turn_merge_zone)
    )
    if in_left_merge or (imp_cx < 0.35 and len(vehicles) >= 2):
        return "3_left_turn_merge", "auto_geometric_heuristic"

    # Heuristic 3: Curve run-off / rollover (outer boundary or extreme distortion or single vehicle)
    extreme_aspect = any(
        ((v.width * img_w) / max(1.0, v.height * img_h) >= 2.2)
        or ((v.height * img_h) / max(1.0, v.width * img_w) >= 2.2)
        for v in vehicles
    ) or (imp_aspect >= 2.4 or imp_aspect <= 0.42)
    exited_curve = (
        zone_cfg is not None
        and zone_cfg.curve_boundary_zone is not None
        and not ZoneManager.bbox_intersects_polygon(
            imp_xyxy, zone_cfg.curve_boundary_zone
        )
    )
    if len(vehicles) <= 1 or imp_cx < 0.22 or imp_cx > 0.78 or extreme_aspect or exited_curve:
        return "2_curve_runoff", "auto_geometric_heuristic"

    # Heuristic 4: Multi-vehicle same-corridor crash -> rear-end
    return "1_rear_end", "auto_geometric_heuristic"
