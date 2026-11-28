"""Per-camera ROI polygon loader and spatiotemporal accident rule verification
(1_rear_end, 2_curve_runoff, 3_left_turn_merge, 4_red_light_crash).

Reference: Technical Specification Section 4 (Tier 2) & Section 6 (Step 4)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.cleaning.label_validator import compute_iou_xyxy
from src.common.constants import (
    ACCIDENT_IMPACT_CLASS_ID_6CLS,
    TRAFFIC_LIGHT_GREEN_ID,
    TRAFFIC_LIGHT_RED_ID,
)
from src.inference.tracker import Detection, TrackedObject

logger = logging.getLogger("cctv.rules")


@dataclass
class CameraZoneConfig:
    """Static ROI geometry and calibration metadata for a single CCTV camera."""

    camera_id: str
    curve_boundary_zone: Optional[np.ndarray] = None
    left_turn_merge_zone: Optional[np.ndarray] = None
    intersection_conflict_zone: Optional[np.ndarray] = None
    traffic_light_roi: Optional[np.ndarray] = None
    roi_mask_path: Optional[str] = None
    homography_matrix: Optional[np.ndarray] = None
    boundary_margin_px: float = 0.0
    fps_nominal: float = 10.0


def _to_polygon(pts: Optional[Sequence[Sequence[float]]]) -> Optional[np.ndarray]:
    if not pts or len(pts) < 3:
        return None
    return np.asarray(pts, dtype=np.float32).reshape((-1, 1, 2))


def angle_diff_deg(a_deg: float, b_deg: float) -> float:
    """Smallest angular difference in degrees in [0, 180]."""
    diff = abs(float(a_deg) - float(b_deg)) % 360.0
    return 360.0 - diff if diff > 180.0 else diff


class ZoneManager:
    """Loads configs/zones.json and evaluates polygon containment & overlap."""

    def __init__(self, zones_path: str | Path = "configs/zones.json") -> None:
        self.zones_path = Path(zones_path)
        self.cameras: Dict[str, CameraZoneConfig] = {}
        self._warned_unknown: set[str] = set()
        if self.zones_path.exists():
            try:
                raw = json.loads(self.zones_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid zones file {self.zones_path}: {exc}") from exc
            cam_map = raw.get("cameras", raw)
            for cam_id, cfg in cam_map.items():
                if not isinstance(cfg, dict):
                    continue
                h_raw = cfg.get("homography_matrix")
                homography = None
                if h_raw is not None:
                    homography = np.asarray(h_raw, dtype=np.float64)
                    if homography.shape != (3, 3) or not np.all(np.isfinite(homography)):
                        raise ValueError(
                            f"Camera {cam_id!r}: homography_matrix must be a finite 3x3 matrix"
                        )
                self.cameras[cam_id] = CameraZoneConfig(
                    camera_id=cam_id,
                    curve_boundary_zone=_to_polygon(cfg.get("Curve_Boundary_Zone")),
                    left_turn_merge_zone=_to_polygon(cfg.get("Left_Turn_Merge_Zone")),
                    intersection_conflict_zone=_to_polygon(
                        cfg.get("Intersection_Conflict_Zone")
                    ),
                    traffic_light_roi=_to_polygon(cfg.get("traffic_light_roi")),
                    roi_mask_path=cfg.get("roi_mask_path"),
                    homography_matrix=homography,
                    boundary_margin_px=float(cfg.get("boundary_margin_px", 0.0)),
                    fps_nominal=float(cfg.get("fps_nominal", 10.0)),
                )

    def get_camera(self, camera_id: str) -> CameraZoneConfig:
        if camera_id in self.cameras:
            return self.cameras[camera_id]
        if camera_id not in self._warned_unknown:
            self._warned_unknown.add(camera_id)
            logger.warning(
                "Camera %r is not in %s; using the default zone geometry, which may be wrong "
                "for this viewpoint (zone-based rules can mis-fire)",
                camera_id, self.zones_path,
            )
        if "thai_cross_domain_default" in self.cameras:
            return self.cameras["thai_cross_domain_default"]
        return CameraZoneConfig(camera_id=camera_id)

    def get_zone_polygon(self, camera_id: str, zone_name: str) -> Optional[np.ndarray]:
        cam = self.get_camera(camera_id)
        mapping = {
            "Curve_Boundary_Zone": cam.curve_boundary_zone,
            "Left_Turn_Merge_Zone": cam.left_turn_merge_zone,
            "Intersection_Conflict_Zone": cam.intersection_conflict_zone,
            "traffic_light_roi": cam.traffic_light_roi,
        }
        return mapping.get(zone_name)

    @staticmethod
    def point_in_polygon(
        point_xy: Tuple[float, float],
        polygon: Optional[np.ndarray],
        margin_px: float = 0.0,
    ) -> bool:
        """Return True if point is inside polygon (or within -margin_px outside)."""
        if polygon is None:
            return False
        dist = float(cv2.pointPolygonTest(polygon, (float(point_xy[0]), float(point_xy[1])), True))
        return dist >= -abs(margin_px)

    @classmethod
    def bbox_intersects_polygon(
        cls,
        bbox_xyxy: Sequence[float],
        polygon: Optional[np.ndarray],
        margin_px: float = 0.0,
    ) -> bool:
        """Return True if bbox centroid, any corner, or any polygon vertex overlaps."""
        if polygon is None:
            return False
        x1, y1, x2, y2 = (float(v) for v in bbox_xyxy[:4])
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        for pt in ((cx, cy), (x1, y1), (x2, y1), (x2, y2), (x1, y2)):
            if cls.point_in_polygon(pt, polygon, margin_px=margin_px):
                return True
        for vertex in polygon.reshape((-1, 2)):
            vx, vy = float(vertex[0]), float(vertex[1])
            if x1 <= vx <= x2 and y1 <= vy <= y2:
                return True
        return False


class TrafficLightStateSmoother:
    """Sliding-window majority vote + yellow-to-red clearance grace window."""

    def __init__(self, window_size: int = 5, grace_seconds: float = 1.5) -> None:
        self.window_size = int(window_size)
        self.grace_seconds = float(grace_seconds)
        self._history: Dict[str, List[Tuple[float, str]]] = {}
        self._last_red_ts: Dict[str, float] = {}

    def update(
        self,
        camera_id: str,
        timestamp_sec: float,
        detections: Sequence[Detection],
        zone_manager: Optional[ZoneManager] = None,
    ) -> str:
        """Update smoothed signal state ('red' | 'green' | 'unknown') for camera_id."""
        tl_roi = (
            zone_manager.get_zone_polygon(camera_id, "traffic_light_roi")
            if zone_manager is not None
            else None
        )
        red_conf = 0.0
        green_conf = 0.0

        for det in detections:
            if det.class_id not in (TRAFFIC_LIGHT_RED_ID, TRAFFIC_LIGHT_GREEN_ID):
                continue
            if tl_roi is not None and not ZoneManager.bbox_intersects_polygon(
                det.bbox_xyxy, tl_roi
            ):
                continue
            if det.class_id == TRAFFIC_LIGHT_RED_ID:
                red_conf = max(red_conf, det.confidence)
            else:
                green_conf = max(green_conf, det.confidence)

        if red_conf > green_conf and red_conf > 0.0:
            obs = "red"
            self._last_red_ts[camera_id] = float(timestamp_sec)
        elif green_conf > 0.0:
            obs = "green"
        else:
            obs = "unknown"

        hist = self._history.setdefault(camera_id, [])
        # evaluate_all() is re-run per candidate within one frame; a repeated timestamp must
        # REPLACE the entry, otherwise one frame casts several votes and skews the majority.
        if hist and hist[-1][0] == float(timestamp_sec):
            hist[-1] = (float(timestamp_sec), obs)
        else:
            hist.append((float(timestamp_sec), obs))
        if len(hist) > self.window_size:
            hist.pop(0)

        red_votes = sum(1 for _, s in hist if s == "red")
        green_votes = sum(1 for _, s in hist if s == "green")
        if red_votes > 0 and red_votes >= green_votes:
            return "red"
        if green_votes > red_votes:
            return "green"
        last_red = self._last_red_ts.get(camera_id)
        if last_red is not None and (float(timestamp_sec) - last_red) <= self.grace_seconds:
            return "red"
        return "unknown"


@dataclass
class CandidateEvent:
    """Candidate accident region generated by Stage 1 detections / ROI rules."""

    candidate_type: str  # 1_rear_end | 2_curve_runoff | 3_left_turn_merge | 4_red_light_crash | generic_impact
    bbox_xyxy: Tuple[float, float, float, float]
    track_ids: List[int] = field(default_factory=list)
    rule_evidence: Dict[str, Any] = field(default_factory=dict)


def _union_boxes(
    box_a: Sequence[float], box_b: Sequence[float]
) -> Tuple[float, float, float, float]:
    return (
        min(float(box_a[0]), float(box_b[0])),
        min(float(box_a[1]), float(box_b[1])),
        max(float(box_a[2]), float(box_b[2])),
        max(float(box_a[3]), float(box_b[3])),
    )


class AccidentRuleEvaluator:
    """Evaluates all four PDF spatiotemporal rules with Bangkok traffic safeguards."""

    def __init__(
        self,
        zone_manager: ZoneManager,
        light_smoother: Optional[TrafficLightStateSmoother] = None,
        rear_end_max_angle_diff_deg: float = 25.0,
        rear_end_min_iou: float = 0.15,
        rear_end_velocity_drop_ratio: float = 0.55,
        min_pre_impact_speed_norm: float = 0.08,
        rollover_aspect_ratio_jump: float = 1.60,
        merge_min_iou: float = 0.10,
        red_light_cross_angle_min_deg: float = 65.0,
        red_light_cross_angle_max_deg: float = 115.0,
    ) -> None:
        self.zone_manager = zone_manager
        self.light_smoother = light_smoother or TrafficLightStateSmoother()
        self.rear_end_max_angle_diff_deg = rear_end_max_angle_diff_deg
        self.rear_end_min_iou = rear_end_min_iou
        self.rear_end_velocity_drop_ratio = rear_end_velocity_drop_ratio
        self.min_pre_impact_speed_norm = min_pre_impact_speed_norm
        self.rollover_aspect_ratio_jump = rollover_aspect_ratio_jump
        self.merge_min_iou = merge_min_iou
        self.red_light_cross_angle_min_deg = red_light_cross_angle_min_deg
        self.red_light_cross_angle_max_deg = red_light_cross_angle_max_deg

    def evaluate_rear_end(
        self, tracks: Sequence[TrackedObject]
    ) -> List[CandidateEvent]:
        """Rule 1 (1_rear_end): same direction (<25 deg), IoU > 0.15, sudden velocity drop + congestion guard."""
        vehicles = [t for t in tracks if t.is_vehicle]
        events: List[CandidateEvent] = []
        for i in range(len(vehicles)):
            for j in range(i + 1, len(vehicles)):
                ta, tb = vehicles[i], vehicles[j]
                iou = compute_iou_xyxy(ta.bbox_xyxy, tb.bbox_xyxy)
                if iou <= self.rear_end_min_iou:
                    continue
                if ta.speed_px_s < 1e-3 and len(ta.speed_norm_history) < 2:
                    continue
                ang_diff = angle_diff_deg(ta.angle_deg, tb.angle_deg)
                if ang_diff >= self.rear_end_max_angle_diff_deg:
                    continue

                # Check sudden normalized velocity drop on either vehicle after pre-impact motion
                drop_detected = False
                best_drop = 0.0
                for tr in (ta, tb):
                    if len(tr.speed_norm_history) < 2:
                        continue
                    peak_speed = max(tr.speed_norm_history[:-1])
                    if peak_speed < self.min_pre_impact_speed_norm:
                        continue
                    curr_speed = tr.speed_norm_history[-1]
                    drop_ratio = (peak_speed - curr_speed) / max(peak_speed, 1e-6)
                    if drop_ratio >= self.rear_end_velocity_drop_ratio:
                        drop_detected = True
                        best_drop = max(best_drop, drop_ratio)

                if drop_detected:
                    events.append(
                        CandidateEvent(
                            candidate_type="1_rear_end",
                            bbox_xyxy=_union_boxes(ta.bbox_xyxy, tb.bbox_xyxy),
                            track_ids=[ta.track_id, tb.track_id],
                            rule_evidence={
                                "iou": round(iou, 4),
                                "angle_diff_deg": round(ang_diff, 2),
                                "velocity_drop_ratio": round(best_drop, 4),
                            },
                        )
                    )
        return events

    def evaluate_curve_runoff(
        self,
        tracks: Sequence[TrackedObject],
        camera_id: str,
    ) -> List[CandidateEvent]:
        """Rule 2 (2_curve_runoff): centroid exits Curve_Boundary_Zone or sudden rollover/motorcycle-fall distortion."""
        cam = self.zone_manager.get_camera(camera_id)
        poly = cam.curve_boundary_zone
        margin = cam.boundary_margin_px
        events: List[CandidateEvent] = []

        for tr in tracks:
            if not tr.is_vehicle:
                continue
            exited_curve = False
            if poly is not None:
                in_zone_now = ZoneManager.point_in_polygon(
                    tr.centroid, poly, margin_px=margin
                )
                was_in_history = any(
                    ZoneManager.point_in_polygon((cx, cy), poly, margin_px=margin)
                    for cx, cy, _ in tr.centroid_history[:-1]
                )
                was_in_zone = tr.zone_history.get("Curve_Boundary_Zone", False) or was_in_history
                if was_in_zone and not in_zone_now:
                    exited_curve = True
                tr.zone_history["Curve_Boundary_Zone"] = (
                    was_in_zone or in_zone_now
                )

            rollover_detected = False
            aspect_jump = 1.0
            if len(tr.aspect_ratio_history) >= 2:
                baseline_ar = float(np.median(tr.aspect_ratio_history[:-1]))
                curr_ar = tr.aspect_ratio_history[-1]
                aspect_jump = max(
                    curr_ar / max(baseline_ar, 1e-4),
                    baseline_ar / max(curr_ar, 1e-4),
                )
                # Standard vehicle rollover OR motorcycle (class 1) tipping horizontal
                if aspect_jump >= self.rollover_aspect_ratio_jump:
                    rollover_detected = True
                elif tr.class_id == 1 and baseline_ar <= 0.95 and curr_ar >= 1.35:
                    rollover_detected = True

            if exited_curve or rollover_detected:
                events.append(
                    CandidateEvent(
                        candidate_type="2_curve_runoff",
                        bbox_xyxy=tr.bbox_xyxy,
                        track_ids=[tr.track_id],
                        rule_evidence={
                            "exited_curve_zone": exited_curve,
                            "rollover_or_fall_distortion": rollover_detected,
                            "aspect_ratio_jump": round(aspect_jump, 3),
                        },
                    )
                )
        return events

    def evaluate_left_turn_merge(
        self,
        tracks: Sequence[TrackedObject],
        impact_detections: Sequence[Detection],
        camera_id: str,
    ) -> List[CandidateEvent]:
        """Rule 3 (3_left_turn_merge): accident_impact box or two-vehicle overlap inside Left_Turn_Merge_Zone."""
        cam = self.zone_manager.get_camera(camera_id)
        poly = cam.left_turn_merge_zone
        if poly is None:
            return []
        margin = cam.boundary_margin_px
        events: List[CandidateEvent] = []

        for imp in impact_detections:
            if ZoneManager.bbox_intersects_polygon(imp.bbox_xyxy, poly, margin_px=margin):
                events.append(
                    CandidateEvent(
                        candidate_type="3_left_turn_merge",
                        bbox_xyxy=imp.bbox_xyxy,
                        track_ids=[],
                        rule_evidence={"trigger": "accident_impact_in_left_turn_merge_zone"},
                    )
                )

        vehicles = [t for t in tracks if t.is_vehicle]
        for i in range(len(vehicles)):
            for j in range(i + 1, len(vehicles)):
                ta, tb = vehicles[i], vehicles[j]
                iou = compute_iou_xyxy(ta.bbox_xyxy, tb.bbox_xyxy)
                if iou <= self.merge_min_iou:
                    continue
                union_box = _union_boxes(ta.bbox_xyxy, tb.bbox_xyxy)
                if ZoneManager.bbox_intersects_polygon(union_box, poly, margin_px=margin):
                    events.append(
                        CandidateEvent(
                            candidate_type="3_left_turn_merge",
                            bbox_xyxy=union_box,
                            track_ids=[ta.track_id, tb.track_id],
                            rule_evidence={
                                "trigger": "two_vehicle_overlap_in_left_turn_merge_zone",
                                "iou": round(iou, 4),
                            },
                        )
                    )
        return events

    def evaluate_red_light_crash(
        self,
        tracks: Sequence[TrackedObject],
        impact_detections: Sequence[Detection],
        all_detections: Sequence[Detection],
        timestamp_sec: float,
        camera_id: str,
    ) -> List[CandidateEvent]:
        """Rule 4 (4_red_light_crash): traffic_light_red (or ~90 deg streams inside Intersection_Conflict_Zone) + impact."""
        cam = self.zone_manager.get_camera(camera_id)
        poly = cam.intersection_conflict_zone
        margin = cam.boundary_margin_px
        light_state = self.light_smoother.update(
            camera_id, timestamp_sec, all_detections, zone_manager=self.zone_manager
        )
        red_active = light_state == "red"

        events: List[CandidateEvent] = []
        vehicles = [t for t in tracks if t.is_vehicle]

        # Check intersecting (~90 degree) vehicle pairs inside Intersection_Conflict_Zone
        for i in range(len(vehicles)):
            for j in range(i + 1, len(vehicles)):
                ta, tb = vehicles[i], vehicles[j]
                iou = compute_iou_xyxy(ta.bbox_xyxy, tb.bbox_xyxy)
                if iou <= self.merge_min_iou:
                    continue
                union_box = _union_boxes(ta.bbox_xyxy, tb.bbox_xyxy)
                in_intersection = (
                    ZoneManager.bbox_intersects_polygon(union_box, poly, margin_px=margin)
                    if poly is not None
                    else False
                )
                ang_diff = angle_diff_deg(ta.angle_deg, tb.angle_deg)
                is_perpendicular = (
                    self.red_light_cross_angle_min_deg
                    <= ang_diff
                    <= self.red_light_cross_angle_max_deg
                )
                if (red_active and (in_intersection or poly is None)) or (
                    in_intersection and is_perpendicular
                ):
                    events.append(
                        CandidateEvent(
                            candidate_type="4_red_light_crash",
                            bbox_xyxy=union_box,
                            track_ids=[ta.track_id, tb.track_id],
                            rule_evidence={
                                "traffic_light_state": light_state,
                                "in_intersection_zone": in_intersection,
                                "angle_diff_deg": round(ang_diff, 2),
                                "iou": round(iou, 4),
                            },
                        )
                    )

        # Also check explicit Stage 1 accident_impact boxes during red signal
        for imp in impact_detections:
            in_intersection = (
                ZoneManager.bbox_intersects_polygon(imp.bbox_xyxy, poly, margin_px=margin)
                if poly is not None
                else True
            )
            if red_active and in_intersection:
                events.append(
                    CandidateEvent(
                        candidate_type="4_red_light_crash",
                        bbox_xyxy=imp.bbox_xyxy,
                        track_ids=[],
                        rule_evidence={
                            "traffic_light_state": light_state,
                            "in_intersection_zone": in_intersection,
                            "trigger": "accident_impact_under_red_light",
                        },
                    )
                )

        return events

    def evaluate_all(
        self,
        tracks: Sequence[TrackedObject],
        all_detections: Sequence[Detection],
        timestamp_sec: float,
        camera_id: str,
        single_cls_mode: bool = False,
    ) -> List[CandidateEvent]:
        """Evaluate all four spatiotemporal rules and collect Stage 2 verification candidates."""
        impact_cls = 0 if single_cls_mode else ACCIDENT_IMPACT_CLASS_ID_6CLS
        impact_dets = [d for d in all_detections if d.class_id == impact_cls]

        candidates: List[CandidateEvent] = []
        candidates.extend(self.evaluate_rear_end(tracks))
        candidates.extend(self.evaluate_curve_runoff(tracks, camera_id))
        candidates.extend(self.evaluate_left_turn_merge(tracks, impact_dets, camera_id))
        candidates.extend(
            self.evaluate_red_light_crash(
                tracks, impact_dets, all_detections, timestamp_sec, camera_id
            )
        )

        # For standalone Stage 1 impact boxes when single_cls=True or no rule overlapped yet.
        # Use a higher 0.60 merge threshold so adjacent simultaneous crashes (e.g. pile-ups)
        # remain distinct multi-accident candidates instead of collapsing into one box.
        for imp in impact_dets:
            already_covered = any(
                compute_iou_xyxy(imp.bbox_xyxy, c.bbox_xyxy) > 0.60 for c in candidates
            )
            if not already_covered:
                candidates.append(
                    CandidateEvent(
                        candidate_type="generic_impact",
                        bbox_xyxy=imp.bbox_xyxy,
                        track_ids=[],
                        rule_evidence={"trigger": "stage1_accident_impact"},
                    )
                )
        return candidates

    def check_rule_satisfaction(
        self,
        predicted_class: str,
        candidate: CandidateEvent,
        tracks: Sequence[TrackedObject],
        all_detections: Sequence[Detection],
        timestamp_sec: float,
        camera_id: str,
        single_cls_mode: bool = False,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Verify whether the corresponding spatiotemporal rule holds for Stage 2's predicted class."""
        if candidate.candidate_type == predicted_class:
            return True, candidate.rule_evidence

        # Re-evaluate targeted rule against candidate bbox
        all_rule_hits = self.evaluate_all(
            tracks=tracks,
            all_detections=all_detections,
            timestamp_sec=timestamp_sec,
            camera_id=camera_id,
            single_cls_mode=single_cls_mode,
        )
        for ev in all_rule_hits:
            if ev.candidate_type == predicted_class and compute_iou_xyxy(
                ev.bbox_xyxy, candidate.bbox_xyxy
            ) > 0.20:
                return True, ev.rule_evidence

        # In single_cls=True mode (only accident_impact boxes, no vehicle tracks), allow zone checks
        if single_cls_mode:
            cam = self.zone_manager.get_camera(camera_id)
            if predicted_class == "3_left_turn_merge" and ZoneManager.bbox_intersects_polygon(
                candidate.bbox_xyxy, cam.left_turn_merge_zone, margin_px=cam.boundary_margin_px
            ):
                return True, {"trigger": "single_cls_impact_in_left_turn_merge_zone"}
            if predicted_class == "4_red_light_crash" and ZoneManager.bbox_intersects_polygon(
                candidate.bbox_xyxy,
                cam.intersection_conflict_zone,
                margin_px=cam.boundary_margin_px,
            ):
                return True, {"trigger": "single_cls_impact_in_intersection_zone"}
            if predicted_class in ("1_rear_end", "2_curve_runoff"):
                return True, {"trigger": "single_cls_impact_verified"}

        return False, {}
