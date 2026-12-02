"""Multi-object IoU tracker and Thailand LHT geometric ROI accident candidate rules."""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.cleaning.clean_and_split import compute_iou_xyxy
from src.common.config import ACCIDENT_IMPACT_CLASS_ID, STAGE1_CLASS_NAMES, VEHICLE_CLASS_IDS


@dataclass
class Detection:
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str = ""

    def __post_init__(self) -> None:
        if not self.class_name:
            self.class_name = STAGE1_CLASS_NAMES.get(self.class_id, str(self.class_id))


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    last_ts: float
    history: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=20))
    speed_px_s: float = 0.0
    prev_speed_px_s: float = 0.0
    accel_px_s2: float = 0.0
    angle_deg: float = 0.0
    missed_frames: int = 0

    @property
    def is_vehicle(self) -> bool:
        return self.class_id in VEHICLE_CLASS_IDS

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.bbox_xyxy[0] + self.bbox_xyxy[2]) / 2.0, (self.bbox_xyxy[1] + self.bbox_xyxy[3]) / 2.0)


def angle_diff_deg(a: float, b: float) -> float:
    d = abs((float(a) - float(b)) % 360.0)
    return min(d, 360.0 - d)


def _union_boxes(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float, float]:
    return (min(float(a[0]), float(b[0])), min(float(a[1]), float(b[1])), max(float(a[2]), float(b[2])), max(float(a[3]), float(b[3])))


class SimpleIOUTracker:
    """Lightweight greedy IoU multi-object tracker computing speed, deceleration, and heading."""

    def __init__(self, iou_thresh: float = 0.25, max_missed: int = 12) -> None:
        self.iou_thresh = float(iou_thresh)
        self.max_missed = int(max_missed)
        self._next_id = 1
        self._tracks: Dict[int, TrackedObject] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(self, detections: Sequence[Detection], timestamp_sec: float) -> List[TrackedObject]:
        veh_dets = [d for d in detections if d.class_id in VEHICLE_CLASS_IDS]
        matched_t, matched_d = set(), set()

        pairs = []
        for tid, tr in self._tracks.items():
            for di, det in enumerate(veh_dets):
                if det.class_id != tr.class_id:
                    continue
                iou = compute_iou_xyxy(tr.bbox_xyxy, det.bbox_xyxy)
                if iou >= self.iou_thresh:
                    pairs.append((iou, tid, di))
        pairs.sort(key=lambda x: -x[0])

        for _, tid, di in pairs:
            if tid in matched_t or di in matched_d:
                continue
            matched_t.add(tid)
            matched_d.add(di)
            tr, det = self._tracks[tid], veh_dets[di]
            dt = max(1e-3, float(timestamp_sec) - tr.last_ts)
            ox, oy = tr.center
            tr.bbox_xyxy = det.bbox_xyxy
            tr.confidence = det.confidence
            nx, ny = tr.center
            dx, dy = nx - ox, ny - oy
            speed = math.hypot(dx, dy) / dt
            tr.prev_speed_px_s = tr.speed_px_s
            tr.accel_px_s2 = (speed - tr.speed_px_s) / dt
            tr.speed_px_s = speed
            if math.hypot(dx, dy) > 1.5:
                tr.angle_deg = math.degrees(math.atan2(dy, dx)) % 360.0
            tr.last_ts = float(timestamp_sec)
            tr.missed_frames = 0
            tr.history.append((float(timestamp_sec), nx, ny))

        for tid in list(self._tracks):
            if tid not in matched_t:
                self._tracks[tid].missed_frames += 1
                if self._tracks[tid].missed_frames > self.max_missed:
                    del self._tracks[tid]

        for di, det in enumerate(veh_dets):
            if di in matched_d:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = TrackedObject(tid, det.class_id, det.bbox_xyxy, det.confidence, float(timestamp_sec))
            tr.history.append((float(timestamp_sec), *tr.center))
            self._tracks[tid] = tr

        return [t for t in self._tracks.values() if t.missed_frames == 0]


@dataclass
class CameraZones:
    camera_id: str
    road_boundary: Optional[np.ndarray] = None
    left_turn_merge_zone: Optional[np.ndarray] = None
    intersection_conflict_zone: Optional[np.ndarray] = None
    boundary_margin_px: float = 12.0


class ZoneManager:
    """Loads per-camera ROI polygons from configs/zones.json."""

    def __init__(self, zones_path: Optional[str | Path] = "configs/zones.json") -> None:
        self._cameras: Dict[str, CameraZones] = {}
        if zones_path and Path(zones_path).exists():
            raw = json.loads(Path(zones_path).read_text(encoding="utf-8"))
            cams = raw.get("cameras", raw) if isinstance(raw, dict) else {}
            for cid, spec in cams.items():
                if not isinstance(spec, dict):
                    continue
                self._cameras[cid] = CameraZones(
                    camera_id=cid,
                    road_boundary=self._to_poly(spec.get("Road_Boundary_Zone") or spec.get("road_boundary")),
                    left_turn_merge_zone=self._to_poly(spec.get("Left_Turn_Merge_Zone") or spec.get("left_turn_merge_zone")),
                    intersection_conflict_zone=self._to_poly(spec.get("Intersection_Conflict_Zone") or spec.get("intersection_conflict_zone")),
                    boundary_margin_px=float(spec.get("boundary_margin_px", 12.0)),
                )

    @staticmethod
    def _to_poly(pts: Any) -> Optional[np.ndarray]:
        if not pts or len(pts) < 3:
            return None
        return np.asarray(pts, dtype=np.float32).reshape(-1, 2)

    def get_camera(self, camera_id: str) -> CameraZones:
        return self._cameras.get(camera_id, self._cameras.get("default", CameraZones(camera_id)))

    @staticmethod
    def point_in_polygon(pt: Tuple[float, float], poly: Optional[np.ndarray], margin_px: float = 0.0) -> bool:
        if poly is None:
            return False
        return float(cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), True)) >= -float(margin_px)

    @classmethod
    def bbox_intersects_polygon(cls, bbox: Sequence[float], poly: Optional[np.ndarray], margin_px: float = 0.0) -> bool:
        if poly is None:
            return False
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        pts = ((x1, y1), (x2, y1), (x2, y2), (x1, y2), ((x1 + x2) / 2.0, (y1 + y2) / 2.0))
        return any(cls.point_in_polygon(p, poly, margin_px) for p in pts)


class TrafficLightSmoother:
    """Temporal red/green traffic-light state smoother with red-phase grace window."""

    def __init__(self, window_sec: float = 2.0, grace_sec: float = 1.5) -> None:
        self.window_sec = float(window_sec)
        self.grace_sec = float(grace_sec)
        self._hist: Dict[str, List[Tuple[float, str]]] = {}
        self._last_red: Dict[str, float] = {}

    def update(self, camera_id: str, ts: float, detections: Sequence[Detection]) -> str:
        hist = self._hist.setdefault(camera_id, [])
        red_c = max((d.confidence for d in detections if d.class_id == 3), default=0.0)
        grn_c = max((d.confidence for d in detections if d.class_id == 4), default=0.0)
        if red_c > 0.0 and red_c >= grn_c:
            hist.append((ts, "red"))
            self._last_red[camera_id] = ts
        elif grn_c > 0.0:
            hist.append((ts, "green"))
        hist[:] = [(t, s) for t, s in hist if ts - t <= self.window_sec]
        rv = sum(1 for _, s in hist if s == "red")
        gv = sum(1 for _, s in hist if s == "green")
        if rv > 0 and rv >= gv:
            return "red"
        if gv > rv:
            return "green"
        if camera_id in self._last_red and (ts - self._last_red[camera_id]) <= self.grace_sec:
            return "red"
        return "unknown"


@dataclass
class CandidateEvent:
    candidate_type: str
    bbox_xyxy: Tuple[float, float, float, float]
    track_ids: List[int] = field(default_factory=list)
    rule_evidence: Dict[str, Any] = field(default_factory=dict)


class AccidentRuleEvaluator:
    """Evaluates all 4 Thailand LHT geometric accident rules + direct Stage 1 impact boxes."""

    def __init__(
        self,
        zone_manager: ZoneManager,
        decel_thresh_px_s2: float = -120.0,
        overlap_iou: float = 0.05,
        red_angle_range: Tuple[float, float] = (55.0, 125.0),
    ) -> None:
        self.zone_manager = zone_manager
        self.decel_thresh = float(decel_thresh_px_s2)
        self.overlap_iou = float(overlap_iou)
        self.red_angle_range = red_angle_range
        self.light_smoother = TrafficLightSmoother()

    def _overlapping_pairs(self, tracks: Sequence[TrackedObject]) -> List[Tuple[TrackedObject, TrackedObject, float, Tuple[float, float, float, float]]]:
        vehs = [t for t in tracks if t.is_vehicle]
        out = []
        for i in range(len(vehs)):
            for j in range(i + 1, len(vehs)):
                iou = compute_iou_xyxy(vehs[i].bbox_xyxy, vehs[j].bbox_xyxy)
                if iou > self.overlap_iou:
                    out.append((vehs[i], vehs[j], iou, _union_boxes(vehs[i].bbox_xyxy, vehs[j].bbox_xyxy)))
        return out

    def evaluate_all(
        self, tracks: Sequence[TrackedObject], detections: Sequence[Detection], ts: float, camera_id: str
    ) -> List[CandidateEvent]:
        cam = self.zone_manager.get_camera(camera_id)
        margin = cam.boundary_margin_px
        impacts = [d for d in detections if d.class_id == ACCIDENT_IMPACT_CLASS_ID]
        light = self.light_smoother.update(camera_id, ts, detections)
        pairs = self._overlapping_pairs(tracks)
        events: List[CandidateEvent] = []

        # Rule 1: Rear-End (abrupt deceleration + same-direction overlap)
        for ta, tb, iou, ubox in pairs:
            same_dir = angle_diff_deg(ta.angle_deg, tb.angle_deg) <= 45.0
            if same_dir and (ta.accel_px_s2 <= self.decel_thresh or tb.accel_px_s2 <= self.decel_thresh):
                events.append(CandidateEvent("1_rear_end", ubox, [ta.track_id, tb.track_id], {"iou": round(iou, 4)}))

        # Rule 2: Curve Run-Off (vehicle exits Road_Boundary_Zone)
        if cam.road_boundary is not None:
            for tr in tracks:
                if tr.is_vehicle and not ZoneManager.point_in_polygon(tr.center, cam.road_boundary, margin):
                    events.append(CandidateEvent("2_curve_runoff", tr.bbox_xyxy, [tr.track_id], {"outside_road": True}))

        # Rule 3: Left-Turn Merge (LHT overlap inside Left_Turn_Merge_Zone)
        if cam.left_turn_merge_zone is not None:
            for ta, tb, iou, ubox in pairs:
                if ZoneManager.bbox_intersects_polygon(ubox, cam.left_turn_merge_zone, margin):
                    events.append(CandidateEvent("3_left_turn_merge", ubox, [ta.track_id, tb.track_id], {"iou": round(iou, 4)}))

        # Rule 4: Red-Light Crash (red phase or ~90 deg intersection collision)
        for ta, tb, iou, ubox in pairs:
            in_int = ZoneManager.bbox_intersects_polygon(ubox, cam.intersection_conflict_zone, margin) if cam.intersection_conflict_zone is not None else False
            ang = angle_diff_deg(ta.angle_deg, tb.angle_deg)
            perp = self.red_angle_range[0] <= ang <= self.red_angle_range[1]
            if (light == "red" and (in_int or cam.intersection_conflict_zone is None)) or (in_int and perp):
                events.append(CandidateEvent("4_red_light_crash", ubox, [ta.track_id, tb.track_id], {"light": light, "angle_diff": round(ang, 1), "iou": round(iou, 4)}))

        # Direct Stage 1 accident_impact detections
        for imp in impacts:
            ctype = "4_red_light_crash" if (light == "red" and (cam.intersection_conflict_zone is None or ZoneManager.bbox_intersects_polygon(imp.bbox_xyxy, cam.intersection_conflict_zone, margin))) else (
                "3_left_turn_merge" if (cam.left_turn_merge_zone is not None and ZoneManager.bbox_intersects_polygon(imp.bbox_xyxy, cam.left_turn_merge_zone, margin)) else "generic_impact"
            )
            events.append(CandidateEvent(ctype, imp.bbox_xyxy, [], {"stage1_impact_conf": round(imp.confidence, 4)}))
        return events
