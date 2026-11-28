"""Two-stage ByteTrack-style Multi-Object Tracker with scale-normalized
and optional homography-projected velocity vectors for elevated CCTV footage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.cleaning.label_validator import compute_iou_xyxy
from src.common.constants import STAGE1_6CLASS_NAMES, VEHICLE_CLASS_IDS


@dataclass
class Detection:
    """Single Stage 1 detector output box."""

    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str = ""

    def __post_init__(self) -> None:
        if not self.class_name:
            self.class_name = STAGE1_6CLASS_NAMES.get(self.class_id, str(self.class_id))


@dataclass
class TrackedObject:
    """Active tracked object with velocity vector, normalized speed, and shape history."""

    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    timestamp_sec: float
    vx: float = 0.0
    vy: float = 0.0
    speed_px_s: float = 0.0
    speed_norm: float = 0.0
    speed_mps: Optional[float] = None
    angle_deg: float = 0.0
    aspect_ratio: float = 1.0
    hits: int = 1
    age_frames: int = 1
    frames_since_update: int = 0
    centroid_history: List[Tuple[float, float, float]] = field(default_factory=list)
    speed_norm_history: List[float] = field(default_factory=list)
    aspect_ratio_history: List[float] = field(default_factory=list)
    zone_history: Dict[str, bool] = field(default_factory=dict)

    @property
    def centroid(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def is_vehicle(self) -> bool:
        return self.class_id in VEHICLE_CLASS_IDS


def _project_point_homography(
    pt_xy: Tuple[float, float], homography: Optional[np.ndarray]
) -> Optional[Tuple[float, float]]:
    if homography is None:
        return None
    vec = np.array([pt_xy[0], pt_xy[1], 1.0], dtype=np.float64)
    res = homography @ vec
    if abs(res[2]) < 1e-9:
        return None
    return (float(res[0] / res[2]), float(res[1] / res[2]))


class SimpleByteTracker:
    """Deterministic two-stage IoU ByteTrack tracker with timestamp-aware EMA velocity."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        match_iou_high: float = 0.15,
        match_iou_low: float = 0.10,
        max_center_dist_scale: float = 2.0,
        max_lost_frames: int = 15,
        velocity_ema: float = 0.55,
        history_len: int = 20,
        homography_matrix: Optional[Sequence[Sequence[float]]] = None,
    ) -> None:
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.match_iou_high = float(match_iou_high)
        self.match_iou_low = float(match_iou_low)
        self.max_center_dist_scale = float(max_center_dist_scale)
        self.max_lost_frames = int(max_lost_frames)
        self.velocity_ema = float(velocity_ema)
        self.history_len = int(history_len)
        self.homography = (
            np.asarray(homography_matrix, dtype=np.float64)
            if homography_matrix is not None
            else None
        )
        self._next_id = 1
        self._tracks: Dict[int, TrackedObject] = {}
        self._last_ts: Optional[float] = None

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self._last_ts = None

    def _predict_bbox(
        self, tr: TrackedObject, timestamp_sec: float
    ) -> Tuple[float, float, float, float]:
        """Predict current bbox via constant-velocity shift (crucial under 5-10 FPS KFEAVI)."""
        dt = max(0.0, float(timestamp_sec) - float(tr.timestamp_sec))
        if tr.hits < 2 or dt <= 0.0:
            return tr.bbox_xyxy
        dx = tr.vx * dt
        dy = tr.vy * dt
        x1, y1, x2, y2 = tr.bbox_xyxy
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def _associate(
        self,
        track_ids: List[int],
        detections: List[Detection],
        iou_thresh: float,
        timestamp_sec: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not track_ids or not detections:
            return [], list(track_ids), list(range(len(detections)))

        score_mat = np.zeros((len(track_ids), len(detections)), dtype=np.float64)
        valid_mat = np.zeros((len(track_ids), len(detections)), dtype=bool)
        for i, tid in enumerate(track_ids):
            tr = self._tracks[tid]
            last_box = tr.bbox_xyxy
            pbox = self._predict_bbox(tr, timestamp_sec)
            lcx, lcy = (last_box[0] + last_box[2]) / 2.0, (last_box[1] + last_box[3]) / 2.0
            pcx, pcy = (pbox[0] + pbox[2]) / 2.0, (pbox[1] + pbox[3]) / 2.0
            box_diag = max(
                1.0, math.hypot(last_box[2] - last_box[0], last_box[3] - last_box[1])
            )
            for j, det in enumerate(detections):
                iou_last = compute_iou_xyxy(last_box, det.bbox_xyxy)
                iou_pred = compute_iou_xyxy(pbox, det.bbox_xyxy)
                # Prefer stationary/actual position on sudden stop to avoid crash ID-swaps
                effective_iou = max(iou_last, 0.90 * iou_pred)
                dcx = (det.bbox_xyxy[0] + det.bbox_xyxy[2]) / 2.0
                dcy = (det.bbox_xyxy[1] + det.bbox_xyxy[3]) / 2.0
                dist = min(
                    math.hypot(dcx - lcx, dcy - lcy),
                    math.hypot(dcx - pcx, dcy - pcy) * 1.05,
                )
                dist_norm = dist / box_diag
                if effective_iou >= iou_thresh:
                    score_mat[i, j] = 1.0 + effective_iou
                    valid_mat[i, j] = True
                elif dist_norm <= self.max_center_dist_scale:
                    # Fallback proximity association for fast KFEAVI / rollover jumps
                    score_mat[i, j] = max(0.0, 1.0 - dist_norm / self.max_center_dist_scale)
                    valid_mat[i, j] = True

        cost_mat = 2.0 - score_mat
        row_ind, col_ind = linear_sum_assignment(cost_mat)

        matched: List[Tuple[int, int]] = []
        matched_rows = set()
        matched_cols = set()
        for r, c in zip(row_ind, col_ind):
            if valid_mat[r, c]:
                matched.append((track_ids[r], c))
                matched_rows.add(r)
                matched_cols.add(c)

        unmatched_tracks = [
            track_ids[i] for i in range(len(track_ids)) if i not in matched_rows
        ]
        unmatched_dets = [
            j for j in range(len(detections)) if j not in matched_cols
        ]
        return matched, unmatched_tracks, unmatched_dets

    def _update_track(
        self, tid: int, det: Detection, timestamp_sec: float
    ) -> TrackedObject:
        tr = self._tracks[tid]
        prev_cx, prev_cy = tr.centroid
        prev_ts = tr.timestamp_sec
        dt = max(1e-3, float(timestamp_sec) - float(prev_ts))

        x1, y1, x2, y2 = det.bbox_xyxy
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        aspect = bw / bh

        inst_vx = (cx - prev_cx) / dt
        inst_vy = (cy - prev_cy) / dt
        alpha = self.velocity_ema if tr.hits > 1 else 1.0
        vx = alpha * inst_vx + (1.0 - alpha) * tr.vx
        vy = alpha * inst_vy + (1.0 - alpha) * tr.vy
        speed_px = float(math.hypot(vx, vy))
        box_scale = max(1.0, math.sqrt(bw * bh))
        speed_norm = speed_px / box_scale
        angle_deg = float(math.degrees(math.atan2(vy, vx))) if speed_px > 1e-3 else tr.angle_deg

        speed_mps = tr.speed_mps
        if self.homography is not None:
            p0 = _project_point_homography((prev_cx, prev_cy), self.homography)
            p1 = _project_point_homography((cx, cy), self.homography)
            if p0 is not None and p1 is not None:
                speed_mps = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / dt)

        tr.bbox_xyxy = det.bbox_xyxy
        tr.class_id = det.class_id
        tr.class_name = det.class_name
        tr.confidence = det.confidence
        tr.timestamp_sec = float(timestamp_sec)
        tr.vx = vx
        tr.vy = vy
        tr.speed_px_s = speed_px
        tr.speed_norm = speed_norm
        tr.speed_mps = speed_mps
        tr.angle_deg = angle_deg
        tr.aspect_ratio = aspect
        tr.hits += 1
        tr.age_frames += 1
        tr.frames_since_update = 0

        tr.centroid_history.append((cx, cy, float(timestamp_sec)))
        tr.speed_norm_history.append(speed_norm)
        tr.aspect_ratio_history.append(aspect)
        if len(tr.centroid_history) > self.history_len:
            tr.centroid_history.pop(0)
        if len(tr.speed_norm_history) > self.history_len:
            tr.speed_norm_history.pop(0)
        if len(tr.aspect_ratio_history) > self.history_len:
            tr.aspect_ratio_history.pop(0)
        return tr

    def update(
        self,
        detections: Sequence[Detection],
        timestamp_sec: float,
    ) -> List[TrackedObject]:
        """Associate current frame detections with existing tracks (ByteTrack 2-stage)."""
        if self._last_ts is not None and float(timestamp_sec) < self._last_ts - 1e-6:
            # Clock went backwards (new video / stream restart): stale tracks would yield
            # absurd velocities (dt clamped to 1 ms) and fake rear-end / runoff candidates.
            self.reset()
        self._last_ts = float(timestamp_sec)
        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [
            d for d in detections if self.low_thresh <= d.confidence < self.high_thresh
        ]

        active_ids = sorted(self._tracks.keys())
        matched_high, unmatched_tracks, unmatched_high_idx = self._associate(
            active_ids, high_dets, iou_thresh=self.match_iou_high, timestamp_sec=timestamp_sec
        )
        for tid, det_idx in matched_high:
            self._update_track(tid, high_dets[det_idx], timestamp_sec)

        matched_low, still_unmatched_tracks, _ = self._associate(
            unmatched_tracks, low_dets, iou_thresh=self.match_iou_low, timestamp_sec=timestamp_sec
        )
        for tid, det_idx in matched_low:
            self._update_track(tid, low_dets[det_idx], timestamp_sec)

        for tid in still_unmatched_tracks:
            tr = self._tracks[tid]
            tr.frames_since_update += 1
            tr.age_frames += 1
            if tr.frames_since_update > self.max_lost_frames:
                del self._tracks[tid]

        for det_idx in unmatched_high_idx:
            det = high_dets[det_idx]
            x1, y1, x2, y2 = det.bbox_xyxy
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            tid = self._next_id
            self._next_id += 1
            aspect = bw / bh
            self._tracks[tid] = TrackedObject(
                track_id=tid,
                bbox_xyxy=det.bbox_xyxy,
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                timestamp_sec=float(timestamp_sec),
                aspect_ratio=aspect,
                centroid_history=[(cx, cy, float(timestamp_sec))],
                speed_norm_history=[0.0],
                aspect_ratio_history=[aspect],
            )

        return [
            tr
            for tr in self._tracks.values()
            if tr.frames_since_update == 0
        ]
