"""End-to-end 5-stage runtime CCTV inference pipeline:
1. Preprocess Frame (KFEAVI / FPS throttle + static ROI mask)
2. Stage 1 Detection & Tracking (YOLOv26m + ByteTrack)
3. Stage 2 Verification (+20% padded crop + exact per-model transform)
4. Automatic Alert Decision Rules (Stage 2 prob >= tau + spatiotemporal rule + M-of-N confirm)
5. Alert Payload Output (debounced JSON + snapshot)

Reference: Technical Specification Section 6
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from src.cleaning.crop_builder import crop_with_context
from src.cleaning.frame_extractor import (
    PrivacySanitizer,
    StreamingKFEAVIFilter,
    apply_static_roi_mask,
    derive_vehicle_privacy_regions,
)
from src.cleaning.label_validator import compute_iou_xyxy
from src.common.constants import (
    ACCIDENT_IMPACT_CLASS_ID_6CLS,
    NORMAL_CLASS_NAME,
    STAGE1_6CLASS_NAMES,
    STAGE2_CLASS_NAMES,
    VEHICLE_CLASS_IDS,
    select_device,
)
from src.common.provenance import summarize_checkpoint_provenance
from src.common.security import validate_camera_id
from src.inference.alert_dispatcher import AlertDispatcher
from src.inference.email_notifier import EmailAlertNotifier
from src.inference.health import HealthMonitor
from src.inference.roi_rules import (
    AccidentRuleEvaluator,
    CandidateEvent,
    ZoneManager,
)
from src.inference.tracker import Detection, SimpleByteTracker
from src.training.train_classifier import build_stage2_model, preprocess_crop_for_model

logger = logging.getLogger("cctv.pipeline")


class Stage2Verifier:
    """Wraps a trained Stage 2 classifier checkpoint or custom predictor callable."""

    def __init__(
        self,
        model_name: str = "shufflenet_v2_x2_0",
        checkpoint_path: Optional[str | Path] = None,
        vram_saving: bool = False,
        resize_mode: str = "letterbox",
        device: Optional[str] = None,
        pretrained: bool = False,
        custom_predictor: Optional[Callable[[np.ndarray], Dict[str, float]]] = None,
        allow_untrained: bool = False,
    ) -> None:
        self.model_name = model_name
        self.vram_saving = vram_saving
        self.resize_mode = resize_mode
        self.device = select_device(device)
        self.custom_predictor = custom_predictor
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path is not None else None
        self.provenance: Dict[str, Any] = {}
        self.temperature = 1.0
        self.class_names = list(STAGE2_CLASS_NAMES)
        self.per_class_thresholds: Dict[str, float] = {}
        self.model: Optional[torch.nn.Module] = None

        if custom_predictor is None:
            if checkpoint_path is not None:
                # A missing checkpoint must be fatal: silently falling back to random weights
                # would let an untrained classifier raise (or suppress) real accident alerts.
                if not Path(checkpoint_path).is_file():
                    raise FileNotFoundError(f"Stage 2 checkpoint not found: {checkpoint_path}")
                ckpt = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=True
                )
                self.model_name = ckpt.get("model_name", model_name)
                self.class_names = list(ckpt.get("class_names", self.class_names))
                if self.class_names != list(STAGE2_CLASS_NAMES):
                    raise ValueError(
                        f"Checkpoint class_names {self.class_names} != expected {STAGE2_CLASS_NAMES}"
                    )
                self.vram_saving = bool(ckpt.get("vram_saving", vram_saving))
                self.resize_mode = str(ckpt.get("resize_mode", resize_mode))
                temperature = float(ckpt.get("temperature", 1.0))
                self.temperature = temperature if math.isfinite(temperature) and temperature > 0 else 1.0
                self.per_class_thresholds = _sanitize_thresholds(
                    ckpt.get("per_class_thresholds", {}), str(checkpoint_path)
                )
                if isinstance(ckpt.get("provenance"), dict):
                    self.provenance = dict(ckpt["provenance"])
                self.model = build_stage2_model(
                    self.model_name,
                    num_classes=len(self.class_names),
                    pretrained=False,
                )
                self.model.load_state_dict(ckpt["state_dict"])
            else:
                if not allow_untrained:
                    raise ValueError(
                        "Stage2Verifier needs checkpoint_path (or custom_predictor). "
                        "Pass allow_untrained=True only for debugging."
                    )
                logger.warning("Stage 2 running with UNTRAINED weights - alerts are meaningless")
                self.model = build_stage2_model(
                    self.model_name,
                    num_classes=len(self.class_names),
                    pretrained=pretrained,
                )
            self.model.to(self.device).eval()

    def predict_probs(self, crop_bgr: np.ndarray) -> Dict[str, float]:
        """Infer normalized class probabilities across all 5 Stage 2 classes."""
        if self.custom_predictor is not None:
            return self.custom_predictor(crop_bgr)

        assert self.model is not None
        tensor = preprocess_crop_for_model(
            crop_bgr,
            model_name=self.model_name,
            vram_saving=self.vram_saving,
            resize_mode=self.resize_mode,
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor) / max(self.temperature, 0.05)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return {
            cls_name: float(probs[i]) for i, cls_name in enumerate(self.class_names)
        }


class Stage2EnsembleVerifier:
    """Calibrated multi-architecture Stage 2 ensemble with optional class-prior logit adjustment.

    Combines EfficientNet-B7, NASNet-A, and ShuffleNetV2 probabilities using validation-tuned
    weights and optional post-hoc prior log-offsets to improve minority accident-type Macro-F1
    (1_rear_end, 2_curve_runoff, 4_red_light_crash) while maintaining low normal-traffic FAR.
    """

    def __init__(
        self,
        verifiers: Sequence[Stage2Verifier],
        weights: Optional[Sequence[float]] = None,
        prior_log_offsets: Optional[Sequence[float]] = None,
        per_class_thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        if not verifiers:
            raise ValueError("Stage2EnsembleVerifier requires at least one Stage2Verifier.")
        self.verifiers = list(verifiers)
        self.class_names = list(self.verifiers[0].class_names)
        if weights is None:
            raw_w = np.ones(len(self.verifiers), dtype=np.float64)
        else:
            raw_w = np.asarray(weights, dtype=np.float64)
            if raw_w.shape != (len(self.verifiers),) or not np.all(np.isfinite(raw_w)) or np.any(raw_w < 0) or raw_w.sum() <= 0:
                raise ValueError(
                    f"weights must be {len(self.verifiers)} finite non-negative values with positive sum"
                )
        self.weights = (raw_w / max(1e-9, float(np.sum(raw_w)))).tolist()
        self.prior_log_offsets = (
            np.asarray(prior_log_offsets, dtype=np.float64)
            if prior_log_offsets is not None
            else None
        )
        self.per_class_thresholds = dict(per_class_thresholds or {})

    def predict_probs(self, crop_bgr: np.ndarray) -> Dict[str, float]:
        """Fuse calibrated Stage 2 probabilities across all ensemble members."""
        fused = np.zeros(len(self.class_names), dtype=np.float64)
        for ver, w in zip(self.verifiers, self.weights):
            p_dict = ver.predict_probs(crop_bgr)
            vec = np.array([float(p_dict.get(c, 0.0)) for c in self.class_names], dtype=np.float64)
            fused += float(w) * vec

        fused = np.clip(fused, 1e-7, 1.0)
        if self.prior_log_offsets is not None and len(self.prior_log_offsets) == len(fused):
            adj_logits = np.log(fused) + self.prior_log_offsets
            adj_logits = adj_logits - float(np.max(adj_logits))
            exp_v = np.exp(adj_logits)
            fused = exp_v / max(1e-9, float(np.sum(exp_v)))
        else:
            fused = fused / max(1e-9, float(np.sum(fused)))

        return {cls_name: float(fused[i]) for i, cls_name in enumerate(self.class_names)}


def _compute_iomin_xyxy(
    box_a: Sequence[float], box_b: Sequence[float]
) -> float:
    """Intersection over minimum box area to merge nested duplicate boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(1e-6, (float(box_a[2]) - float(box_a[0])) * (float(box_a[3]) - float(box_a[1])))
    area_b = max(1e-6, (float(box_b[2]) - float(box_b[0])) * (float(box_b[3]) - float(box_b[1])))
    return inter / min(area_a, area_b)


def weighted_box_fusion_detections(
    detection_lists: Sequence[Sequence[Detection]],
    iou_thr: float = 0.55,
    impact_iou_thr: float = 0.45,
    impact_class_id: int = ACCIDENT_IMPACT_CLASS_ID_6CLS,
    impact_iomin_thr: float = 0.72,
) -> List[Detection]:
    """Class-aware Weighted Box Fusion across multi-scale Stage 1 predictions.

    Merges duplicate and nested boxes of the same object across 640 and 1280 scales
    while preserving distinct simultaneous accident impacts (IoU < impact_iou_thr
    and IoMin < impact_iomin_thr) in multi-accident scenes.
    """
    all_dets: List[Tuple[int, Detection]] = []
    for scale_idx, dets in enumerate(detection_lists):
        for d in dets:
            all_dets.append((scale_idx, d))
    if not all_dets:
        return []

    num_scales = max(1, len(detection_lists))
    by_class: Dict[int, List[Tuple[int, Detection]]] = {}
    for s_idx, d in all_dets:
        by_class.setdefault(int(d.class_id), []).append((s_idx, d))

    fused_results: List[Detection] = []
    for cid, items in by_class.items():
        items.sort(key=lambda pair: float(pair[1].confidence), reverse=True)
        thr = float(impact_iou_thr) if cid == impact_class_id else float(iou_thr)
        clusters: List[List[Tuple[int, Detection]]] = []
        cluster_boxes: List[Tuple[float, float, float, float]] = []

        for s_idx, det in items:
            best_c = -1
            best_score = -1.0
            for ci, cbox in enumerate(cluster_boxes):
                iou = compute_iou_xyxy(det.bbox_xyxy, cbox)
                iomin = _compute_iomin_xyxy(det.bbox_xyxy, cbox) if cid == impact_class_id else 0.0
                if iou >= thr or (cid == impact_class_id and iomin >= impact_iomin_thr):
                    score = max(iou, iomin)
                    if score > best_score:
                        best_score = score
                        best_c = ci
            if best_c >= 0:
                clusters[best_c].append((s_idx, det))
                ws = np.array([float(x[1].confidence) for x in clusters[best_c]], dtype=np.float64)
                bs = np.array([x[1].bbox_xyxy for x in clusters[best_c]], dtype=np.float64)
                w_sum = max(1e-9, float(np.sum(ws)))
                avg_b = np.sum(bs * ws[:, None], axis=0) / w_sum
                cluster_boxes[best_c] = (
                    float(avg_b[0]),
                    float(avg_b[1]),
                    float(avg_b[2]),
                    float(avg_b[3]),
                )
            else:
                clusters.append([(s_idx, det)])
                cluster_boxes.append(det.bbox_xyxy)

        for cl, cbox in zip(clusters, cluster_boxes):
            # Preserve peak confidence with a gentle multi-scale consensus bonus (capped at 0.99)
            confs = [float(x[1].confidence) for x in cl]
            distinct_scales = len({x[0] for x in cl})
            if num_scales > 1 and distinct_scales > 1:
                fused_conf = min(0.99, float(max(confs)) * (1.0 + 0.05 * (distinct_scales - 1)))
            else:
                fused_conf = float(max(confs))
            fused_results.append(
                Detection(
                    bbox_xyxy=cbox,
                    confidence=fused_conf,
                    class_id=cid,
                )
            )

    fused_results.sort(key=lambda d: float(d.confidence), reverse=True)
    return fused_results


class Stage1Detector:
    """Wraps Ultralytics YOLOv26m weights or a pluggable mock detection callback."""

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        conf: float = 0.25,
        imgsz: int = 1280,
        single_cls: bool = False,
        device: Optional[str] = None,
        multi_scale: bool = False,
        scales: Sequence[int] = (640, 1280),
        nms_iou: float = 0.55,
        impact_nms_iou: float = 0.45,
        custom_detector: Optional[Callable[[np.ndarray, float], List[Detection]]] = None,
        allow_unverified_weights: bool = False,
    ) -> None:
        self.weights_path = weights_path
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.single_cls = bool(single_cls)
        self.device = select_device(device)
        self.multi_scale = bool(multi_scale)
        self.scales = tuple(int(s) for s in scales)
        self.nms_iou = float(nms_iou)
        self.impact_nms_iou = float(impact_nms_iou)
        self.custom_detector = custom_detector
        self._yolo_model = None

        if custom_detector is None and weights_path is not None:
            from ultralytics import YOLO

            self._yolo_model = YOLO(str(weights_path))
            if not allow_unverified_weights:
                self._validate_class_names(getattr(self._yolo_model, "names", None) or {})

    def _validate_class_names(self, names: Dict[int, str]) -> None:
        """Reject weights whose class map does not match the pipeline's class-id contract.

        The COCO base ``yolo26m.pt`` has 80 classes where id 5 is ``bus`` - the pipeline would
        treat every bus as an ``accident_impact``.
        """
        if self.single_cls:
            ok = len(names) == 1
            expected = "1 class"
        else:
            ok = {int(k): str(v) for k, v in names.items()} == STAGE1_6CLASS_NAMES
            expected = str(STAGE1_6CLASS_NAMES)
        if not ok:
            raise ValueError(
                f"Stage 1 weights {self.weights_path} have classes {dict(names)}; expected {expected}. "
                "Use the fine-tuned detector (or allow_unverified_weights=True)."
            )

    def _detect_single_scale(self, frame_bgr: np.ndarray, scale_imgsz: int) -> List[Detection]:
        if self._yolo_model is None:
            return []
        results = self._yolo_model.predict(
            frame_bgr,
            conf=self.conf,
            iou=self.nms_iou,
            imgsz=int(scale_imgsz),
            device=self.device,
            verbose=False,
        )
        detections: List[Detection] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_np = boxes.xyxy.cpu().numpy()
            conf_np = boxes.conf.cpu().numpy()
            cls_np = boxes.cls.cpu().numpy().astype(int)
            for box, cf, cid in zip(xyxy_np, conf_np, cls_np):
                detections.append(
                    Detection(
                        bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        confidence=float(cf),
                        class_id=int(cid),
                    )
                )
        return detections

    def detect(self, frame_bgr: np.ndarray, timestamp_sec: float = 0.0) -> List[Detection]:
        if self.custom_detector is not None:
            return self.custom_detector(frame_bgr, timestamp_sec)
        if self._yolo_model is None:
            return []

        if self.multi_scale and len(self.scales) > 1:
            per_scale = [self._detect_single_scale(frame_bgr, s) for s in self.scales]
            imp_cls = 0 if self.single_cls else ACCIDENT_IMPACT_CLASS_ID_6CLS
            return weighted_box_fusion_detections(
                per_scale,
                iou_thr=self.nms_iou,
                impact_iou_thr=self.impact_nms_iou,
                impact_class_id=imp_cls,
            )
        return self._detect_single_scale(frame_bgr, self.imgsz)


class TemporalConfirmationBuffer:
    """M-of-N frame confirmation buffer preventing transient single-frame flickers."""

    def __init__(self, confirm_hits: int = 2, confirm_window: int = 3) -> None:
        self.confirm_hits = max(1, int(confirm_hits))
        self.confirm_window = max(self.confirm_hits, int(confirm_window))
        self._windows: Dict[Tuple[Any, ...], Deque[bool]] = {}

    def record_and_check(
        self,
        camera_id: str,
        accident_type: str,
        hit: bool,
        spatial_cell: Optional[Tuple[int, int]] = None,
    ) -> bool:
        key: Tuple[Any, ...] = (
            (camera_id, accident_type)
            if spatial_cell is None
            else (camera_id, accident_type, int(spatial_cell[0]), int(spatial_cell[1]))
        )
        buf = self._windows.setdefault(key, deque(maxlen=self.confirm_window))
        buf.append(bool(hit))
        return sum(1 for v in buf if v) >= self.confirm_hits


class PipelineAbort(RuntimeError):
    """Raised when the pipeline exhausts its consecutive-error budget (operator must intervene)."""


def _sanitize_thresholds(raw: Any, source: str) -> Dict[str, float]:
    """Keep only valid per-class thresholds in (0, 1]; a 0/NaN threshold would alert on everything."""
    out: Dict[str, float] = {}
    if not isinstance(raw, dict):
        return out
    for cls_name, val in raw.items():
        try:
            f = float(val)
        except (TypeError, ValueError):
            f = float("nan")
        if cls_name in STAGE2_CLASS_NAMES and math.isfinite(f) and 0.0 < f <= 1.0:
            out[str(cls_name)] = f
        else:
            logger.warning("Ignoring invalid threshold %r=%r from %s", cls_name, val, source)
    return out


class AccidentDetectionPipeline:
    """Complete 5-stage runtime pipeline connecting Stage 1 + ByteTrack + Stage 2 + Alert Engine."""

    def __init__(
        self,
        detector: Stage1Detector,
        verifier: Stage2Verifier,
        zones_path: str | Path = "configs/zones.json",
        roi_masks_dir: str | Path = "data/cleaned/roi_masks",
        alert_dispatcher: Optional[AlertDispatcher] = None,
        confidence_threshold: float = 0.60,
        per_class_thresholds: Optional[Dict[str, float]] = None,
        kfeavi_enabled: bool = True,
        kfeavi_min_fps: float = 5.0,
        kfeavi_max_fps: float = 10.0,
        confirm_hits: int = 2,
        confirm_window: int = 3,
        crop_pad_ratio: float = 0.20,
        min_crop_size_px: int = 32,
        tracker: Optional[SimpleByteTracker] = None,
        health_monitor: Optional[HealthMonitor] = None,
        save_evidence_clips: bool = False,
    ) -> None:
        if not (0.0 < float(confidence_threshold) <= 1.0):
            raise ValueError(f"confidence_threshold must be in (0, 1], got {confidence_threshold}")
        self.detector = detector
        self.verifier = verifier
        self.zone_manager = ZoneManager(zones_path)
        self.roi_masks_dir = Path(roi_masks_dir)
        self.alert_dispatcher = alert_dispatcher or AlertDispatcher()
        if not self.alert_dispatcher.model_provenance:
            prov: Dict[str, Any] = {}
            s1_stamp = summarize_checkpoint_provenance(getattr(detector, "weights_path", None))
            if s1_stamp:
                prov["stage1"] = s1_stamp
            s2_stamp = summarize_checkpoint_provenance(getattr(verifier, "checkpoint_path", None))
            if s2_stamp:
                s2_stamp["model_name"] = getattr(verifier, "model_name", None)
                ver_prov = getattr(verifier, "provenance", None)
                if isinstance(ver_prov, dict) and ver_prov.get("dataset_digest_sha256"):
                    s2_stamp["dataset_digest_sha256"] = ver_prov["dataset_digest_sha256"]
                prov["stage2"] = s2_stamp
            if prov:
                self.alert_dispatcher.model_provenance = prov
        self.health = health_monitor or HealthMonitor(self.alert_dispatcher)
        self.save_evidence_clips = bool(save_evidence_clips)
        self.default_tau = float(confidence_threshold)
        self.per_class_thresholds = _sanitize_thresholds(
            per_class_thresholds or getattr(verifier, "per_class_thresholds", {}) or {},
            "pipeline configuration",
        )
        self.crop_pad_ratio = float(crop_pad_ratio)
        self.min_crop_size_px = int(min_crop_size_px)

        self.kfeavi_filters: Dict[str, StreamingKFEAVIFilter] = {}
        self.kfeavi_enabled = bool(kfeavi_enabled)
        self.kfeavi_min_fps = float(kfeavi_min_fps)
        self.kfeavi_max_fps = float(kfeavi_max_fps)

        self.trackers: Dict[str, SimpleByteTracker] = {}
        self._custom_tracker = tracker
        self._last_ts: Dict[str, float] = {}
        self.rule_evaluator = AccidentRuleEvaluator(self.zone_manager)
        self.confirm_buffer = TemporalConfirmationBuffer(
            confirm_hits=confirm_hits, confirm_window=confirm_window
        )

    def _get_kfeavi(self, camera_id: str) -> StreamingKFEAVIFilter:
        if camera_id not in self.kfeavi_filters:
            self.kfeavi_filters[camera_id] = StreamingKFEAVIFilter(
                min_fps=self.kfeavi_min_fps,
                max_fps=self.kfeavi_max_fps,
                enabled=self.kfeavi_enabled,
            )
        return self.kfeavi_filters[camera_id]

    def _get_tracker(self, camera_id: str) -> SimpleByteTracker:
        if self._custom_tracker is not None:
            return self._custom_tracker
        if camera_id not in self.trackers:
            cam = self.zone_manager.get_camera(camera_id)
            self.trackers[camera_id] = SimpleByteTracker(
                homography_matrix=cam.homography_matrix
            )
        return self.trackers[camera_id]

    def _threshold_for(self, class_name: str) -> float:
        return float(self.per_class_thresholds.get(class_name, self.default_tau))

    def reset_camera(self, camera_id: str) -> None:
        """Drop all temporal state for a camera (new video / stream restart / clock regression)."""
        self.kfeavi_filters.pop(camera_id, None)
        self.trackers.pop(camera_id, None)
        if self._custom_tracker is not None:
            self._custom_tracker.reset()
        for key in [k for k in self.confirm_buffer._windows if k[0] == camera_id]:
            del self.confirm_buffer._windows[key]
        smoother = self.rule_evaluator.light_smoother
        smoother._history.pop(camera_id, None)
        smoother._last_red_ts.pop(camera_id, None)
        self.alert_dispatcher.clear_camera(camera_id)
        self._last_ts.pop(camera_id, None)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        camera_id: str = "thai_cross_domain_default",
    ) -> Dict[str, Any]:
        """Run all 5 deterministic runtime stages on a single CCTV frame."""
        validate_camera_id(camera_id)
        prev_ts = self._last_ts.get(camera_id)
        if prev_ts is not None and float(timestamp_sec) < prev_ts - 1e-6:
            logger.warning(
                "Timestamp regression on %s (%.3f -> %.3f): resetting temporal state",
                camera_id, prev_ts, float(timestamp_sec),
            )
            self.reset_camera(camera_id)
        self._last_ts[camera_id] = float(timestamp_sec)
        self.health.heartbeat(camera_id)
        self.alert_dispatcher.push_frame(camera_id, timestamp_sec, frame_bgr)

        # Stage 1 (Runtime Step 1): Preprocess Frame (KFEAVI + static ROI mask)
        kfeavi = self._get_kfeavi(camera_id)
        keep, l1_diff = kfeavi.should_process(frame_bgr, timestamp_sec)
        if not keep:
            return {
                "processed": False,
                "skipped_by_kfeavi": True,
                "l1_diff": l1_diff,
                "alerts": [],
                "max_accident_score": 0.0,
            }

        cam_cfg = self.zone_manager.get_camera(camera_id)
        masked_frame, roi_applied = apply_static_roi_mask(
            frame_bgr,
            camera_id=camera_id,
            roi_masks_dir=self.roi_masks_dir,
            mask_path_override=cam_cfg.roi_mask_path,
        )

        # Runtime Step 2: Stage 1 Detection & ByteTrack Tracking
        detections = self.detector.detect(masked_frame, timestamp_sec=timestamp_sec)
        img_h, img_w = frame_bgr.shape[:2]
        privacy_regions: List[Tuple[int, int, int, int]] = (
            []
            if self.detector.single_cls
            else derive_vehicle_privacy_regions(
                [(d.bbox_xyxy, d.class_id) for d in detections], img_w, img_h
            )
        )
        if privacy_regions:
            self.alert_dispatcher.update_latest_frame_privacy_regions(
                camera_id, timestamp_sec, privacy_regions
            )
        tracker = self._get_tracker(camera_id)
        tracks = tracker.update(detections, timestamp_sec=timestamp_sec)

        candidates: List[CandidateEvent] = self.rule_evaluator.evaluate_all(
            tracks=tracks,
            all_detections=detections,
            timestamp_sec=timestamp_sec,
            camera_id=camera_id,
            single_cls_mode=self.detector.single_cls,
        )

        # Runtime Steps 3 & 4: Stage 2 +20% Padded Verification + Decision Rules
        alerts: List[Dict[str, Any]] = []
        max_accident_prob = 0.0
        verified_candidates: List[Dict[str, Any]] = []
        accident_instances: List[Dict[str, Any]] = []
        # (class, cell) -> rule-satisfied candidates seen this frame. M-of-N must count at most
        # ONE hit per key per frame, otherwise two overlapping candidates confirm a single frame.
        pending: Dict[Tuple[str, Tuple[int, int]], List[Tuple[float, CandidateEvent, Dict[str, Any], Dict[str, float]]]] = {}
        stage2_error: Optional[BaseException] = None

        for cand in candidates:
            crop, padded_box, crop_reason = crop_with_context(
                masked_frame,
                cand.bbox_xyxy,
                pad_ratio=self.crop_pad_ratio,
                min_size_px=self.min_crop_size_px,
            )
            if crop is None:
                continue

            try:
                probs = self.verifier.predict_probs(crop)
                if not probs or any(not math.isfinite(float(v)) for v in probs.values()):
                    raise ValueError("Stage 2 produced empty or non-finite probabilities")
            except Exception as exc:
                logger.exception("Stage 2 verification failed for candidate %s", cand.candidate_type)
                stage2_error = exc
                continue
            acc_score = max(
                (p for cls, p in probs.items() if cls != NORMAL_CLASS_NAME),
                default=0.0,
            )
            max_accident_prob = max(max_accident_prob, acc_score)

            pred_cls = max(probs.items(), key=lambda kv: kv[1])[0]
            pred_conf = probs[pred_cls]
            tau = self._threshold_for(pred_cls)

            rule_ok = False
            rule_ev: Dict[str, Any] = {}
            if pred_cls != NORMAL_CLASS_NAME and pred_conf >= tau:
                rule_ok, rule_ev = self.rule_evaluator.check_rule_satisfaction(
                    predicted_class=pred_cls,
                    candidate=cand,
                    tracks=tracks,
                    all_detections=detections,
                    timestamp_sec=timestamp_sec,
                    camera_id=camera_id,
                    single_cls_mode=self.detector.single_cls,
                )

            cand_entry = {
                "candidate_type": cand.candidate_type,
                "predicted_class": pred_cls,
                "confidence": pred_conf,
                "bbox_xyxy": list(cand.bbox_xyxy),
                "padded_bbox": list(padded_box),
                "rule_satisfied": rule_ok,
                "probs": probs,
            }
            verified_candidates.append(cand_entry)

            if pred_cls != NORMAL_CLASS_NAME and pred_conf >= tau:
                accident_instances.append(
                    {
                        "instance_id": len(accident_instances) + 1,
                        "accident_type": pred_cls,
                        "confidence": round(float(pred_conf), 4),
                        "bbox_xyxy": [round(float(v), 2) for v in cand.bbox_xyxy],
                        "rule_satisfied": rule_ok,
                        "probs": {k: round(float(v), 4) for k, v in probs.items()},
                    }
                )

            if rule_ok:
                cell = self.alert_dispatcher._spatial_cell(cand.bbox_xyxy, img_w, img_h)
                pending.setdefault((pred_cls, cell), []).append(
                    (float(pred_conf), cand, rule_ev, probs)
                )

        # M-of-N confirmation: one hit per (class, cell) per frame; dispatch the strongest candidate.
        for (cls_name, cell), items in pending.items():
            confirmed = self.confirm_buffer.record_and_check(
                camera_id, cls_name, True, spatial_cell=cell
            )
            if not confirmed:
                continue
            best_conf, best_cand, best_ev, best_probs = max(items, key=lambda it: it[0])
            # Runtime Step 5: Debounced Alert Payload Output
            payload = self.alert_dispatcher.dispatch(
                frame_bgr=frame_bgr,
                camera_id=camera_id,
                accident_type=cls_name,
                confidence=best_conf,
                bbox_xyxy=best_cand.bbox_xyxy,
                timestamp_sec=timestamp_sec,
                track_ids=best_cand.track_ids,
                rule_evidence=best_ev,
                stage2_probabilities=best_probs,
                save_evidence_clip=self.save_evidence_clips,
                privacy_regions_xywh=privacy_regions,
            )
            if payload is not None:
                alerts.append(payload)

        # Slide M-of-N windows cleanly for previously tracked (camera, class, cell) keys not firing this frame
        for key in list(self.confirm_buffer._windows.keys()):
            if len(key) == 4 and key[0] == camera_id:
                _, cls_name, gx, gy = key
                if (cls_name, (gx, gy)) not in pending:
                    self.confirm_buffer.record_and_check(
                        camera_id, cls_name, False, spatial_cell=(gx, gy)
                    )

        if stage2_error is not None:
            if self.health.record_error(camera_id, stage2_error):
                raise PipelineAbort(
                    f"Stage 2 failed repeatedly on {camera_id}; aborting"
                ) from stage2_error
        else:
            self.health.record_success(camera_id)

        return {
            "processed": True,
            "skipped_by_kfeavi": False,
            "roi_masked": roi_applied,
            "num_detections": len(detections),
            "num_tracks": len(tracks),
            "num_candidates": len(candidates),
            "num_accidents_detected": len(accident_instances),
            "detected_accident_types": [a["accident_type"] for a in accident_instances],
            "accident_instances": accident_instances,
            "verified_candidates": verified_candidates,
            "max_accident_score": float(max_accident_prob),
            "alerts": alerts,
        }

    def process_video(
        self,
        video_path: str | Path,
        camera_id: str = "thai_cross_domain_default",
        max_frames: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end 5-stage inference across a video file."""
        validate_camera_id(camera_id)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = 10.0

        self.reset_camera(camera_id)  # a new video must not inherit tracks / cooldowns / windows
        frame_idx = 0
        processed_frames = 0
        skipped_frames = 0
        failed_frames = 0
        all_alerts: List[Dict[str, Any]] = []

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                ts = frame_idx / fps
                try:
                    res = self.process_frame(frame, timestamp_sec=ts, camera_id=camera_id)
                except PipelineAbort:
                    raise
                except Exception as exc:
                    logger.exception("Frame %d of %s failed", frame_idx, video_path)
                    failed_frames += 1
                    if self.health.record_error(camera_id, exc):
                        raise PipelineAbort(
                            f"Aborting {video_path}: too many consecutive frame failures"
                        ) from exc
                    frame_idx += 1
                    continue
                if res["processed"]:
                    processed_frames += 1
                    all_alerts.extend(res["alerts"])
                else:
                    skipped_frames += 1
                frame_idx += 1
                if max_frames is not None and frame_idx >= max_frames:
                    break
        finally:
            cap.release()
            self.alert_dispatcher.flush(10.0)
            self.health.finish_camera(camera_id)

        return {
            "video_path": str(video_path),
            "camera_id": camera_id,
            "total_frames": frame_idx,
            "processed_frames": processed_frames,
            "skipped_by_kfeavi": skipped_frames,
            "failed_frames": failed_frames,
            "alerts_emitted": len(all_alerts),
            "alerts": all_alerts,
        }


DEFAULT_STAGE1_WEIGHTS = {
    False: "logs/stage1_yolo26m/yolo26m_6class_640/weights/best.pt",
    True: "logs/stage1_yolo26m/yolo26m_single_cls_640/weights/best.pt",
}


def main() -> None:  # pragma: no cover - CLI wrapper
    parser = argparse.ArgumentParser(
        description="Run end-to-end Two-Stage CCTV Accident Detection & Alert Pipeline."
    )
    parser.add_argument("--source", required=True, help="Video file path")
    parser.add_argument("--camera-id", default="bma_intersection_01")
    parser.add_argument(
        "--stage1-weights",
        default=None,
        help="Fine-tuned Stage 1 weights (default: trained best.pt for the selected mode). "
        "The COCO base yolo26m.pt is rejected.",
    )
    parser.add_argument("--single-cls", action="store_true")
    parser.add_argument("--stage2-model", default="shufflenet_v2_x2_0")
    parser.add_argument("--stage2-ckpt", default=None, help="Trained Stage 2 checkpoint (required)")
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="DANGEROUS: run Stage 2 with random weights (debug only)",
    )
    parser.add_argument("--zones", default="configs/zones.json")
    parser.add_argument("--conf-threshold", type=float, default=0.60)
    parser.add_argument("--confirm-hits", type=int, default=2)
    parser.add_argument("--confirm-window", type=int, default=3)
    parser.add_argument(
        "--webhook-url",
        default=os.environ.get("ALERT_WEBHOOK_URL"),
        help="HTTPS alert endpoint (env ALERT_WEBHOOK_URL). Signing secret: env ALERT_WEBHOOK_SECRET",
    )
    parser.add_argument("--allow-insecure-webhook", action="store_true")
    parser.add_argument("--allow-private-webhook", action="store_true")
    parser.add_argument(
        "--email-to",
        default=os.environ.get("ALERT_EMAIL_TO"),
        help="Comma-separated recipient email(s) (env ALERT_EMAIL_TO). Password: env ALERT_SMTP_PASSWORD",
    )
    parser.add_argument(
        "--smtp-host",
        default=os.environ.get("ALERT_SMTP_HOST"),
        help="SMTP server hostname (env ALERT_SMTP_HOST, e.g. smtp.gmail.com)",
    )
    parser.add_argument(
        "--smtp-port",
        type=int,
        default=int(os.environ.get("ALERT_SMTP_PORT", "587")),
        help="SMTP port (587=STARTTLS, 465=SSL; env ALERT_SMTP_PORT)",
    )
    parser.add_argument(
        "--smtp-user",
        default=os.environ.get("ALERT_SMTP_USER"),
        help="SMTP login username (env ALERT_SMTP_USER)",
    )
    parser.add_argument(
        "--email-from",
        default=os.environ.get("ALERT_EMAIL_FROM"),
        help="Sender email address (env ALERT_EMAIL_FROM; defaults to --smtp-user)",
    )
    parser.add_argument(
        "--email-min-severity",
        choices=["low", "medium", "high", "critical"],
        default="medium",
        help="Minimum severity level to send email alerts",
    )
    parser.add_argument(
        "--email-no-attachment",
        action="store_true",
        help="Send text/HTML alert emails without attaching the blurred snapshot JPEG",
    )
    parser.add_argument("--allow-insecure-smtp", action="store_true")
    parser.add_argument("--allow-private-smtp", action="store_true")
    parser.add_argument("--save-evidence-clips", action="store_true")
    parser.add_argument(
        "--no-privacy-blur",
        action="store_true",
        help="Disable automatic face/license-plate blurring on exported alert snapshots and clips",
    )
    parser.add_argument(
        "--face-model",
        default=None,
        help="Optional YuNet ONNX face detector path for OpenCV FaceDetectorYN privacy blurring",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    s1_weights = args.stage1_weights or DEFAULT_STAGE1_WEIGHTS[bool(args.single_cls)]
    if not Path(s1_weights).is_file():
        parser.error(f"Stage 1 weights not found: {s1_weights}")
    if not args.stage2_ckpt and not args.allow_untrained:
        parser.error("--stage2-ckpt is required (or pass --allow-untrained for debugging)")

    sanitizer = (
        PrivacySanitizer(face_model_path=args.face_model)
        if args.face_model and not args.no_privacy_blur
        else None
    )
    notifiers: List[Callable[[Dict[str, Any]], None]] = []
    email_notifier = EmailAlertNotifier.from_env(
        smtp_host=args.smtp_host,
        to_addrs=args.email_to,
        from_addr=args.email_from,
        smtp_port=args.smtp_port,
        smtp_user=args.smtp_user,
        allow_insecure_smtp=args.allow_insecure_smtp,
        allow_private_smtp=args.allow_private_smtp,
        attach_snapshot=not args.email_no_attachment,
        require_privacy_blurred_attachment=not args.no_privacy_blur,
        min_severity=args.email_min_severity,
    )
    if email_notifier is not None:
        notifiers.append(email_notifier)

    dispatcher = AlertDispatcher(
        webhook_url=args.webhook_url,
        allow_insecure_webhook=args.allow_insecure_webhook,
        allow_private_webhook=args.allow_private_webhook,
        notifiers=notifiers,
        privacy_blur=not args.no_privacy_blur,
        privacy_sanitizer=sanitizer,
    )
    det = Stage1Detector(weights_path=s1_weights, single_cls=args.single_cls)
    ver = Stage2Verifier(
        model_name=args.stage2_model,
        checkpoint_path=args.stage2_ckpt,
        allow_untrained=args.allow_untrained,
    )
    pipe = AccidentDetectionPipeline(
        detector=det,
        verifier=ver,
        zones_path=args.zones,
        alert_dispatcher=dispatcher,
        confidence_threshold=args.conf_threshold,
        confirm_hits=args.confirm_hits,
        confirm_window=args.confirm_window,
        save_evidence_clips=args.save_evidence_clips,
    )
    try:
        out = pipe.process_video(args.source, camera_id=args.camera_id)
    finally:
        dispatcher.close()
    if email_notifier is not None:
        out["email_stats"] = email_notifier.stats()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
