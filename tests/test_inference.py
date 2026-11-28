"""Automated tests for Stage 3 inference: ByteTrack velocity, ROI polygon rules,
Bangkok congestion guard, temporal confirmation, cooldown, and video pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from src.cleaning.auto_labeler import infer_overlap_impact_boxes
from src.cleaning.label_validator import YoloBox
from src.inference.alert_dispatcher import AlertDispatcher
from src.inference.pipeline import (
    AccidentDetectionPipeline,
    Stage1Detector,
    Stage2EnsembleVerifier,
    Stage2Verifier,
    TemporalConfirmationBuffer,
    weighted_box_fusion_detections,
)
from src.inference.roi_rules import AccidentRuleEvaluator, ZoneManager
from src.inference.tracker import Detection, SimpleByteTracker


def _create_zones_file(path: Path) -> Path:
    data = {
        "cameras": {
            "test_cam": {
                "fps_nominal": 10.0,
                "boundary_margin_px": 2.0,
                "Curve_Boundary_Zone": [[50, 50], [300, 50], [300, 300], [50, 300]],
                "Left_Turn_Merge_Zone": [[10, 320], [220, 320], [220, 460], [10, 460]],
                "Intersection_Conflict_Zone": [[340, 120], [580, 120], [580, 360], [340, 360]],
                "traffic_light_roi": [[380, 10], [540, 10], [540, 90], [380, 90]],
            }
        }
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_rear_end_rule_trigger_and_congestion_guard(tmp_path: Path) -> None:
    zm = ZoneManager(_create_zones_file(tmp_path / "zones.json"))
    evaluator = AccidentRuleEvaluator(zm)
    tracker = SimpleByteTracker()

    # Fast same-direction cars approaching, colliding (IoU > 0.15), and coming to a sudden stop
    tracker.update(
        [
            Detection((100, 100, 180, 150), 0.9, 0),
            Detection((220, 100, 300, 150), 0.9, 0),
        ],
        timestamp_sec=0.0,
    )
    tracker.update(
        [
            Detection((160, 100, 240, 150), 0.9, 0),
            Detection((240, 100, 320, 150), 0.9, 0),
        ],
        timestamp_sec=0.2,
    )
    tracker.update(
        [
            Detection((220, 100, 300, 150), 0.9, 0),
            Detection((250, 100, 330, 150), 0.9, 0),
        ],
        timestamp_sec=0.4,
    )
    # Stopped after impact (repeated motionless frames drop EMA velocity by >55%)
    for ts in (0.6, 0.8, 1.0):
        tracks = tracker.update(
            [
                Detection((222, 100, 302, 150), 0.9, 0),
                Detection((250, 100, 330, 150), 0.9, 0),
            ],
            timestamp_sec=ts,
        )
    hits = evaluator.evaluate_rear_end(tracks)
    assert len(hits) == 1
    assert hits[0].candidate_type == "1_rear_end"

    # Bangkok stop-and-go congestion guard: creeping slow cars overlapping must NOT trigger
    slow_tracker = SimpleByteTracker()
    slow_tracker.update(
        [
            Detection((100, 100, 200, 180), 0.9, 0),
            Detection((150, 100, 250, 180), 0.9, 0),
        ],
        timestamp_sec=0.0,
    )
    slow_tracks = slow_tracker.update(
        [
            Detection((101, 100, 201, 180), 0.9, 0),
            Detection((151, 100, 251, 180), 0.9, 0),
        ],
        timestamp_sec=1.0,
    )
    assert evaluator.evaluate_rear_end(slow_tracks) == []


def test_curve_runoff_left_turn_merge_and_red_light_rules(tmp_path: Path) -> None:
    zm = ZoneManager(_create_zones_file(tmp_path / "zones.json"))
    evaluator = AccidentRuleEvaluator(zm)
    tracker = SimpleByteTracker()

    # 2_curve_runoff: motorcycle inside Curve_Boundary_Zone then exiting outside AND tipping horizontal
    tracker.update([Detection((210, 150, 240, 220), 0.9, 1)], timestamp_sec=0.0)
    tracker.update([Detection((255, 160, 285, 230), 0.9, 1)], timestamp_sec=0.2)
    tracks_curve = tracker.update(
        [Detection((310, 180, 390, 220), 0.9, 1)], timestamp_sec=0.4
    )
    curve_hits = evaluator.evaluate_curve_runoff(tracks_curve, "test_cam")
    assert len(curve_hits) == 1
    assert curve_hits[0].rule_evidence["exited_curve_zone"] is True
    assert curve_hits[0].rule_evidence["rollover_or_fall_distortion"] is True

    # 3_left_turn_merge: impact inside Left_Turn_Merge_Zone
    merge_hits = evaluator.evaluate_left_turn_merge(
        tracks=[],
        impact_detections=[Detection((40, 350, 120, 420), 0.9, 5)],
        camera_id="test_cam",
    )
    assert len(merge_hits) == 1
    assert merge_hits[0].candidate_type == "3_left_turn_merge"

    # 4_red_light_crash: traffic_light_red inside ROI + intersection impact
    tl_det = Detection((420, 20, 460, 70), 0.95, 3)  # traffic_light_red
    imp_det = Detection((400, 200, 490, 280), 0.92, 5)
    red_hits = evaluator.evaluate_red_light_crash(
        tracks=[],
        impact_detections=[imp_det],
        all_detections=[tl_det, imp_det],
        timestamp_sec=1.0,
        camera_id="test_cam",
    )
    assert len(red_hits) == 1
    assert red_hits[0].candidate_type == "4_red_light_crash"


def test_temporal_confirmation_and_spatial_cooldown_debouncing(tmp_path: Path) -> None:
    buf = TemporalConfirmationBuffer(confirm_hits=2, confirm_window=3)
    assert buf.record_and_check("cam1", "1_rear_end", True) is False
    assert buf.record_and_check("cam1", "1_rear_end", False) is False
    assert buf.record_and_check("cam1", "1_rear_end", True) is True

    dispatcher = AlertDispatcher(
        alerts_log_path=tmp_path / "alerts.jsonl",
        snapshots_dir=tmp_path / "snaps",
        cooldown_seconds=30.0,
        spatial_grid_size=4,
    )
    frame = np.zeros((400, 400, 3), dtype=np.uint8)

    p1 = dispatcher.dispatch(frame, "cam1", "1_rear_end", 0.9, (10, 10, 60, 60), 1.0)
    assert p1 is not None
    # Duplicate in same spatial cell within 30s -> debounced
    p2 = dispatcher.dispatch(frame, "cam1", "1_rear_end", 0.92, (12, 12, 62, 62), 5.0)
    assert p2 is None
    # Different spatial quadrant (far bottom-right) -> NOT suppressed!
    p3 = dispatcher.dispatch(frame, "cam1", "1_rear_end", 0.88, (320, 320, 380, 380), 5.0)
    assert p3 is not None
    # Same cell after cooldown -> emitted
    p4 = dispatcher.dispatch(frame, "cam1", "1_rear_end", 0.91, (10, 10, 60, 60), 35.0)
    assert p4 is not None


def test_end_to_end_pipeline_video_emits_json_and_snapshot(tmp_path: Path) -> None:
    zones_file = _create_zones_file(tmp_path / "zones.json")
    video_path = tmp_path / "left_turn_crash.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (640, 480))
    rng = np.random.default_rng(123)
    for i in range(6):
        fr = rng.integers(30, 120, size=(480, 640, 3), dtype=np.uint8)
        cv2.rectangle(fr, (40 + i * 3, 350), (140 + i * 3, 430), (255, 255, 255), -1)
        writer.write(fr)
    writer.release()

    def mock_detector(frame_bgr: np.ndarray, ts: float) -> List[Detection]:
        # Emit an accident_impact inside Left_Turn_Merge_Zone
        return [Detection((40.0, 350.0, 150.0, 430.0), 0.95, 5)]

    def mock_verifier(crop_bgr: np.ndarray) -> Dict[str, float]:
        return {
            "0_normal_traffic": 0.05,
            "1_rear_end": 0.02,
            "2_curve_runoff": 0.02,
            "3_left_turn_merge": 0.89,
            "4_red_light_crash": 0.02,
        }

    dispatcher = AlertDispatcher(
        alerts_log_path=tmp_path / "alerts.jsonl",
        snapshots_dir=tmp_path / "snapshots",
        cooldown_seconds=30.0,
    )
    pipe = AccidentDetectionPipeline(
        detector=Stage1Detector(custom_detector=mock_detector),
        verifier=Stage2Verifier(custom_predictor=mock_verifier),
        zones_path=zones_file,
        alert_dispatcher=dispatcher,
        confidence_threshold=0.70,
        kfeavi_enabled=False,
        confirm_hits=2,
        confirm_window=3,
    )
    res = pipe.process_video(video_path, camera_id="test_cam")
    assert res["alerts_emitted"] == 1
    alert = res["alerts"][0]
    for key in (
        "timestamp",
        "camera_id",
        "accident_type",
        "confidence",
        "bbox",
        "saved_snapshot_path",
    ):
        assert key in alert
    assert alert["accident_type"] == "3_left_turn_merge"
    assert Path(alert["saved_snapshot_path"]).exists()
    assert (tmp_path / "alerts.jsonl").exists()


def test_multi_accident_wbf_ensemble_and_simultaneous_instances(tmp_path: Path) -> None:
    # 1. Connected-component overlap clusterer must find 2 disjoint crashes
    boxes = [
        YoloBox(0, 0.20, 0.30, 0.16, 0.16),
        YoloBox(0, 0.24, 0.32, 0.16, 0.16),  # overlaps box 0 on left side
        YoloBox(1, 0.78, 0.72, 0.16, 0.16),
        YoloBox(0, 0.82, 0.74, 0.16, 0.16),  # overlaps box 2 on right side
    ]
    clusters = infer_overlap_impact_boxes(boxes, img_w=640, img_h=480, min_iou=0.12)
    assert len(clusters) == 2
    assert all(c.class_id == 5 for c in clusters)

    # 2. WBF fuses duplicate multi-scale detections while keeping 2 distinct crashes separate
    scale_640 = [
        Detection((40.0, 350.0, 150.0, 430.0), 0.75, 5),
        Detection((410.0, 190.0, 520.0, 290.0), 0.70, 5),
    ]
    scale_1280 = [
        Detection((44.0, 352.0, 152.0, 432.0), 0.85, 5),
        Detection((414.0, 192.0, 524.0, 292.0), 0.88, 5),
    ]
    fused = weighted_box_fusion_detections([scale_640, scale_1280], iou_thr=0.55, impact_iou_thr=0.45)
    assert len(fused) == 2
    assert all(d.class_id == 5 for d in fused)

    # 3. Stage2EnsembleVerifier fuses probabilities across verifiers with weights
    v1 = Stage2Verifier(
        custom_predictor=lambda _: {
            "0_normal_traffic": 0.10,
            "1_rear_end": 0.60,
            "2_curve_runoff": 0.10,
            "3_left_turn_merge": 0.10,
            "4_red_light_crash": 0.10,
        }
    )
    v2 = Stage2Verifier(
        custom_predictor=lambda _: {
            "0_normal_traffic": 0.05,
            "1_rear_end": 0.75,
            "2_curve_runoff": 0.05,
            "3_left_turn_merge": 0.05,
            "4_red_light_crash": 0.10,
        }
    )
    ens = Stage2EnsembleVerifier([v1, v2], weights=[0.4, 0.6])
    ens_probs = ens.predict_probs(np.zeros((64, 64, 3), dtype=np.uint8))
    assert abs(sum(ens_probs.values()) - 1.0) < 1e-5
    assert max(ens_probs, key=ens_probs.get) == "1_rear_end"

    # 4. Pipeline detects & alerts BOTH simultaneous accidents in the same frames
    zones_file = _create_zones_file(tmp_path / "zones.json")
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)
    # Paint bright red on left crop and bright blue on right crop so mock verifier distinguishes them
    frame[330:450, 20:170] = (0, 0, 240)
    frame[170:310, 390:540] = (240, 0, 0)

    def multi_det(frame_bgr: np.ndarray, ts: float) -> List[Detection]:
        return [
            Detection((40.0, 350.0, 150.0, 430.0), 0.92, 5),   # Left_Turn_Merge_Zone
            Detection((410.0, 190.0, 520.0, 290.0), 0.94, 5),  # Intersection_Conflict_Zone
            Detection((420.0, 20.0, 460.0, 70.0), 0.95, 3),    # traffic_light_red
        ]

    def multi_ver(crop_bgr: np.ndarray) -> Dict[str, float]:
        # Left crop has high Red channel -> 3_left_turn_merge; Right has high Blue -> 4_red_light_crash
        if float(crop_bgr[:, :, 2].mean()) > float(crop_bgr[:, :, 0].mean()):
            return {
                "0_normal_traffic": 0.04,
                "1_rear_end": 0.02,
                "2_curve_runoff": 0.02,
                "3_left_turn_merge": 0.90,
                "4_red_light_crash": 0.02,
            }
        return {
            "0_normal_traffic": 0.04,
            "1_rear_end": 0.02,
            "2_curve_runoff": 0.02,
            "3_left_turn_merge": 0.02,
            "4_red_light_crash": 0.90,
        }

    dispatcher = AlertDispatcher(
        alerts_log_path=tmp_path / "multi_alerts.jsonl",
        snapshots_dir=tmp_path / "multi_snaps",
        cooldown_seconds=30.0,
    )
    pipe = AccidentDetectionPipeline(
        detector=Stage1Detector(custom_detector=multi_det),
        verifier=Stage2Verifier(custom_predictor=multi_ver),
        zones_path=zones_file,
        alert_dispatcher=dispatcher,
        confidence_threshold=0.70,
        kfeavi_enabled=False,
        confirm_hits=2,
        confirm_window=3,
    )
    res1 = pipe.process_frame(frame, timestamp_sec=0.0, camera_id="test_cam")
    assert res1["num_accidents_detected"] == 2
    assert len(res1["alerts"]) == 0  # waiting for confirm_hits=2
    res2 = pipe.process_frame(frame, timestamp_sec=0.2, camera_id="test_cam")
    assert res2["num_accidents_detected"] == 2
    assert set(res2["detected_accident_types"]) == {"3_left_turn_merge", "4_red_light_crash"}
    assert len(res2["accident_instances"]) == 2
    assert len(res2["alerts"]) == 2
