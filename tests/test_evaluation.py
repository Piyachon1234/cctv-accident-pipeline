"""Automated tests for src/evaluation/benchmark.py covering Stage 2 metrics,
Thai Roadway Pool AUROC vs 0.959 reference, ablations, and report generation.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.common.constants import THAI_REFERENCE_AUROC
from src.evaluation.benchmark import (
    benchmark_stage2_model,
    compute_stage2_metrics,
    evaluate_thai_cross_domain,
    generate_comparison_report,
)


def test_stage2_metrics_and_benchmark_runner(tmp_path: Path) -> None:
    y_true = [0, 0, 0, 1, 2, 3, 4]
    y_probs = np.array(
        [
            [0.90, 0.05, 0.02, 0.02, 0.01],  # normal -> normal
            [0.85, 0.05, 0.05, 0.03, 0.02],  # normal -> normal
            [0.20, 0.70, 0.05, 0.03, 0.02],  # normal -> false alarm
            [0.05, 0.85, 0.05, 0.03, 0.02],
            [0.05, 0.05, 0.80, 0.05, 0.05],
            [0.05, 0.05, 0.05, 0.80, 0.05],
            [0.05, 0.05, 0.05, 0.05, 0.80],
        ]
    )
    m = compute_stage2_metrics(y_true, y_probs, n_bootstrap=50)
    assert m["accuracy"] == round(6 / 7, 5)
    assert m["false_alarm_rate_normal"] == round(1 / 3, 5)
    assert len(m["confusion_matrix"]) == 5
    assert len(m["confusion_matrix"][0]) == 5
    assert "ci_low" in m["macro_f1_95ci"]

    # Real benchmark_stage2_model execution on tiny synthetic test ImageFolder
    classes = [
        "0_normal_traffic",
        "1_rear_end",
        "2_curve_runoff",
        "3_left_turn_merge",
        "4_red_light_crash",
    ]
    rng = np.random.default_rng(7)
    for cls in classes:
        d = tmp_path / "test_crops" / cls
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(d / "sample.jpg"),
            rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8),
        )

    bench = benchmark_stage2_model(
        "shufflenet_v2_x2_0",
        test_dir=tmp_path / "test_crops",
        device="cpu",
        pretrained=False,
    )
    assert bench["samples_evaluated"] == 5
    assert bench["latency_ms_per_crop"] > 0
    assert bench["throughput_fps"] > 0


def test_thai_cross_domain_1245_frames_and_report_files(tmp_path: Path) -> None:
    # Simulate held-out Thai Roadway Surveillance Pool: 23 positives + 1,222 normal = 1,245
    y_true = [1] * 23 + [0] * 1222
    rng = np.random.default_rng(99)
    pos_scores = rng.uniform(0.65, 0.99, size=23)
    neg_scores = rng.uniform(0.01, 0.35, size=1222)
    # Inject 2 hard normal false alarms above 0.50
    neg_scores[0] = 0.72
    neg_scores[1] = 0.61
    scores = np.concatenate([pos_scores, neg_scores])

    meta = []
    for i in range(1245):
        meta.append(
            {
                "lighting_weather": ["day", "night", "rain_glare"][i % 3],
                "occlusion_ratio": 0.80 if i % 25 == 0 else 0.15,
            }
        )

    thai = evaluate_thai_cross_domain(
        frame_labels=y_true,
        frame_scores=scores,
        metadata=meta,
        score_threshold=0.50,
        total_video_hours=2.0,
        incident_detection_delays_sec=[0.3, 0.5, 0.4],
    )
    assert thai["total_frames"] == 1245
    assert thai["positive_frames"] == 23
    assert thai["normal_frames"] == 1222
    assert thai["reference_auroc"] == THAI_REFERENCE_AUROC
    assert thai["auroc"] > 0.99
    assert thai["false_alarms_count"] == 2
    assert thai["false_alarms_per_camera_hour"] == 1.0
    assert "day" in thai["ablations"]["lighting_weather"]
    assert "gt_0.70_stress" in thai["ablations"]["occlusion_bucket"]

    paths = generate_comparison_report(
        {
            "stage1": [
                {
                    "mode": "6_class",
                    "imgsz": 1280,
                    "mAP50": 0.82,
                    "mAP50_95": 0.61,
                    "precision": 0.84,
                    "recall": 0.79,
                    "fps": 42.0,
                }
            ],
            "stage2": [
                {
                    "model_name": "shufflenet_v2_x2_0",
                    "img_size": 224,
                    "accuracy": 0.92,
                    "macro_f1": 0.90,
                    "false_alarm_rate_normal": 0.02,
                    "pr_auc_accident": 0.96,
                    "ece": 0.03,
                    "latency_ms_per_crop": 4.2,
                    "throughput_fps": 238.0,
                    "memory_mb": 140.0,
                }
            ],
            "thai_cross_domain": thai,
        },
        output_dir=tmp_path / "reports",
    )
    assert Path(paths["markdown"]).exists()
    assert Path(paths["csv"]).exists()
    assert Path(paths["json"]).exists()
    md_text = Path(paths["markdown"]).read_text()
    assert "0.959" in md_text
    assert json.loads(Path(paths["json"]).read_text())["thai_cross_domain"]["total_frames"] == 1245


def test_render_annotated_detection_frame_and_jpeg_save(tmp_path: Path) -> None:
    from src.evaluation.export_detection_jpegs import (
        build_contact_sheet_jpeg,
        render_annotated_detection_frame,
    )
    from src.inference.tracker import Detection

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    dets = [
        Detection(bbox_xyxy=(40.0, 120.0, 200.0, 260.0), confidence=0.91, class_id=0),
        Detection(bbox_xyxy=(180.0, 140.0, 260.0, 250.0), confidence=0.84, class_id=1),
        Detection(bbox_xyxy=(420.0, 80.0, 600.0, 290.0), confidence=0.79, class_id=2),
    ]
    acc_events = [
        {
            "bbox_xyxy": [110.0, 125.0, 255.0, 260.0],
            "predicted_class": "3_left_turn_merge",
            "confidence": 0.88,
        }
    ]
    rendered = render_annotated_detection_frame(
        frame,
        detections=dets,
        accident_events=acc_events,
        meta={"lighting_weather": "day", "gt_accident_class": "3_left_turn_merge"},
    )
    assert rendered.shape[0] > frame.shape[0]
    assert rendered.shape[1] == frame.shape[1]

    out_jpg = tmp_path / "annotated_sample.jpg"
    assert cv2.imwrite(str(out_jpg), rendered)
    assert out_jpg.exists() and out_jpg.stat().st_size > 1000

    grid_jpg = build_contact_sheet_jpeg([rendered, rendered], tmp_path / "grid.jpg", cols=2, rows=1)
    assert grid_jpg.exists() and grid_jpg.stat().st_size > 1000


def test_stage2_ultralytics_style_confusion_matrices(tmp_path: Path) -> None:
    from src.evaluation.benchmark import save_stage2_confusion_matrices

    classes = [
        "0_normal_traffic",
        "1_rear_end",
        "2_curve_runoff",
        "3_left_turn_merge",
        "4_red_light_crash",
    ]
    cm = [
        [95, 2, 1, 2, 0],
        [1, 15, 2, 2, 0],
        [2, 1, 18, 3, 0],
        [3, 2, 2, 40, 1],
        [1, 0, 0, 2, 7],
    ]
    out = save_stage2_confusion_matrices(
        [
            {
                "model_name": "efficientnet_b7",
                "accuracy": 0.875,
                "macro_f1": 0.78,
                "false_alarm_rate_normal": 0.05,
                "samples_evaluated": 200,
                "class_names": classes,
                "confusion_matrix": cm,
            },
            {
                "model_name": "shufflenet_v2_x2_0",
                "accuracy": 0.86,
                "macro_f1": 0.75,
                "false_alarm_rate_normal": 0.04,
                "samples_evaluated": 200,
                "class_names": classes,
                "confusion_matrix": cm,
            },
        ],
        output_root=tmp_path / "stage2_cm",
    )
    assert Path(out["per_model"]["efficientnet_b7"]["raw"]["png"]).exists()
    assert Path(out["per_model"]["efficientnet_b7"]["normalized"]["png"]).exists()
    assert Path(out["per_model"]["efficientnet_b7"]["normalized"]["jpg"]).exists()
    assert Path(out["comparison"]["png"]).exists()
    assert Path(out["comparison"]["jpg"]).exists()


def test_stage2_f1_curves_and_all_stages_dashboard(tmp_path: Path) -> None:
    from src.evaluation.benchmark import (
        build_all_stages_f1_report_and_dashboard,
        compute_f1_confidence_curve,
        save_stage2_f1_curves,
    )

    classes = [
        "0_normal_traffic",
        "1_rear_end",
        "2_curve_runoff",
        "3_left_turn_merge",
        "4_red_light_crash",
    ]
    y_true = [0, 0, 1, 2, 3, 4]
    y_probs = np.array(
        [
            [0.92, 0.02, 0.02, 0.02, 0.02],
            [0.85, 0.05, 0.04, 0.04, 0.02],
            [0.05, 0.80, 0.05, 0.05, 0.05],
            [0.05, 0.05, 0.78, 0.07, 0.05],
            [0.04, 0.04, 0.06, 0.82, 0.04],
            [0.10, 0.05, 0.05, 0.10, 0.70],
        ]
    )
    curve = compute_f1_confidence_curve(y_true, y_probs, classes, num_thresholds=51)
    assert curve["best_all_classes_f1"] > 0.95
    assert len(curve["all_classes_f1_curve"]) == 51

    curves_out = save_stage2_f1_curves(
        {"efficientnet_b7": curve, "shufflenet_v2_x2_0": curve},
        output_root=tmp_path / "stage2_f1",
    )
    assert Path(curves_out["per_model"]["efficientnet_b7"]["png"]).exists()
    assert Path(curves_out["per_model"]["efficientnet_b7"]["jpg"]).exists()
    assert Path(curves_out["comparison"]["jpg"]).exists()

    m = compute_stage2_metrics(y_true, y_probs, class_names=classes, n_bootstrap=20)
    assert "weighted_f1" in m and "micro_f1" in m
    dash = build_all_stages_f1_report_and_dashboard(
        benchmark_results={
            "stage1": [
                {
                    "mode": "6_class",
                    "imgsz": 640,
                    "precision": 0.80,
                    "recall": 0.75,
                    "per_class": {"car": {"precision": 0.9, "recall": 0.85, "mAP50": 0.92}},
                }
            ],
            "stage2": [{"model_name": "efficientnet_b7", "samples_evaluated": 6, **m}],
        },
        stage2_curves_by_model={"efficientnet_b7": curve},
        e2e_results={
            "end_to_end_isolated_test": {
                "efficientnet_b7": {
                    "threshold_sweep": [
                        {"threshold": 0.35, "precision": 0.95, "recall": 0.90, "f1": 0.924},
                        {"threshold": 0.50, "precision": 0.97, "recall": 0.82, "f1": 0.889},
                    ],
                    "metrics": {
                        "ablations": {
                            "lighting_weather": {"day": {"count": 10, "positives": 5, "negatives": 5, "recall": 0.8, "far": 0.0}},
                            "occlusion_bucket": {"gt_0.70_stress": {"count": 2, "positives": 2, "negatives": 0, "recall": 0.5, "far": None}},
                        }
                    },
                }
            }
        },
        output_dir=tmp_path / "f1_out",
    )
    assert Path(dash["json"]).exists()
    assert Path(dash["markdown"]).exists()
    assert Path(dash["dashboard"]["jpg"]).exists()


def test_presentation_visualization_suite_generates_figures_and_html(tmp_path: Path) -> None:
    from src.evaluation.presentation_viz import generate_presentation_suite

    res = generate_presentation_suite(
        project_root=".",
        output_dir=tmp_path / "pres",
        save_pdf=False,
    )
    assert len(res["figures"]) == 6
    for fig_entry in res["figures"]:
        p = Path(fig_entry["png"])
        assert p.exists() and p.stat().st_size > 10_000
    html_p = Path(res["html_deck"])
    assert html_p.exists() and "data:image/png;base64," in html_p.read_text(encoding="utf-8")

