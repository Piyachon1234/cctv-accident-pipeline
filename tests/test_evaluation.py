"""Tests for unified evaluation metrics, plot exports, and professor presentation deck."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.evaluation.evaluate import (
    compute_classification_metrics,
    save_confusion_matrix_plot,
    save_f1_curve_plot,
)
from src.evaluation.presentation_viz import generate_presentation_suite


def test_metrics_plots_and_presentation_deck(tmp_path: Path) -> None:
    y = np.array([0, 0, 0, 1, 2, 3, 4])
    probs = np.eye(5)[y] * 0.9 + 0.02
    probs = probs / probs.sum(axis=1, keepdims=True)
    m = compute_classification_metrics(y, probs)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["false_alarm_rate_normal"] == 0.0

    cm_p = save_confusion_matrix_plot(m["confusion_matrix"], tmp_path / "cm.png", "Test CM")
    f1_p = save_f1_curve_plot(y, probs, tmp_path / "f1.png", "Test F1")
    assert Path(cm_p).exists() and Path(f1_p).exists()

    eval_p = tmp_path / "eval.json"
    eval_p.write_text(json.dumps({
        "stage1_test": {"precision": 0.7, "recall": 0.75, "f1": 0.72, "map50": 0.71, "map50_95": 0.50},
        "visual_leakage_audit": {"exact_sha256_cross_split_duplicates": 0, "near_dup_test_frames_vs_train_val": 0, "near_identical_corr92_count": 0},
        "stage2_test": {"meta_stacker_ensemble": {"full_test": m}},
    }), encoding="utf-8")
    res = generate_presentation_suite(eval_p, tmp_path / "missing.json", tmp_path / "deck")
    assert Path(res["html"]).exists() and len(res["figures"]) == 4
