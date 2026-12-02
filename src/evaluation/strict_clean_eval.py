"""Strict-Clean Visual-Deduplicated Held-Out Test Evaluator.

Uses the pixel-level cross-split visual audit (dHash <= 4 and normalized pixel
correlation >= 0.85, normal and horizontal-flip orientations) from
``src.common.provenance`` to report side-by-side Stage 2 metrics on:
  1. Full held-out test set (all 2,162 crops from 523 disjoint video_ids)
  2. Strict-clean held-out test subset (excluding any test crop whose parent frame
     visually matches a train/val scene at dHash <= 4 & corr >= 0.85)

Proves transparently whether near-duplicate cross-source CCTV scenes inflate or
deflate reported model accuracy, Macro-F1, PR-AUC, and FAR.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from torchvision.datasets import ImageFolder

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.common.constants import STAGE2_CLASS_NAMES, get_project_root
from src.common.provenance import audit_cross_split_visual_leakage
from src.evaluation.benchmark import compute_stage2_metrics
from src.training.cv_tune import _resolve_sample_id


def run_strict_clean_evaluation(
    project_root: str | Path = ".",
    registry_path: str | Path = "logs/data_provenance_registry.json",
    output_path: str | Path = "logs/strict_clean_test_evaluation.json",
) -> Dict[str, Any]:
    """Compute side-by-side Full vs Strict-Clean Stage 2 test metrics across V5-CV and V6."""
    root = Path(project_root).resolve()
    reg_p = root / registry_path
    if reg_p.is_file():
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
        visual_audit = reg.get("visual_near_dup_audit")
    else:
        visual_audit = None

    if not visual_audit or not visual_audit.get("audited"):
        visual_audit = audit_cross_split_visual_leakage(root / "data/stage1_yolo")

    flagged_stems = set(visual_audit.get("flagged_test_sample_ids", []))

    manifest_p = root / "data/cleaned/manifest.jsonl"
    manifest_map = {
        str(rec["sample_id"]): rec
        for line in manifest_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for rec in [json.loads(line)]
    }

    test_ds = ImageFolder(str(root / "data/stage2_crops/test"))
    test_labels = np.array([y for _, y in test_ds.samples], dtype=int)
    clean_mask = np.array(
        [_resolve_sample_id(Path(p).name, manifest_map) not in flagged_stems for p, _ in test_ds.samples],
        dtype=bool,
    )

    # Load saved standard test probability predictions for all V5-CV and V6 models
    v5_dir = root / "logs/stage2_classifiers_v5_cv"
    v6_dir = root / "logs/stage2_cross_model_v6"

    models_probs: Dict[str, np.ndarray] = {}
    p_v5_s = np.load(v5_dir / "shufflenet_v2_x2_0/test_bag_probs.npy")
    p_v5_e = np.load(v5_dir / "efficientnet_b7/test_bag_probs.npy")
    v5_w = json.loads((v5_dir / "ensemble_config.json").read_text(encoding="utf-8"))["arch_weights"]
    p_v5_ens = v5_w[0] * p_v5_s + v5_w[1] * p_v5_e

    models_probs["v5_shufflenet_5fold"] = p_v5_s
    models_probs["v5_efficientnet_3fold"] = p_v5_e
    models_probs["v5_2arch_ensemble"] = p_v5_ens

    if (v6_dir / "meta_stacker_config.json").is_file():
        p_v6_s = np.load(v6_dir / "dml_shufflenet_v2_x2_0/test_bag_probs.npy")
        p_v6_n = np.load(v6_dir / "dml_nasnetalarge/test_bag_probs.npy")
        v6_cfg = json.loads((v6_dir / "meta_stacker_config.json").read_text(encoding="utf-8"))
        w6 = v6_cfg["blend_weights"]
        p_v6_ens = w6[0] * p_v6_s + w6[1] * p_v6_n + w6[2] * p_v5_e + w6[3] * p_v5_s
        models_probs["v6_dml_shufflenet_3fold"] = p_v6_s
        models_probs["v6_dml_nasnet_3fold"] = p_v6_n
        models_probs["v6_3arch_cross_model_ensemble"] = p_v6_ens

    results: Dict[str, Any] = {}
    for name, probs in models_probs.items():
        m_full = compute_stage2_metrics(test_labels, probs, class_names=STAGE2_CLASS_NAMES)
        m_clean = compute_stage2_metrics(
            test_labels[clean_mask], probs[clean_mask], class_names=STAGE2_CLASS_NAMES
        )
        results[name] = {
            "full_test": {
                "n": int(len(test_labels)),
                "accuracy": m_full["accuracy"],
                "macro_f1": m_full["macro_f1"],
                "weighted_f1": m_full["weighted_f1"],
                "pr_auc_accident": m_full["pr_auc_accident"],
                "false_alarm_rate_normal": m_full["false_alarm_rate_normal"],
                "ece": m_full["ece"],
                "per_class_f1": {c: m_full["per_class"][c]["f1"] for c in STAGE2_CLASS_NAMES},
            },
            "strict_clean_test": {
                "n": int(clean_mask.sum()),
                "accuracy": m_clean["accuracy"],
                "macro_f1": m_clean["macro_f1"],
                "weighted_f1": m_clean["weighted_f1"],
                "pr_auc_accident": m_clean["pr_auc_accident"],
                "false_alarm_rate_normal": m_clean["false_alarm_rate_normal"],
                "ece": m_clean["ece"],
                "per_class_f1": {c: m_clean["per_class"][c]["f1"] for c in STAGE2_CLASS_NAMES},
            },
            "delta_clean_minus_full": {
                "accuracy": round(m_clean["accuracy"] - m_full["accuracy"], 5),
                "macro_f1": round(m_clean["macro_f1"] - m_full["macro_f1"], 5),
                "false_alarm_rate_normal": round(
                    m_clean["false_alarm_rate_normal"] - m_full["false_alarm_rate_normal"], 5
                ),
            },
        }

    report = {
        "audit_criteria": {
            "dhash_threshold": visual_audit.get("dhash_threshold", 4),
            "corr_threshold": visual_audit.get("corr_threshold", 0.85),
            "checked_orientations": ["normal", "horizontal_flip"],
            "checked_against_splits": ["train", "val"],
        },
        "summary": {
            "exact_sha256_cross_split_duplicates": visual_audit.get("exact_sha256_cross_split_duplicates", 0),
            "total_stage1_test_frames": visual_audit.get("total_test_frames", 0),
            "flagged_near_dup_test_frames": len(flagged_stems),
            "total_stage2_test_crops": int(len(test_labels)),
            "removed_near_dup_test_crops": int((~clean_mask).sum()),
            "strict_clean_stage2_test_crops": int(clean_mask.sum()),
        },
        "models": results,
    }

    out_p = root / output_path
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Evaluate V5-CV and V6 models on strict-clean held-out test set.")
    parser.add_argument("--project-root", default=str(get_project_root()))
    parser.add_argument("--registry", default="logs/data_provenance_registry.json")
    parser.add_argument("--output", default="logs/strict_clean_test_evaluation.json")
    args = parser.parse_args()
    rep = run_strict_clean_evaluation(args.project_root, args.registry, args.output)
    print(json.dumps(rep["summary"], indent=2))
    for name, d in rep["models"].items():
        f = d["full_test"]
        c = d["strict_clean_test"]
        print(
            f"{name:30s} | FULL(n={f['n']}): Acc={f['accuracy']:.4f} MF1={f['macro_f1']:.4f} FAR={f['false_alarm_rate_normal']:.4f} | "
            f"CLEAN(n={c['n']}): Acc={c['accuracy']:.4f} MF1={c['macro_f1']:.4f} FAR={c['false_alarm_rate_normal']:.4f}"
        )


if __name__ == "__main__":  # pragma: no cover
    main()
