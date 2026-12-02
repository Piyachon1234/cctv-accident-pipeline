"""Unified Stage 1 + Stage 2 + Strict-Clean Leakage-Free evaluation, plots, and Markdown report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from src.common.config import STAGE2_CLASS_NAMES
from src.common.provenance import audit_cross_split_visual_leakage
from src.training.stage2_models import compute_ece, select_device
from src.training.stage2_train import (
    _probs_from_logits,
    apply_meta_stacker,
    load_stage2_pool_with_groups,
    predict_logits_from_ckpt,
)


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    preds = probs.argmax(axis=1)
    n_cls = len(STAGE2_CLASS_NAMES)
    per_f1 = f1_score(y_true, preds, labels=list(range(n_cls)), average=None, zero_division=0)
    norm_mask = y_true == 0
    far = float(np.mean(preds[norm_mask] != 0)) if np.any(norm_mask) else 0.0
    y_acc_bin = (y_true > 0).astype(int)
    p_acc = 1.0 - probs[:, 0]
    pr_auc = float(average_precision_score(y_acc_bin, p_acc)) if len(np.unique(y_acc_bin)) > 1 else 0.0
    cm = confusion_matrix(y_true, preds, labels=list(range(n_cls)))
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(np.mean(preds == y_true)), 5),
        "macro_f1": round(float(np.mean(per_f1)), 5),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted", zero_division=0)), 5),
        "pr_auc_accident": round(pr_auc, 5),
        "false_alarm_rate_normal": round(far, 5),
        "ece": compute_ece(probs, y_true),
        "per_class_f1": {c: round(float(per_f1[i]), 5) for i, c in enumerate(STAGE2_CLASS_NAMES)},
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(cm: Sequence[Sequence[int]], out_path: str | Path, title: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mat = np.asarray(cm, dtype=np.float64).T
    norm = np.divide(mat, np.maximum(mat.sum(axis=0, keepdims=True), 1.0))
    fig, ax = plt.subplots(figsize=(7.6, 6.6), dpi=220)
    im = ax.imshow(np.ma.masked_where(norm < 0.005, norm), cmap=plt.get_cmap("Blues").with_extremes(bad="white"), vmin=0, vmax=1)
    n = len(STAGE2_CLASS_NAMES)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(STAGE2_CLASS_NAMES, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(STAGE2_CLASS_NAMES, fontsize=9)
    ax.set_xlabel("True"); ax.set_ylabel("Predicted"); ax.set_title(title, fontsize=11, fontweight="bold")
    for i in range(n):
        for j in range(n):
            if norm[i, j] >= 0.005:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({int(mat[i, j])})", ha="center", va="center", fontsize=8.5, color="white" if norm[i, j] > 0.55 else "#111")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(str(p), dpi=220, facecolor="white")
    plt.close(fig)
    return str(p)


def save_f1_curve_plot(y_true: np.ndarray, probs: np.ndarray, out_path: str | Path, title: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ths = np.linspace(0.0, 1.0, 101)
    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=220)
    all_curves = []
    for ci, cname in enumerate(STAGE2_CLASS_NAMES):
        yb = (y_true == ci).astype(int)
        pc = probs[:, ci]
        f1s = []
        for t in ths:
            yp = (pc >= t).astype(int)
            tp = int(np.sum((yp == 1) & (yb == 1)))
            fp = int(np.sum((yp == 1) & (yb == 0)))
            fn = int(np.sum((yp == 0) & (yb == 1)))
            f1s.append((2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)
        all_curves.append(f1s)
        ax.plot(ths, f1s, linewidth=1.4, label=cname)
    mean_c = np.mean(all_curves, axis=0)
    bi = int(np.argmax(mean_c))
    ax.plot(ths, mean_c, color="blue", linewidth=2.8, label=f"all classes {mean_c[bi]:.2f} @ {ths[bi]:.2f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence"); ax.set_ylabel("F1"); ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35); ax.legend(loc="lower left", fontsize=8.5)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(str(p), dpi=220, facecolor="white")
    plt.close(fig)
    return str(p)


def evaluate_stage1(weights_path: str | Path = "models/stage1/yolo26m_best.pt", data_yaml: str | Path = "configs/accident_data.yaml", device: Optional[str] = None) -> Dict[str, Any]:
    from ultralytics import YOLO

    dev = select_device(device)
    model = YOLO(str(weights_path))
    res = model.val(data=str(data_yaml), split="test", imgsz=640, batch=8, device=dev, workers=0, plots=False, verbose=False)
    box = res.box
    p, r = float(box.mp), float(box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "weights": str(weights_path),
        "precision": round(p, 5),
        "recall": round(r, 5),
        "f1": round(f1, 5),
        "map50": round(float(box.map50), 5),
        "map50_95": round(float(box.map), 5),
    }


def evaluate_all(
    stage1_weights: str | Path = "models/stage1/yolo26m_best.pt",
    meta_stacker_path: str | Path = "models/stage2/meta_stacker.json",
    data_yaml: str | Path = "configs/accident_data.yaml",
    stage1_root: str | Path = "data/stage1_yolo",
    stage2_dir: str | Path = "data/stage2_crops",
    prov_path: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    output_dir: str | Path = "logs",
    device: Optional[str] = None,
    skip_stage1: bool = False,
) -> Dict[str, Any]:
    """Run full held-out test evaluation for Stage 1, all Stage 2 members, Meta-Stacker, and visual leakage audit."""
    dev = select_device(device)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    s1_metrics = {} if skip_stage1 or not Path(stage1_weights).exists() else evaluate_stage1(stage1_weights, data_yaml, dev)
    leak_audit = audit_cross_split_visual_leakage(stage1_root)
    flagged_ids = set(leak_audit.get("flagged_test_sample_ids", []))

    meta = json.loads(Path(meta_stacker_path).read_text(encoding="utf-8"))
    test_samples, _ = load_stage2_pool_with_groups(stage2_dir, prov_path, splits=("test",))
    y_test = np.array([y for _, y in test_samples], dtype=int)
    clean_mask = np.array([Path(p).stem.rsplit("_c", 1)[0] not in flagged_ids for p, _ in test_samples], dtype=bool)

    raw_logits_by_member: Dict[str, np.ndarray] = {}
    stage2_results: Dict[str, Any] = {}
    for nm, ckpt_list in meta["member_checkpoints"].items():
        fold_z = [predict_logits_from_ckpt(cp, test_samples, dev, batch_size=64, scale_temp=False) for cp in ckpt_list]
        mean_z = np.mean(fold_z, axis=0)
        raw_logits_by_member[nm] = mean_z
        probs = _probs_from_logits(mean_z, meta["member_temperatures"][nm])
        stage2_results[nm] = {
            "full_test": compute_classification_metrics(y_test, probs),
            "strict_clean_test": compute_classification_metrics(y_test[clean_mask], probs[clean_mask]),
        }

    ens_probs = apply_meta_stacker(meta, raw_logits_by_member)
    stage2_results["meta_stacker_ensemble"] = {
        "full_test": compute_classification_metrics(y_test, ens_probs),
        "strict_clean_test": compute_classification_metrics(y_test[clean_mask], ens_probs[clean_mask]),
    }

    ens_m = stage2_results["meta_stacker_ensemble"]["full_test"]
    cm_png = save_confusion_matrix_plot(
        ens_m["confusion_matrix"],
        out / "stage2_confusion_matrix.png",
        f"Stage 2 Meta-Stacker (n={ens_m['n']}, Acc={ens_m['accuracy']:.3f}, Macro-F1={ens_m['macro_f1']:.3f})",
    )
    f1_png = save_f1_curve_plot(y_test, ens_probs, out / "stage2_f1_curve.png", "Stage 2 Meta-Stacker — F1 vs Confidence")

    report = {
        "stage1_test": s1_metrics,
        "visual_leakage_audit": {k: v for k, v in leak_audit.items() if k != "top_matches"},
        "stage2_test": stage2_results,
        "plots": {"confusion_matrix": cm_png, "f1_curve": f1_png},
    }
    (out / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact Markdown summary
    md = ["# Evaluation Summary\n"]
    if s1_metrics:
        md.append(f"## Stage 1 YOLO26m (`models/stage1/yolo26m_best.pt`)\n- **mAP@0.5**: {s1_metrics['map50']:.4f} | **mAP@0.5:0.95**: {s1_metrics['map50_95']:.4f} | **P**: {s1_metrics['precision']:.4f} | **R**: {s1_metrics['recall']:.4f} | **F1**: {s1_metrics['f1']:.4f}\n")
    md.append(f"## Leakage Audit\n- Exact SHA-256 cross-split duplicates: **{leak_audit['exact_sha256_cross_split_duplicates']}**\n- Visual near-duplicate test frames vs train+val: **{leak_audit['near_dup_test_frames_vs_train_val']} / {leak_audit['total_test_frames']}**\n")
    md.append("## Stage 2 Held-Out Test (`models/stage2/`)\n| Model | Acc | Macro-F1 | PR-AUC | FAR | ECE |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
    for nm, res in stage2_results.items():
        m = res["full_test"]
        md.append(f"| {nm} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['pr_auc_accident']:.4f} | {m['false_alarm_rate_normal']:.4f} | {m['ece']:.4f} |")
    (out / "evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Evaluate Stage 1 + Stage 2 models on held-out test split.")
    p.add_argument("--stage1", default="models/stage1/yolo26m_best.pt")
    p.add_argument("--stage2-meta", default="models/stage2/meta_stacker.json")
    p.add_argument("--skip-stage1", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    print(json.dumps(evaluate_all(args.stage1, args.stage2_meta, device=args.device, skip_stage1=args.skip_stage1), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
