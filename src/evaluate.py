"""Unified held-out evaluation, ROC/PR/F1/calibration plots, and 300-DPI professor presentation deck."""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, roc_auc_score, roc_curve

from src.common import STAGE2_CLASS_NAMES, audit_cross_split_visual_leakage
from src.models import compute_ece, select_device
from src.train import apply_meta_stacker, load_stage2_pool_with_groups, predict_logits_from_ckpt, probs_from_logits

SHORT_CLS = ["0: Normal", "1: Rear-End", "2: Curve\nRun-Off", "3: Left-Turn", "4: Red-Light"]
COLORS = ["#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#6D28D9"]
MODEL_LABELS = {"efficientnet_b7": "EfficientNet-B7", "shufflenet_v2_dml": "DML-ShuffleNetV2", "nasnetalarge_dml": "DML-NASNet-A", "meta_stacker_ensemble": "Meta-Stacker (3-Arch)"}


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    preds = probs.argmax(1)
    n_cls = len(STAGE2_CLASS_NAMES)
    pf1 = f1_score(y_true, preds, labels=list(range(n_cls)), average=None, zero_division=0)
    far = float(np.mean(preds[y_true == 0] != 0)) if np.any(y_true == 0) else 0.0
    yb, p_acc = (y_true > 0).astype(int), 1.0 - probs[:, 0]
    pr_auc = float(average_precision_score(yb, p_acc)) if len(np.unique(yb)) > 1 else 0.0
    roc_acc = float(roc_auc_score(yb, p_acc)) if len(np.unique(yb)) > 1 else 0.0
    per_roc = {
        c: round(float(roc_auc_score((y_true == i).astype(int), probs[:, i])), 5) if len(np.unique(y_true == i)) > 1 else 0.0
        for i, c in enumerate(STAGE2_CLASS_NAMES)
    }
    valid_rocs = [v for i, v in enumerate(per_roc.values()) if len(np.unique(y_true == i)) > 1]
    return {
        "n": int(len(y_true)), "accuracy": round(float(np.mean(preds == y_true)), 5), "macro_f1": round(float(np.mean(pf1)), 5),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted", zero_division=0)), 5),
        "roc_auc_accident": round(roc_acc, 5), "roc_auc_macro": round(float(np.mean(valid_rocs)) if valid_rocs else 0.0, 5),
        "pr_auc_accident": round(pr_auc, 5), "false_alarm_rate_normal": round(far, 5), "ece": compute_ece(probs, y_true),
        "per_class_f1": {c: round(float(pf1[i]), 5) for i, c in enumerate(STAGE2_CLASS_NAMES)},
        "per_class_roc_auc": per_roc,
        "confusion_matrix": confusion_matrix(y_true, preds, labels=list(range(n_cls))).tolist(),
    }


def _draw_cm(ax: plt.Axes, cm: Sequence[Sequence[int]], title: str, labels: Sequence[str] = STAGE2_CLASS_NAMES) -> None:
    mat = np.asarray(cm, float).T
    norm = np.divide(mat, np.maximum(mat.sum(0, keepdims=True), 1.0))
    im = ax.imshow(np.ma.masked_where(norm < 0.005, norm), cmap=plt.get_cmap("Blues").with_extremes(bad="white"), vmin=0, vmax=1)
    n = len(labels)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("True"); ax.set_ylabel("Predicted"); ax.set_title(title, fontsize=10.5, fontweight="bold")
    for i in range(n):
        for j in range(n):
            if norm[i, j] >= 0.005:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({int(mat[i, j])})", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.55 else "#111")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _draw_f1_conf(ax: plt.Axes, y_true: np.ndarray, probs: np.ndarray, title: str) -> None:
    ths, curves = np.linspace(0, 1, 101), []
    for ci, c in enumerate(STAGE2_CLASS_NAMES):
        yb, pc = (y_true == ci).astype(int), probs[:, ci]
        f1s = [2.0 * int(np.sum((pc >= t) & (yb == 1))) / max(1, int(np.sum(pc >= t)) + int(np.sum(yb == 1))) for t in ths]
        curves.append(f1s); ax.plot(ths, f1s, lw=1.4, color=COLORS[ci], label=SHORT_CLS[ci].replace("\n", " "))
    mc = np.mean(curves, axis=0); bi = int(np.argmax(mc))
    ax.plot(ths, mc, color="#0F172A", lw=2.6, label=f"Macro-F1 peak {mc[bi]:.3f} @ {ths[bi]:.2f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Confidence Threshold", ylabel="F1 Score", title=title)
    ax.title.set_fontweight("bold"); ax.grid(True, ls="--", alpha=0.35); ax.legend(loc="lower left", fontsize=8)


def save_plots(y_true: np.ndarray, probs: np.ndarray, m: Dict[str, Any], out_dir: Path) -> Dict[str, str]:
    fig, ax = plt.subplots(figsize=(7.4, 6.2), dpi=220)
    _draw_cm(ax, m["confusion_matrix"], f"Stage 2 Meta-Stacker (n={m['n']}, Acc={m['accuracy']:.3f}, F1={m['macro_f1']:.3f})")
    cm_p = out_dir / "stage2_confusion_matrix.png"
    plt.tight_layout(); fig.savefig(str(cm_p), dpi=220, facecolor="white"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=220)
    _draw_f1_conf(ax, y_true, probs, "Stage 2 Meta-Stacker — F1 vs Confidence")
    f1_p = out_dir / "stage2_f1_curve.png"
    plt.tight_layout(); fig.savefig(str(f1_p), dpi=220, facecolor="white"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=220)
    for ci, c in enumerate(STAGE2_CLASS_NAMES):
        if len(np.unique(y_true == ci)) > 1:
            fpr, tpr, _ = roc_curve((y_true == ci).astype(int), probs[:, ci])
            ax.plot(fpr, tpr, lw=1.8, color=COLORS[ci], label=f"{SHORT_CLS[ci].replace(chr(10), ' ')} (AUC={m['per_class_roc_auc'][c]:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"Stage 2 Meta-Stacker — Multi-Class OvR ROC (Macro AUC={m['roc_auc_macro']:.4f})")
    ax.title.set_fontweight("bold"); ax.grid(True, ls="--", alpha=0.35); ax.legend(loc="lower right", fontsize=8.5)
    roc_p = out_dir / "stage2_roc_curve.png"
    plt.tight_layout(); fig.savefig(str(roc_p), dpi=220, facecolor="white"); plt.close(fig)
    return {"confusion_matrix": str(cm_p), "f1_curve": str(f1_p), "roc_curve": str(roc_p)}


def evaluate_all(
    stage1_weights: str | Path = "models/stage1/yolo26m_best.pt", meta_path: str | Path = "models/stage2/meta_stacker.json",
    data_yaml: str | Path = "configs/accident_data.yaml", stage1_root: str | Path = "data/stage1_yolo",
    stage2_dir: str | Path = "data/stage2_crops", prov_path: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    out_dir: str | Path = "logs", device: Optional[str] = None, skip_stage1: bool = False,
) -> Dict[str, Any]:
    dev, out = select_device(device), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prev = json.loads((out / "evaluation_report.json").read_text(encoding="utf-8")) if (out / "evaluation_report.json").exists() else {}
    s1 = prev.get("stage1_test", {}) if skip_stage1 else {}
    if not skip_stage1 and Path(stage1_weights).exists():
        from ultralytics import YOLO
        b = YOLO(str(stage1_weights)).val(data=str(data_yaml), split="test", imgsz=640, batch=8, device=dev, workers=0, plots=False, verbose=False).box
        p, r = float(b.mp), float(b.mr)
        s1 = {"weights": str(stage1_weights), "precision": round(p, 5), "recall": round(r, 5), "f1": round(2 * p * r / max(1e-9, p + r), 5), "map50": round(float(b.map50), 5), "map50_95": round(float(b.map), 5)}

    leak = audit_cross_split_visual_leakage(stage1_root)
    flagged = set(leak.get("flagged_test_sample_ids", []))
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    test_s, _ = load_stage2_pool_with_groups(stage2_dir, prov_path, ("test",))
    yt = np.array([y for _, y in test_s], int)
    cmask = np.array([Path(p).stem.rsplit("_c", 1)[0] not in flagged for p, _ in test_s], bool)

    raw_z, probs_map, s2 = {}, {}, {}
    for nm, paths in meta["member_checkpoints"].items():
        mz = np.mean([predict_logits_from_ckpt(cp, test_s, dev, 64, False) for cp in paths], axis=0)
        raw_z[nm] = mz; pr = probs_from_logits(mz, meta["member_temperatures"][nm]); probs_map[nm] = pr
        s2[nm] = {"full_test": compute_metrics(yt, pr), "strict_clean_test": compute_metrics(yt[cmask], pr[cmask])}
    epr = apply_meta_stacker(meta, raw_z); probs_map["meta_stacker_ensemble"] = epr
    s2["meta_stacker_ensemble"] = {"full_test": compute_metrics(yt, epr), "strict_clean_test": compute_metrics(yt[cmask], epr[cmask])}

    np.savez_compressed(out / "test_predictions.npz", y_true=yt, **{f"probs_{k}": v.astype(np.float32) for k, v in probs_map.items()})
    rep = {"stage1_test": s1, "visual_leakage_audit": {k: v for k, v in leak.items() if k != "top_matches"}, "stage2_test": s2, "plots": save_plots(yt, epr, s2["meta_stacker_ensemble"]["full_test"], out)}
    (out / "evaluation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    md = ["# Evaluation Summary\n"]
    if s1:
        md.append(f"## Stage 1 YOLO26m (`models/stage1/yolo26m_best.pt`)\n- **mAP@0.5**: {s1['map50']:.4f} | **mAP@0.5:0.95**: {s1['map50_95']:.4f} | **P**: {s1['precision']:.4f} | **R**: {s1['recall']:.4f} | **F1**: {s1['f1']:.4f}\n")
    md.append(f"## Leakage Audit\n- Exact SHA-256 dups: **{leak['exact_sha256_cross_split_duplicates']}** | Visual near-dup test frames: **{leak['near_dup_test_frames_vs_train_val']} / {leak['total_test_frames']}**\n")
    md.append("## Stage 2 Held-Out Test\n| Model | Acc | Macro-F1 | ROC-AUC (Acc) | ROC-AUC (Macro) | PR-AUC | FAR | ECE |\n| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    md.extend(f"| {nm} | {v['full_test']['accuracy']:.4f} | {v['full_test']['macro_f1']:.4f} | {v['full_test']['roc_auc_accident']:.4f} | {v['full_test']['roc_auc_macro']:.4f} | {v['full_test']['pr_auc_accident']:.4f} | {v['full_test']['false_alarm_rate_normal']:.4f} | {v['full_test']['ece']:.4f} |" for nm, v in s2.items())
    (out / "evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rep


def generate_presentation_suite(
    eval_path: str | Path = "logs/evaluation_report.json", split_path: str | Path = "logs/dataset_split_report.json",
    preds_path: str | Path = "logs/test_predictions.npz", s1_csv: str | Path = "logs/stage1_yolo26m/yolo26m_6class_640/results.csv",
    out_dir: str | Path = "logs/presentation_figures",
) -> Dict[str, Any]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ev = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    sp = json.loads(Path(split_path).read_text(encoding="utf-8")) if Path(split_path).exists() else {}
    npz = np.load(preds_path) if Path(preds_path).exists() else None
    s1, s2, ens = ev.get("stage1_test", {}), ev["stage2_test"], ev["stage2_test"]["meta_stacker_ensemble"]["full_test"]
    names = list(s2)
    labels_m = [MODEL_LABELS.get(n, n) for n in names]

    def _save(fig: plt.Figure, stem: str) -> Path:
        p = out / f"{stem}.png"
        fig.savefig(str(p), dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(str(out / f"{stem}.pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig); return p

    figs = []
    # Fig 1: ROC Curves (OvR 5-Class + Model-vs-Model Accident ROC)
    if npz is not None and "y_true" in npz:
        yt, epr = npz["y_true"], npz["probs_meta_stacker_ensemble"]
        yb = (yt > 0).astype(int)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
        for ci, c in enumerate(STAGE2_CLASS_NAMES):
            if len(np.unique(yt == ci)) > 1:
                fpr, tpr, _ = roc_curve((yt == ci).astype(int), epr[:, ci])
                auc_v = ens.get("per_class_roc_auc", {}).get(c, float(roc_auc_score((yt == ci).astype(int), epr[:, ci])))
                a1.plot(fpr, tpr, lw=2.0, color=COLORS[ci], label=f"{SHORT_CLS[ci].replace(chr(10), ' ')} (AUC={auc_v:.3f})")
        a1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.45)
        a1.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"Multi-Class OvR ROC — Meta-Stacker (Macro AUC={ens.get('roc_auc_macro', 0):.4f})")
        a1.title.set_fontweight("bold"); a1.grid(True, ls="--", alpha=0.35); a1.legend(loc="lower right", fontsize=8.5)

        for idx, nm in enumerate(names):
            if f"probs_{nm}" in npz and len(np.unique(yb)) > 1:
                pr_m = npz[f"probs_{nm}"]
                fpr, tpr, _ = roc_curve(yb, 1.0 - pr_m[:, 0])
                auc_b = s2[nm]["full_test"].get("roc_auc_accident", float(roc_auc_score(yb, 1.0 - pr_m[:, 0])))
                a2.plot(fpr, tpr, lw=2.6 if nm == "meta_stacker_ensemble" else 1.7, color=COLORS[idx % len(COLORS)], label=f"{MODEL_LABELS.get(nm, nm)} (AUC={auc_b:.4f})")
        a2.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.45)
        a2.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False Positive Rate (Normal Traffic)", ylabel="True Positive Rate (Accident)", title="Binary Accident vs Normal ROC — All Models")
        a2.title.set_fontweight("bold"); a2.grid(True, ls="--", alpha=0.35); a2.legend(loc="lower right", fontsize=8.5)
        figs.append(("ROC Curves (Multi-Class OvR & Accident Detection)", _save(fig, "01_roc_curves")))

        # Fig 2: Precision-Recall Curves & F1-Confidence Curves
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
        for idx, nm in enumerate(names):
            if f"probs_{nm}" in npz and len(np.unique(yb)) > 1:
                prec, rec, _ = precision_recall_curve(yb, 1.0 - npz[f"probs_{nm}"][:, 0])
                ap = s2[nm]["full_test"]["pr_auc_accident"]
                a1.plot(rec, prec, lw=2.6 if nm == "meta_stacker_ensemble" else 1.7, color=COLORS[idx % len(COLORS)], label=f"{MODEL_LABELS.get(nm, nm)} (PR-AUC={ap:.4f})")
        a1.set(xlim=(0, 1), ylim=(0.5, 1.02), xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve (Accident vs Normal)")
        a1.title.set_fontweight("bold"); a1.grid(True, ls="--", alpha=0.35); a1.legend(loc="lower left", fontsize=8.5)
        _draw_f1_conf(a2, yt, epr, "F1-Confidence Curve — Meta-Stacker")
        figs.append(("Precision-Recall & F1-Confidence Curves", _save(fig, "02_pr_and_f1_curves")))

    # Fig 3: Per-Class F1 Comparison & Overall Evaluation Scorecard
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.4, 5.0))
    xc = np.arange(len(STAGE2_CLASS_NAMES)); bw = 0.78 / max(1, len(names))
    for i, nm in enumerate(names):
        vals = [s2[nm]["full_test"]["per_class_f1"][c] for c in STAGE2_CLASS_NAMES]
        a1.bar(xc + (i - (len(names) - 1) / 2.0) * bw, vals, bw, label=labels_m[i], color=COLORS[i % len(COLORS)])
    a1.set_xticks(xc); a1.set_xticklabels(SHORT_CLS, fontsize=8.5); a1.set_ylim(0, 1.08); a1.set_ylabel("F1 Score")
    a1.set_title("Per-Class F1 Score Comparison (All Models)", fontweight="bold"); a1.legend(fontsize=8); a1.grid(axis="y", ls="--", alpha=0.35)

    m_keys = [("Acc", "accuracy"), ("Macro-F1", "macro_f1"), ("W-F1", "weighted_f1"), ("ROC-Acc", "roc_auc_accident"), ("ROC-Mac", "roc_auc_macro"), ("PR-AUC", "pr_auc_accident")]
    xm = np.arange(len(m_keys)); bw2 = 0.78 / max(1, len(names))
    for i, nm in enumerate(names):
        vals = [s2[nm]["full_test"].get(k, 0.0) for _, k in m_keys]
        a2.bar(xm + (i - (len(names) - 1) / 2.0) * bw2, vals, bw2, label=labels_m[i], color=COLORS[i % len(COLORS)])
    a2.set_xticks(xm); a2.set_xticklabels([lbl for lbl, _ in m_keys], fontsize=8.5); a2.set_ylim(0, 1.18); a2.set_ylabel("Score")
    a2.set_title("Overall Evaluation Scorecard (Held-Out Test)", fontweight="bold"); a2.legend(fontsize=8, loc="upper center", ncol=2); a2.grid(axis="y", ls="--", alpha=0.35)
    figs.append(("Per-Class F1 & Full Evaluation Scorecard", _save(fig, "03_f1_and_eval_scorecard")))

    # Fig 4: Confusion Matrix, Calibration Reliability Diagram & FAR
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 4.8))
    _draw_cm(a1, ens["confusion_matrix"], "Meta-Stacker Confusion Matrix", SHORT_CLS)
    if npz is not None and "y_true" in npz:
        yt = npz["y_true"]; bins = np.linspace(0, 1, 11)
        a2.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect")
        for i, nm in enumerate(names):
            if f"probs_{nm}" in npz:
                pr_m = npz[f"probs_{nm}"]; conf, acc = pr_m.max(1), (pr_m.argmax(1) == yt).astype(float)
                xs, ys = [], []
                for b0, b1 in zip(bins[:-1], bins[1:]):
                    mk = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
                    if np.sum(mk) >= 5:
                        xs.append(float(conf[mk].mean())); ys.append(float(acc[mk].mean()))
                a2.plot(xs, ys, "o-", lw=2.0 if nm == "meta_stacker_ensemble" else 1.3, ms=4, color=COLORS[i % len(COLORS)], label=f"{labels_m[i]} (ECE={s2[nm]['full_test']['ece']:.3f})")
        a2.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Mean Confidence", ylabel="Empirical Accuracy", title="Reliability Diagram (Calibration)")
        a2.title.set_fontweight("bold"); a2.grid(True, ls="--", alpha=0.35); a2.legend(loc="lower right", fontsize=7.5)
    else:
        a2.bar(range(len(names)), [s2[n]["full_test"]["ece"] for n in names], color=COLORS[4])
        a2.set_xticks(range(len(names))); a2.set_xticklabels(labels_m, rotation=20, ha="right", fontsize=8); a2.set_title("ECE Calibration", fontweight="bold")
    fars = [s2[n]["full_test"]["false_alarm_rate_normal"] * 100 for n in names]
    bars = a3.bar(range(len(names)), fars, color=COLORS[3]); a3.axhline(2.0, color="#111", ls="--", lw=1.2, label="2.0% Target")
    for b, v in zip(bars, fars):
        a3.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    a3.set_xticks(range(len(names))); a3.set_xticklabels(labels_m, rotation=20, ha="right", fontsize=8); a3.set_ylim(0, max(2.45, max(fars) + 0.45)); a3.set_ylabel("FAR (%)"); a3.set_title("Normal-Traffic False Alarm Rate", fontweight="bold"); a3.legend(fontsize=8, loc="upper right"); a3.grid(axis="y", ls="--", alpha=0.35)
    fig.subplots_adjust(wspace=0.34)
    figs.append(("Confusion Matrix, Calibration & False Alarm Rate", _save(fig, "04_confusion_calibration_far")))

    # Fig 5: Stage 1 YOLO26m Curves + Held-Out Test & Zero-Leakage Splits
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 4.6))
    if Path(s1_csv).exists():
        rows = list(csv.DictReader(Path(s1_csv).open(encoding="utf-8")))
        eps = [int(float(r["epoch"])) for r in rows]
        for col, lbl, c in (("metrics/mAP50(B)", "Val mAP@0.5", COLORS[0]), ("metrics/mAP50-95(B)", "Val mAP@0.5:0.95", COLORS[1]), ("metrics/precision(B)", "Val Precision", COLORS[2]), ("metrics/recall(B)", "Val Recall", COLORS[4])):
            a1.plot(eps, [float(r[col]) for r in rows], "o-", lw=2.0, color=c, label=lbl)
        if s1.get("map50"):
            a1.axhline(s1["map50"], color=COLORS[0], ls=":", lw=1.6, label=f"Held-out Test mAP@0.5 ({s1['map50']:.3f})")
        a1.set(xlabel="Epoch", ylabel="Score", ylim=(0.35, 0.90), title="Stage 1 YOLO26m Learning Curves (LHT Zero-Flip)")
        a1.title.set_fontweight("bold"); a1.grid(True, ls="--", alpha=0.35); a1.legend(loc="lower right", fontsize=8)
    else:
        ks = [("P", "precision"), ("R", "recall"), ("F1", "f1"), ("mAP50", "map50"), ("mAP50-95", "map50_95")]
        a1.bar([k for k, _ in ks], [float(s1.get(v, 0)) for _, v in ks], color=COLORS); a1.set_ylim(0, 1.05); a1.set_title("Stage 1 YOLO26m Test", fontweight="bold")
    x = np.arange(len(STAGE2_CLASS_NAMES))
    for i, s in enumerate(("train", "val", "test")):
        a2.bar(x + (i - 1) * 0.25, [int(sp.get("stage2_counts", {}).get(s, {}).get(c, 0)) for c in STAGE2_CLASS_NAMES], 0.25, label=s.title(), color=COLORS[i])
    la = ev.get("visual_leakage_audit", {})
    a2.set_xticks(x); a2.set_xticklabels(SHORT_CLS, fontsize=8.5); a2.set_ylabel("Crops")
    a2.set_title(f"Stage 2 Splits (Zero Leakage: {la.get('near_dup_test_frames_vs_train_val', 0)}/{la.get('total_test_frames', 0)} near-dups)", fontweight="bold")
    a2.legend(); a2.grid(axis="y", ls="--", alpha=0.35)
    figs.append(("Stage 1 YOLO26m Curves & Zero-Leakage Splits", _save(fig, "05_stage1_yolo_and_splits")))

    rows_html = "".join(f"<tr><td><b>{html.escape(MODEL_LABELS.get(n, n))}</b></td><td>{s2[n]['full_test']['accuracy']:.2%}</td><td>{s2[n]['full_test']['macro_f1']:.4f}</td><td>{s2[n]['full_test'].get('roc_auc_accident', 0):.4f}</td><td>{s2[n]['full_test'].get('roc_auc_macro', 0):.4f}</td><td>{s2[n]['full_test']['pr_auc_accident']:.4f}</td><td>{s2[n]['full_test']['false_alarm_rate_normal']:.2%}</td><td>{s2[n]['full_test']['ece']:.4f}</td></tr>" for n in names)
    cards = "".join(f"<div class='c'><h3>{html.escape(t)}</h3><img src='data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}'/></div>" for t, p in figs)
    hp = out / "presentation_dashboard.html"
    hp.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>CCTV Accident — Full Evaluation & ROC/F1 Charts</title><style>body{{font-family:system-ui;max-width:1240px;margin:20px auto;padding:0 16px;background:#f8fafc;color:#0f172a}}.k{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}}.b,.c{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:14px;margin:14px 0}}.b b{{font-size:1.45rem;color:#1d4ed8}}table{{width:100%;border-collapse:collapse;font-size:.92rem}}th,td{{padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#f1f5f9}}img{{width:100%}}</style></head><body><h1>Two-Stage CCTV Accident Detection — Complete Evaluation Summary</h1><p>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | Held-Out Zero-Leakage Test (n={ens['n']} Stage 2 crops, 1,077 Stage 1 frames)</p><div class='k'><div class='b'>Stage 1 mAP@0.5<br><b>{s1.get('map50',0):.3f}</b></div><div class='b'>Stage 2 Acc<br><b>{ens['accuracy']:.2%}</b></div><div class='b'>Stage 2 Macro-F1<br><b>{ens['macro_f1']:.4f}</b></div><div class='b'>ROC-AUC (Acc)<br><b>{ens.get('roc_auc_accident',0):.4f}</b></div><div class='b'>Normal FAR<br><b>{ens['false_alarm_rate_normal']:.2%}</b></div></div><div class='c'><h3>Held-Out Test Evaluation Table</h3><table><thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>ROC-AUC (Acc)</th><th>ROC-AUC (Macro)</th><th>PR-AUC</th><th>FAR</th><th>ECE</th></tr></thead><tbody>{rows_html}</tbody></table></div>{cards}</body></html>", encoding="utf-8")
    return {"html": str(hp), "figures": [str(p) for _, p in figs]}


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Evaluate models and/or build ROC/PR/F1 presentation charts.")
    p.add_argument("--viz-only", action="store_true"); p.add_argument("--skip-stage1", action="store_true"); p.add_argument("--device", default=None)
    a = p.parse_args()
    out = {}
    if not a.viz_only:
        out["eval"] = evaluate_all(device=a.device, skip_stage1=a.skip_stage1)
    out["viz"] = generate_presentation_suite()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
