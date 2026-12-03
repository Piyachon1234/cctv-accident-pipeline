"""Unified held-out test evaluation, confusion/F1 plots, and 300-DPI professor presentation deck."""

from __future__ import annotations

import argparse
import base64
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
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from src.common import STAGE2_CLASS_NAMES, audit_cross_split_visual_leakage
from src.models import compute_ece, select_device
from src.train import apply_meta_stacker, load_stage2_pool_with_groups, predict_logits_from_ckpt, probs_from_logits

SHORT_CLS = ["0: Normal", "1: Rear-End", "2: Curve\nRun-Off", "3: Left-Turn", "4: Red-Light"]
COLORS = ["#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#6D28D9"]


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    preds = probs.argmax(1)
    pf1 = f1_score(y_true, preds, labels=list(range(len(STAGE2_CLASS_NAMES))), average=None, zero_division=0)
    far = float(np.mean(preds[y_true == 0] != 0)) if np.any(y_true == 0) else 0.0
    yb = (y_true > 0).astype(int)
    pr_auc = float(average_precision_score(yb, 1.0 - probs[:, 0])) if len(np.unique(yb)) > 1 else 0.0
    return {
        "n": int(len(y_true)), "accuracy": round(float(np.mean(preds == y_true)), 5), "macro_f1": round(float(np.mean(pf1)), 5),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted", zero_division=0)), 5), "pr_auc_accident": round(pr_auc, 5),
        "false_alarm_rate_normal": round(far, 5), "ece": compute_ece(probs, y_true),
        "per_class_f1": {c: round(float(pf1[i]), 5) for i, c in enumerate(STAGE2_CLASS_NAMES)},
        "confusion_matrix": confusion_matrix(y_true, preds, labels=list(range(len(STAGE2_CLASS_NAMES)))).tolist(),
    }


def _draw_cm(ax: plt.Axes, cm: Sequence[Sequence[int]], title: str, labels: Sequence[str] = STAGE2_CLASS_NAMES) -> None:
    mat = np.asarray(cm, float).T
    norm = np.divide(mat, np.maximum(mat.sum(0, keepdims=True), 1.0))
    im = ax.imshow(np.ma.masked_where(norm < 0.005, norm), cmap=plt.get_cmap("Blues").with_extremes(bad="white"), vmin=0, vmax=1)
    n = len(labels)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("True"); ax.set_ylabel("Predicted"); ax.set_title(title, fontsize=10.5, fontweight="bold")
    for i in range(n):
        for j in range(n):
            if norm[i, j] >= 0.005:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({int(mat[i, j])})", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.55 else "#111")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def save_plots(y_true: np.ndarray, probs: np.ndarray, m: Dict[str, Any], out_dir: Path) -> Dict[str, str]:
    fig, ax = plt.subplots(figsize=(7.4, 6.2), dpi=220)
    _draw_cm(ax, m["confusion_matrix"], f"Stage 2 Meta-Stacker (n={m['n']}, Acc={m['accuracy']:.3f}, F1={m['macro_f1']:.3f})")
    cm_p = out_dir / "stage2_confusion_matrix.png"
    plt.tight_layout(); fig.savefig(str(cm_p), dpi=220, facecolor="white"); plt.close(fig)

    ths, fig, ax = np.linspace(0, 1, 101), *plt.subplots(figsize=(8.0, 5.0), dpi=220)
    curves = []
    for ci, c in enumerate(STAGE2_CLASS_NAMES):
        yb, pc = (y_true == ci).astype(int), probs[:, ci]
        f1s = [2.0 * int(np.sum((pc >= t) & (yb == 1))) / max(1, int(np.sum(pc >= t)) + int(np.sum(yb == 1))) for t in ths]
        curves.append(f1s); ax.plot(ths, f1s, lw=1.4, label=c)
    mc = np.mean(curves, axis=0); bi = int(np.argmax(mc))
    ax.plot(ths, mc, color="blue", lw=2.6, label=f"all classes {mc[bi]:.2f} @ {ths[bi]:.2f}")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="F1", title="Stage 2 Meta-Stacker — F1 vs Confidence")
    ax.grid(True, ls="--", alpha=0.35); ax.legend(loc="lower left", fontsize=8.5)
    f1_p = out_dir / "stage2_f1_curve.png"
    plt.tight_layout(); fig.savefig(str(f1_p), dpi=220, facecolor="white"); plt.close(fig)
    return {"confusion_matrix": str(cm_p), "f1_curve": str(f1_p)}


def evaluate_all(
    stage1_weights: str | Path = "models/stage1/yolo26m_best.pt", meta_path: str | Path = "models/stage2/meta_stacker.json",
    data_yaml: str | Path = "configs/accident_data.yaml", stage1_root: str | Path = "data/stage1_yolo",
    stage2_dir: str | Path = "data/stage2_crops", prov_path: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    out_dir: str | Path = "logs", device: Optional[str] = None, skip_stage1: bool = False,
) -> Dict[str, Any]:
    dev, out = select_device(device), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s1 = {}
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

    raw_z, s2 = {}, {}
    for nm, paths in meta["member_checkpoints"].items():
        mz = np.mean([predict_logits_from_ckpt(cp, test_s, dev, 64, False) for cp in paths], axis=0)
        raw_z[nm] = mz; pr = probs_from_logits(mz, meta["member_temperatures"][nm])
        s2[nm] = {"full_test": compute_metrics(yt, pr), "strict_clean_test": compute_metrics(yt[cmask], pr[cmask])}
    epr = apply_meta_stacker(meta, raw_z)
    s2["meta_stacker_ensemble"] = {"full_test": compute_metrics(yt, epr), "strict_clean_test": compute_metrics(yt[cmask], epr[cmask])}

    rep = {"stage1_test": s1, "visual_leakage_audit": {k: v for k, v in leak.items() if k != "top_matches"}, "stage2_test": s2, "plots": save_plots(yt, epr, s2["meta_stacker_ensemble"]["full_test"], out)}
    (out / "evaluation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    md = ["# Evaluation Summary\n"]
    if s1:
        md.append(f"## Stage 1 YOLO26m (`models/stage1/yolo26m_best.pt`)\n- **mAP@0.5**: {s1['map50']:.4f} | **mAP@0.5:0.95**: {s1['map50_95']:.4f} | **P**: {s1['precision']:.4f} | **R**: {s1['recall']:.4f} | **F1**: {s1['f1']:.4f}\n")
    md.append(f"## Leakage Audit\n- Exact SHA-256 dups: **{leak['exact_sha256_cross_split_duplicates']}** | Visual near-dup test frames: **{leak['near_dup_test_frames_vs_train_val']} / {leak['total_test_frames']}**\n")
    md.append("## Stage 2 Held-Out Test\n| Model | Acc | Macro-F1 | PR-AUC | FAR | ECE |\n| :--- | ---: | ---: | ---: | ---: | ---: |")
    md.extend(f"| {nm} | {v['full_test']['accuracy']:.4f} | {v['full_test']['macro_f1']:.4f} | {v['full_test']['pr_auc_accident']:.4f} | {v['full_test']['false_alarm_rate_normal']:.4f} | {v['full_test']['ece']:.4f} |" for nm, v in s2.items())
    (out / "evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rep


def generate_presentation_suite(eval_path: str | Path = "logs/evaluation_report.json", split_path: str | Path = "logs/dataset_split_report.json", out_dir: str | Path = "logs/presentation_figures") -> Dict[str, Any]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    ev = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    sp = json.loads(Path(split_path).read_text(encoding="utf-8")) if Path(split_path).exists() else {}
    s1, s2, ens = ev.get("stage1_test", {}), ev["stage2_test"], ev["stage2_test"]["meta_stacker_ensemble"]["full_test"]
    names = list(s2)

    def _save(fig: plt.Figure, stem: str) -> Path:
        p = out / f"{stem}.png"
        fig.savefig(str(p), dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(str(out / f"{stem}.pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig); return p

    # Fig 1: Dataset splits & Stage 1 metrics
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    x = np.arange(len(STAGE2_CLASS_NAMES))
    for i, s in enumerate(("train", "val", "test")):
        a1.bar(x + (i - 1) * 0.25, [int(sp.get("stage2_counts", {}).get(s, {}).get(c, 0)) for c in STAGE2_CLASS_NAMES], 0.25, label=s.title(), color=COLORS[i])
    a1.set_xticks(x); a1.set_xticklabels(SHORT_CLS, fontsize=8.5); a1.set_title("Leak-Free Stage 2 Splits", fontweight="bold"); a1.legend(); a1.grid(axis="y", ls="--", alpha=0.4)
    ks = [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("mAP@0.5", "map50"), ("mAP@0.5:0.95", "map50_95")]
    a2.bar([k for k, _ in ks], [float(s1.get(v, 0)) for _, v in ks], color=COLORS); a2.set_ylim(0, 1.05); a2.set_title("Stage 1 YOLO26m Test", fontweight="bold"); a2.grid(axis="y", ls="--", alpha=0.4)
    f1 = _save(fig, "01_dataset_and_stage1")

    # Fig 2: Stage 2 Acc/F1 & FAR
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    xn = np.arange(len(names))
    a1.bar(xn - 0.16, [s2[n]["full_test"]["accuracy"] for n in names], 0.30, label="Accuracy", color=COLORS[0])
    a1.bar(xn + 0.16, [s2[n]["full_test"]["macro_f1"] for n in names], 0.30, label="Macro-F1", color=COLORS[1])
    a1.set_xticks(xn); a1.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5); a1.set_ylim(0, 1.08); a1.set_title("Stage 2 Held-Out Test", fontweight="bold"); a1.legend(); a1.grid(axis="y", ls="--", alpha=0.4)
    a2.bar(xn, [s2[n]["full_test"]["false_alarm_rate_normal"] * 100 for n in names], color=COLORS[3]); a2.axhline(2.0, color="#111", ls="--", label="2% Target")
    a2.set_xticks(xn); a2.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5); a2.set_ylabel("FAR (%)"); a2.set_title("Normal-Traffic False Alarm Rate", fontweight="bold"); a2.legend(); a2.grid(axis="y", ls="--", alpha=0.4)
    f2 = _save(fig, "02_stage2_model_comparison")

    # Fig 3: Confusion matrix & per-class F1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    _draw_cm(a1, ens["confusion_matrix"], "Meta-Stacker Confusion Matrix", SHORT_CLS)
    a2.barh(SHORT_CLS, [ens["per_class_f1"][c] for c in STAGE2_CLASS_NAMES], color=COLORS); a2.set_xlim(0, 1.1); a2.invert_yaxis(); a2.set_title("Per-Class F1 Breakdown", fontweight="bold"); a2.grid(axis="x", ls="--", alpha=0.4)
    f3 = _save(fig, "03_confusion_and_per_class_f1")

    # Fig 4: Calibration & leakage audit
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.2))
    a1.bar(xn, [s2[n]["full_test"]["ece"] for n in names], color=COLORS[4]); a1.set_xticks(xn); a1.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5); a1.set_title("Calibration ECE (Lower is Better)", fontweight="bold"); a1.grid(axis="y", ls="--", alpha=0.4)
    la = ev.get("visual_leakage_audit", {})
    cnts = [int(la.get("exact_sha256_cross_split_duplicates", 0)), int(la.get("near_dup_test_frames_vs_train_val", 0)), int(la.get("near_identical_corr92_count", 0))]
    a2.bar(["Exact SHA-256", "Visual Near-Dup", "Corr ≥ 0.92"], cnts, color=["#059669" if c == 0 else "#DC2626" for c in cnts]); a2.set_ylim(0, max(3, max(cnts) + 1)); a2.set_title("Cross-Split Leakage Audit", fontweight="bold"); a2.grid(axis="y", ls="--", alpha=0.4)
    f4 = _save(fig, "04_calibration_and_leakage_audit")

    figs = [("Dataset & Stage 1", f1), ("Stage 2 Comparison", f2), ("Confusion & Per-Class F1", f3), ("Calibration & Leakage", f4)]
    cards = "".join(f"<div class='c'><h3>{html.escape(t)}</h3><img src='data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}'/></div>" for t, p in figs)
    hp = out / "presentation_dashboard.html"
    hp.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>CCTV Accident Results</title><style>body{{font-family:system-ui;max-width:1180px;margin:20px auto;padding:0 16px;background:#f8fafc}}.k{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.b,.c{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:14px;margin:14px 0}}.b b{{font-size:1.5rem;color:#1d4ed8}}img{{width:100%}}</style></head><body><h1>Two-Stage CCTV Accident Detection — Verified Results</h1><p>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</p><div class='k'><div class='b'>Stage 1 mAP@0.5<br><b>{s1.get('map50',0):.3f}</b></div><div class='b'>Stage 2 Acc<br><b>{ens['accuracy']:.2%}</b></div><div class='b'>Stage 2 Macro-F1<br><b>{ens['macro_f1']:.4f}</b></div><div class='b'>Normal FAR<br><b>{ens['false_alarm_rate_normal']:.2%}</b></div></div>{cards}</body></html>", encoding="utf-8")
    return {"html": str(hp), "figures": [str(p) for _, p in figs]}


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Evaluate models and/or build professor presentation deck.")
    p.add_argument("--viz-only", action="store_true"); p.add_argument("--skip-stage1", action="store_true"); p.add_argument("--device", default=None)
    a = p.parse_args()
    out = {}
    if not a.viz_only:
        out["eval"] = evaluate_all(device=a.device, skip_stage1=a.skip_stage1)
    out["viz"] = generate_presentation_suite()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
