"""Compact publication-grade professor presentation figures (300 DPI PNG + PDF) & HTML deck."""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common.config import STAGE2_CLASS_NAMES

SHORT_CLS = ["0: Normal", "1: Rear-End", "2: Curve\nRun-Off", "3: Left-Turn", "4: Red-Light"]
COLORS = ["#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#6D28D9"]


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Path:
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(str(png), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(str(pdf), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png


def _fig_dataset_and_stage1(split_rep: Dict[str, Any], eval_rep: Dict[str, Any], out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    s2 = split_rep.get("stage2_counts", {})
    x = np.arange(len(STAGE2_CLASS_NAMES))
    w = 0.25
    for idx, (sp, col) in enumerate((("train", COLORS[0]), ("val", COLORS[1]), ("test", COLORS[2]))):
        vals = [int(s2.get(sp, {}).get(c, 0)) for c in STAGE2_CLASS_NAMES]
        ax1.bar(x + (idx - 1) * w, vals, width=w, label=sp.capitalize(), color=col)
    ax1.set_xticks(x); ax1.set_xticklabels(SHORT_CLS, fontsize=8.5)
    ax1.set_ylabel("Crops"); ax1.set_title("Leak-Free Stage 2 Dataset Splits", fontweight="bold")
    ax1.legend(); ax1.grid(axis="y", linestyle="--", alpha=0.4)

    s1 = eval_rep.get("stage1_test", {})
    keys = [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("mAP@0.5", "map50"), ("mAP@0.5:0.95", "map50_95")]
    vals = [float(s1.get(k, 0.0)) for _, k in keys]
    bars = ax2.bar([lbl for lbl, _ in keys], vals, color=COLORS)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, 1.05); ax2.set_title("Stage 1 YOLO26m Held-Out Test Performance", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    return _save_fig(fig, out_dir, "01_dataset_and_stage1")


def _fig_stage2_comparison(eval_rep: Dict[str, Any], out_dir: Path) -> Path:
    s2 = eval_rep.get("stage2_test", {})
    names = list(s2.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(names))
    w = 0.28
    accs = [s2[n]["full_test"]["accuracy"] for n in names]
    mf1s = [s2[n]["full_test"]["macro_f1"] for n in names]
    fars = [s2[n]["full_test"]["false_alarm_rate_normal"] * 100.0 for n in names]
    ax1.bar(x - w / 2, accs, w, label="Accuracy", color=COLORS[0])
    ax1.bar(x + w / 2, mf1s, w, label="Macro-F1", color=COLORS[1])
    for i, (a, f) in enumerate(zip(accs, mf1s)):
        ax1.text(i - w / 2, a + 0.015, f"{a:.3f}", ha="center", fontsize=8)
        ax1.text(i + w / 2, f + 0.015, f"{f:.3f}", ha="center", fontsize=8)
    ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 1.08); ax1.set_title("Stage 2 Accuracy & Macro-F1 (Held-Out Test)", fontweight="bold")
    ax1.legend(); ax1.grid(axis="y", linestyle="--", alpha=0.4)

    bars = ax2.bar(x, fars, color=COLORS[3])
    ax2.axhline(2.0, color="#111", linestyle="--", linewidth=1.2, label="2.0% FAR Target")
    for b, v in zip(bars, fars):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylabel("False Alarm Rate (%)"); ax2.set_title("Normal-Traffic False Alarm Rate (Lower is Better)", fontweight="bold")
    ax2.legend(); ax2.grid(axis="y", linestyle="--", alpha=0.4)
    return _save_fig(fig, out_dir, "02_stage2_model_comparison")


def _fig_confusion_and_per_class(eval_rep: Dict[str, Any], out_dir: Path) -> Path:
    ens = eval_rep["stage2_test"]["meta_stacker_ensemble"]["full_test"]
    cm = np.asarray(ens["confusion_matrix"], dtype=np.float64).T
    norm = np.divide(cm, np.maximum(cm.sum(axis=0, keepdims=True), 1.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))
    im = ax1.imshow(np.ma.masked_where(norm < 0.005, norm), cmap=plt.get_cmap("Blues").with_extremes(bad="white"), vmin=0, vmax=1)
    n = len(STAGE2_CLASS_NAMES)
    ax1.set_xticks(range(n)); ax1.set_yticks(range(n))
    ax1.set_xticklabels(SHORT_CLS, rotation=20, ha="right", fontsize=8.5)
    ax1.set_yticklabels(SHORT_CLS, fontsize=8.5)
    ax1.set_xlabel("True"); ax1.set_ylabel("Predicted"); ax1.set_title("Meta-Stacker Normalized Confusion Matrix", fontweight="bold")
    for i in range(n):
        for j in range(n):
            if norm[i, j] >= 0.005:
                ax1.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.55 else "#111")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    f1s = [ens["per_class_f1"][c] for c in STAGE2_CLASS_NAMES]
    bars = ax2.barh(SHORT_CLS, f1s, color=COLORS)
    for b, v in zip(bars, f1s):
        ax2.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")
    ax2.set_xlim(0, 1.12); ax2.invert_yaxis()
    ax2.set_xlabel("F1 Score"); ax2.set_title("Per-Class F1 Breakdown (Meta-Stacker)", fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    return _save_fig(fig, out_dir, "03_confusion_and_per_class_f1")


def _fig_leakage_and_calibration(eval_rep: Dict[str, Any], out_dir: Path) -> Path:
    s2 = eval_rep["stage2_test"]
    names = list(s2.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    eces = [s2[n]["full_test"]["ece"] for n in names]
    bars = ax1.bar(names, eces, color=COLORS[4])
    for b, v in zip(bars, eces):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("ECE"); ax1.set_title("Probability Calibration (ECE — Lower is Better)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    la = eval_rep.get("visual_leakage_audit", {})
    labels = ["Exact SHA-256\nCross-Split Dups", "Visual Near-Dup\nTest Frames", "Near-Identical\n(corr ≥ 0.92)"]
    counts = [int(la.get("exact_sha256_cross_split_duplicates", 0)), int(la.get("near_dup_test_frames_vs_train_val", 0)), int(la.get("near_identical_corr92_count", 0))]
    bars2 = ax2.bar(labels, counts, color=["#059669" if c == 0 else "#DC2626" for c in counts])
    for b, v in zip(bars2, counts):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.05, str(v), ha="center", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, max(3, max(counts) + 1))
    ax2.set_title("Cross-Split Leakage Audit (Normal + Flip)", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    return _save_fig(fig, out_dir, "04_calibration_and_leakage_audit")


def generate_presentation_suite(
    eval_report_path: str | Path = "logs/evaluation_report.json",
    split_report_path: str | Path = "logs/dataset_split_report.json",
    output_dir: str | Path = "logs/presentation_figures",
) -> Dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    eval_rep = json.loads(Path(eval_report_path).read_text(encoding="utf-8"))
    split_rep = json.loads(Path(split_report_path).read_text(encoding="utf-8")) if Path(split_report_path).exists() else {}

    figs = [
        ("Dataset & Stage 1 Detector", _fig_dataset_and_stage1(split_rep, eval_rep, out)),
        ("Stage 2 Cross-Model Comparison", _fig_stage2_comparison(eval_rep, out)),
        ("Confusion Matrix & Per-Class F1", _fig_confusion_and_per_class(eval_rep, out)),
        ("Calibration & Zero-Leakage Audit", _fig_leakage_and_calibration(eval_rep, out)),
    ]

    ens = eval_rep["stage2_test"]["meta_stacker_ensemble"]["full_test"]
    s1 = eval_rep.get("stage1_test", {})
    cards = [
        f"<div class='card'><h3>{html.escape(title)}</h3><img src='data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}'/></div>"
        for title, p in figs
    ]
    deck = f"""<!doctype html><html><head><meta charset='utf-8'><title>CCTV Accident Pipeline — Results</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;background:#f8fafc;color:#0f172a}}
.kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}}.box{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:14px}}
.box b{{font-size:1.5rem;color:#1d4ed8}}.card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:18px;margin:18px 0}}
img{{width:100%;height:auto;border-radius:6px}}</style></head><body>
<h1>Two-Stage CCTV Traffic Accident Detection — Verified Results</h1>
<p>Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | Zero-Leakage Retrained Models in <code>models/</code></p>
<div class='kpi'>
<div class='box'><div>Stage 1 mAP@0.5</div><b>{s1.get('map50', 0):.3f}</b></div>
<div class='box'><div>Stage 2 Accuracy</div><b>{ens['accuracy']:.2%}</b></div>
<div class='box'><div>Stage 2 Macro-F1</div><b>{ens['macro_f1']:.4f}</b></div>
<div class='box'><div>Normal FAR</div><b>{ens['false_alarm_rate_normal']:.2%}</b></div>
</div>{"".join(cards)}</body></html>"""
    html_p = out / "presentation_dashboard.html"
    html_p.write_text(deck, encoding="utf-8")
    return {"html": str(html_p), "figures": [str(p) for _, p in figs]}


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Generate professor presentation figures & HTML deck.")
    p.add_argument("--eval-report", default="logs/evaluation_report.json")
    p.add_argument("--split-report", default="logs/dataset_split_report.json")
    p.add_argument("--output-dir", default="logs/presentation_figures")
    args = p.parse_args()
    print(json.dumps(generate_presentation_suite(args.eval_report, args.split_report, args.output_dir), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
