"""Unified held-out evaluation and single multi-page PDF report (ROC, PR, F1, Calibration, Stage 1)."""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, roc_auc_score, roc_curve

from src.common import STAGE2_CLASS_NAMES, audit_cross_split_visual_leakage
from src.models import compute_ece, select_device
from src.train import apply_meta_stacker, load_stage2_pool_with_groups, predict_logits_from_ckpt, probs_from_logits

SHORT_CLS = ["0: Normal", "1: Rear-End", "2: Curve\nRun-Off", "3: Left-Turn", "4: Red-Light"]  # ชื่อย่อ 5 คลาสสำหรับแสดงบนกราฟและตารางใน PDF
COLORS = ["#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#6D28D9"]  # ชุดสีหลัก 5 สีสำหรับแยกเส้น/แท่งของแต่ละคลาสและโมเดล
# แผนที่รหัสโมเดล -> ชื่อแสดงผลสวยงามในรายงาน PDF
MODEL_LABELS = {"efficientnet_b7": "EfficientNet-B7", "shufflenet_v2_dml": "DML-ShuffleNetV2", "nasnetalarge_dml": "DML-NASNet-A", "meta_stacker_ensemble": "Meta-Stacker (3-Arch)"}


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    preds, n_cls = probs.argmax(1), len(STAGE2_CLASS_NAMES)  # preds: คลาสที่ทำนายได้สูงสุด, n_cls: จำนวนคลาสทั้งหมด (5)
    pf1 = f1_score(y_true, preds, labels=list(range(n_cls)), average=None, zero_division=0)  # pf1: อาเรย์คะแนน F1 แยกรายคลาส
    far = float(np.mean(preds[y_true == 0] != 0)) if np.any(y_true == 0) else 0.0  # far: อัตราแจ้งเตือนผิดพลาดบนภาพจราจรปกติ
    yb, p_acc = (y_true > 0).astype(int), 1.0 - probs[:, 0]  # yb: เฉลยแบบไบนารี (0=ปกติ, 1=อุบัติเหตุ), p_acc: ความน่าจะเป็นรวมของการเกิดอุบัติเหตุ
    pr_auc = float(average_precision_score(yb, p_acc)) if len(np.unique(yb)) > 1 else 0.0  # pr_auc: พื้นที่ใต้กราฟ Precision-Recall (อุบัติเหตุ vs ปกติ)
    roc_acc = float(roc_auc_score(yb, p_acc)) if len(np.unique(yb)) > 1 else 0.0  # roc_acc: พื้นที่ใต้กราฟ ROC (อุบัติเหตุ vs ปกติ)
    # per_roc: ค่า ROC-AUC แบบ One-vs-Rest แยกรายคลาสทั้ง 5 คลาส
    per_roc = {c: round(float(roc_auc_score((y_true == i).astype(int), probs[:, i])), 5) if len(np.unique(y_true == i)) > 1 else 0.0 for i, c in enumerate(STAGE2_CLASS_NAMES)}
    valid_rocs = [v for i, v in enumerate(per_roc.values()) if len(np.unique(y_true == i)) > 1]  # valid_rocs: เฉพาะคลาสที่มีตัวอย่างครบสองฝั่งสำหรับเฉลี่ย Macro ROC-AUC
    return {
        "n": int(len(y_true)), "accuracy": round(float(np.mean(preds == y_true)), 5), "macro_f1": round(float(np.mean(pf1)), 5),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted", zero_division=0)), 5),
        "roc_auc_accident": round(roc_acc, 5), "roc_auc_macro": round(float(np.mean(valid_rocs)) if valid_rocs else 0.0, 5),
        "pr_auc_accident": round(pr_auc, 5), "false_alarm_rate_normal": round(far, 5), "ece": compute_ece(probs, y_true),
        "per_class_f1": {c: round(float(pf1[i]), 5) for i, c in enumerate(STAGE2_CLASS_NAMES)},
        "per_class_roc_auc": per_roc,
        "confusion_matrix": confusion_matrix(y_true, preds, labels=list(range(n_cls))).tolist(),
    }


def _draw_cm(ax: plt.Axes, cm: Sequence[Sequence[int]], title: str, labels: Sequence[str] = SHORT_CLS) -> None:
    mat = np.asarray(cm, float).T  # mat: สลับแกนให้แถว=Predicted และคอลัมน์=True
    norm = np.divide(mat, np.maximum(mat.sum(0, keepdims=True), 1.0))  # norm: สัดส่วนต่อคอลัมน์เฉลยจริง (0.0-1.0) สำหรับระบายสี heatmap
    im = ax.imshow(np.ma.masked_where(norm < 0.005, norm), cmap=plt.get_cmap("Blues").with_extremes(bad="white"), vmin=0, vmax=1)  # im: ออบเจ็กต์ภาพ heatmap
    n = len(labels)  # n: จำนวนคลาสบนแกน X/Y
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("True"); ax.set_ylabel("Predicted"); ax.set_title(title, fontsize=10.5, fontweight="bold")
    for i in range(n):
        for j in range(n):
            if norm[i, j] >= 0.005:
                ax.text(j, i, f"{norm[i, j]:.2f}\n({int(mat[i, j])})", ha="center", va="center", fontsize=8, color="white" if norm[i, j] > 0.55 else "#111")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _draw_f1_conf(ax: plt.Axes, y_true: np.ndarray, probs: np.ndarray, title: str) -> None:
    ths, curves = np.linspace(0, 1, 101), []  # ths: จุดเกณฑ์ความมั่นใจ 0.00-1.00 (101 จุด), curves: เส้นกราฟ F1 ของแต่ละคลาส
    for ci in range(len(STAGE2_CLASS_NAMES)):
        yb, pc = (y_true == ci).astype(int), probs[:, ci]  # yb: เฉลยคลาส ci (0/1), pc: ความน่าจะเป็นของคลาส ci
        f1s = [2.0 * int(np.sum((pc >= t) & (yb == 1))) / max(1, int(np.sum(pc >= t)) + int(np.sum(yb == 1))) for t in ths]  # f1s: ค่า F1 ณ แต่ละ threshold
        curves.append(f1s); ax.plot(ths, f1s, lw=1.4, color=COLORS[ci], label=SHORT_CLS[ci].replace("\n", " "))
    mc = np.mean(curves, axis=0); bi = int(np.argmax(mc))  # mc: เส้นเฉลี่ย Macro-F1, bi: ดัชนี threshold ที่ให้ Macro-F1 สูงสุด
    ax.plot(ths, mc, color="#0F172A", lw=2.6, label=f"Macro-F1 peak {mc[bi]:.3f} @ {ths[bi]:.2f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Confidence Threshold", ylabel="F1 Score", title=title)
    ax.title.set_fontweight("bold"); ax.grid(True, ls="--", alpha=0.35); ax.legend(loc="lower left", fontsize=8)


def evaluate_all(
    stage1_weights: str | Path = "models/stage1/yolo26m_best.pt", meta_path: str | Path = "models/stage2/meta_stacker.json",
    data_yaml: str | Path = "configs/accident_data.yaml", stage1_root: str | Path = "data/stage1_yolo",
    stage2_dir: str | Path = "data/stage2_crops", prov_path: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    out_dir: str | Path = "logs", device: Optional[str] = None, skip_stage1: bool = False,
) -> Dict[str, Any]:
    dev, out = select_device(device), Path(out_dir)  # dev: อุปกรณ์ประมวลผล, out: โฟลเดอร์เก็บรายงานผลเทส
    out.mkdir(parents=True, exist_ok=True)
    prev = json.loads((out / "evaluation_report.json").read_text(encoding="utf-8")) if (out / "evaluation_report.json").exists() else {}  # prev: รายงานเดิมกรณีข้ามการรัน Stage 1 ซ้ำ
    s1 = prev.get("stage1_test", {}) if skip_stage1 else {}  # s1: สรุปเมตริกของ Stage 1 บน held-out test
    if not skip_stage1 and Path(stage1_weights).exists():
        from ultralytics import YOLO
        b = YOLO(str(stage1_weights)).val(data=str(data_yaml), split="test", imgsz=640, batch=8, device=dev, workers=0, plots=False, verbose=False).box  # b: ผลเมตริกกรอบจาก YOLO val
        p, r = float(b.mp), float(b.mr)  # p/r: ค่า Precision และ Recall เฉลี่ยของ Stage 1
        s1 = {"weights": str(stage1_weights), "precision": round(p, 5), "recall": round(r, 5), "f1": round(2 * p * r / max(1e-9, p + r), 5), "map50": round(float(b.map50), 5), "map50_95": round(float(b.map), 5)}

    leak = audit_cross_split_visual_leakage(stage1_root)  # leak: ผลตรวจสอบการรั่วไหลของภาพข้าม split
    flagged = set(leak.get("flagged_test_sample_ids", []))  # flagged: เซตภาพ test ที่ใกล้เคียงกับ train/val (ควรว่าง)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))  # meta: คอนฟิก meta-stacker และพาธ checkpoint ทั้งหมด
    test_s, _ = load_stage2_pool_with_groups(stage2_dir, prov_path, ("test",))  # test_s: รายการภาพและเฉลยของชุด held-out test
    yt = np.array([y for _, y in test_s], int)  # yt: อาเรย์เฉลยจริงของชุด test
    cmask = np.array([Path(p).stem.rsplit("_c", 1)[0] not in flagged for p, _ in test_s], bool)  # cmask: mask กรองเฉพาะภาพที่ปลอดการรั่วไหล 100%

    raw_z, probs_map, s2 = {}, {}, {}  # raw_z: ค่าเฉลี่ย raw logits ต่อโมเดล, probs_map: ความน่าจะเป็นต่อโมเดล, s2: ผลเมตริก Stage 2 ทั้งหมด
    for nm, paths in meta["member_checkpoints"].items():
        mz = np.mean([predict_logits_from_ckpt(cp, test_s, dev, 64, False) for cp in paths], axis=0)  # mz: ค่าเฉลี่ย raw logits ข้าม 3 fold ของสถาปัตยกรรม nm
        raw_z[nm] = mz; pr = probs_from_logits(mz, meta["member_temperatures"][nm]); probs_map[nm] = pr  # pr: ความน่าจะเป็นหลัง calibrate ของโมเดล nm
        s2[nm] = {"full_test": compute_metrics(yt, pr), "strict_clean_test": compute_metrics(yt[cmask], pr[cmask])}
    epr = apply_meta_stacker(meta, raw_z); probs_map["meta_stacker_ensemble"] = epr  # epr: ความน่าจะเป็นสุดท้ายของ Meta-Stacker Ensemble
    s2["meta_stacker_ensemble"] = {"full_test": compute_metrics(yt, epr), "strict_clean_test": compute_metrics(yt[cmask], epr[cmask])}

    np.savez_compressed(out / "test_predictions.npz", y_true=yt, **{f"probs_{k}": v.astype(np.float32) for k, v in probs_map.items()})
    rep = {"stage1_test": s1, "visual_leakage_audit": {k: v for k, v in leak.items() if k != "top_matches"}, "stage2_test": s2}  # rep: รายงานสรุปทั้งหมดสำหรับบันทึก JSON
    (out / "evaluation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    md = ["# Evaluation Summary\n"]  # md: ลิสต์บรรทัดสรุปผลสำหรับเขียนไฟล์ Markdown
    if s1:
        md.append(f"## Stage 1 YOLO26m (`models/stage1/yolo26m_best.pt`)\n- **mAP@0.5**: {s1['map50']:.4f} | **mAP@0.5:0.95**: {s1['map50_95']:.4f} | **P**: {s1['precision']:.4f} | **R**: {s1['recall']:.4f} | **F1**: {s1['f1']:.4f}\n")
    md.append(f"## Leakage Audit\n- Exact SHA-256 dups: **{leak['exact_sha256_cross_split_duplicates']}** | Visual near-dup test frames: **{leak['near_dup_test_frames_vs_train_val']} / {leak['total_test_frames']}**\n")
    md.append("## Stage 2 Held-Out Test\n| Model | Acc | Macro-F1 | ROC-AUC (Acc) | ROC-AUC (Macro) | PR-AUC | FAR | ECE |\n| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    md.extend(f"| {nm} | {v['full_test']['accuracy']:.4f} | {v['full_test']['macro_f1']:.4f} | {v['full_test']['roc_auc_accident']:.4f} | {v['full_test']['roc_auc_macro']:.4f} | {v['full_test']['pr_auc_accident']:.4f} | {v['full_test']['false_alarm_rate_normal']:.4f} | {v['full_test']['ece']:.4f} |" for nm, v in s2.items())
    (out / "evaluation_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rep


def generate_pdf_report(
    eval_path: str | Path = "logs/evaluation_report.json", split_path: str | Path = "logs/dataset_split_report.json",
    preds_path: str | Path = "logs/test_predictions.npz", s1_csv: str | Path = "logs/stage1_yolo26m/yolo26m_6class_640/results.csv",
    pdf_path: str | Path = "logs/evaluation_report.pdf",
) -> str:
    """Export one clean multi-page vector PDF containing all evaluation tables & ROC/PR/F1/Calibration charts."""
    ev = json.loads(Path(eval_path).read_text(encoding="utf-8"))  # ev: ข้อมูลเมตริกจาก evaluation_report.json
    sp = json.loads(Path(split_path).read_text(encoding="utf-8")) if Path(split_path).exists() else {}  # sp: สถิติจำนวนข้อมูลแต่ละ split
    npz = np.load(preds_path) if Path(preds_path).exists() else None  # npz: ไฟล์ทำนายรายตัวอย่าง (y_true + probs) สำหรับพล็อต ROC/PR/Calibration
    # s1: เมตริก Stage 1, s2: เมตริก Stage 2 ทุกโมเดล, ens: เมตริกชุดเต็มของ Meta-Stacker Ensemble
    s1, s2, ens = ev.get("stage1_test", {}), ev["stage2_test"], ev["stage2_test"]["meta_stacker_ensemble"]["full_test"]
    names, labels_m = list(s2), [MODEL_LABELS.get(n, n) for n in s2]  # names/labels_m: รหัสโมเดลและชื่อแสดงผลในกราฟ
    la = ev.get("visual_leakage_audit", {})  # la: ผลตรวจสอบการรั่วไหลของข้อมูล
    out_p = Path(pdf_path); out_p.parent.mkdir(parents=True, exist_ok=True)  # out_p: พาธไฟล์ PDF ปลายทาง

    with PdfPages(str(out_p)) as pdf:  # pdf: ตัวเขียนไฟล์ PDF หลายหน้า
        # Page 1: Executive Summary & Full Metrics Table
        fig = plt.figure(figsize=(11.7, 8.3))  # fig: หน้ากระดาษ A4 แนวนอนสำหรับหน้าสรุป
        fig.text(0.06, 0.91, "Two-Stage CCTV Traffic Accident Detection — Evaluation Report", fontsize=17, fontweight="bold", color="#0F172A")
        fig.text(0.06, 0.87, f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  |  Zero-Leakage Held-Out Test (Stage 1: {la.get('total_test_frames', 0)} frames, Stage 2: {ens['n']} crops, Near-Dups: {la.get('near_dup_test_frames_vs_train_val', 0)})", fontsize=9.5, color="#475569")

        # kpis: การ์ดตัวชี้วัดหลัก 5 ค่าที่แสดงด้านบนของหน้าแรก
        kpis = [("Stage 1 mAP@0.5", f"{s1.get('map50', 0):.4f}"), ("Stage 2 Accuracy", f"{ens['accuracy']:.2%}"), ("Stage 2 Macro-F1", f"{ens['macro_f1']:.4f}"), ("ROC-AUC (Acc)", f"{ens.get('roc_auc_accident', 0):.4f}"), ("Normal FAR", f"{ens['false_alarm_rate_normal']:.2%}")]
        for i, (k, v) in enumerate(kpis):
            ax_k = fig.add_axes([0.06 + i * 0.18, 0.72, 0.165, 0.11])  # ax_k: กรอบการ์ด KPI แต่ละใบ
            ax_k.set_facecolor("#F8FAFC"); ax_k.set_xticks([]); ax_k.set_yticks([])
            for spine in ax_k.spines.values():
                spine.set_edgecolor("#CBD5E1")
            ax_k.text(0.5, 0.70, k, ha="center", va="center", fontsize=8.5, color="#475569")
            ax_k.text(0.5, 0.30, v, ha="center", va="center", fontsize=14, fontweight="bold", color="#1D4ED8")

        ax_t = fig.add_axes([0.06, 0.34, 0.88, 0.32]); ax_t.axis("off")  # ax_t: พื้นที่วางตารางเปรียบเทียบทุกโมเดล
        ax_t.set_title("Stage 2 Held-Out Test Comparison (All Architectures vs 3-Arch Meta-Stacker)", loc="left", fontsize=11.5, fontweight="bold", pad=8)
        cols = ["Model", "Accuracy", "Macro-F1", "Weighted-F1", "ROC-AUC (Acc)", "ROC-AUC (Macro)", "PR-AUC", "FAR", "ECE"]  # cols: หัวคอลัมน์ตารางที่ 1
        rows = [[MODEL_LABELS.get(n, n), f"{s2[n]['full_test']['accuracy']:.2%}", f"{s2[n]['full_test']['macro_f1']:.4f}", f"{s2[n]['full_test']['weighted_f1']:.4f}", f"{s2[n]['full_test'].get('roc_auc_accident', 0):.4f}", f"{s2[n]['full_test'].get('roc_auc_macro', 0):.4f}", f"{s2[n]['full_test']['pr_auc_accident']:.4f}", f"{s2[n]['full_test']['false_alarm_rate_normal']:.2%}", f"{s2[n]['full_test']['ece']:.4f}"] for n in names]  # rows: ข้อมูลแต่ละแถวในตาราง
        tbl = ax_t.table(cellText=rows, colLabels=cols, colWidths=[0.19, 0.09, 0.09, 0.11, 0.12, 0.13, 0.09, 0.09, 0.09], loc="center", cellLoc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1.0, 1.85)
        for (r_i, _), cell in tbl.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if r_i == 0:
                cell.set_facecolor("#1E293B"); cell.set_text_props(color="white", fontweight="bold")
            elif r_i == len(rows):
                cell.set_facecolor("#EFF6FF"); cell.set_text_props(fontweight="bold")

        ax_t2 = fig.add_axes([0.06, 0.08, 0.88, 0.20]); ax_t2.axis("off")  # ax_t2: พื้นที่วางตารางแยกรายคลาส
        ax_t2.set_title("Per-Class F1 & OvR ROC-AUC Breakdown (Meta-Stacker)  |  Stage 1 YOLO26m Test", loc="left", fontsize=11, fontweight="bold", pad=6)
        cols2 = ["Class"] + [c.replace("\n", " ") for c in SHORT_CLS]  # cols2: หัวคอลัมน์ตารางที่ 2
        rows2 = [  # rows2: ค่า F1 และ OvR ROC-AUC แยกรายคลาสของ Meta-Stacker
            ["F1 Score"] + [f"{ens['per_class_f1'][c]:.4f}" for c in STAGE2_CLASS_NAMES],
            ["OvR ROC-AUC"] + [f"{ens.get('per_class_roc_auc', {}).get(c, 0):.4f}" for c in STAGE2_CLASS_NAMES],
        ]
        t2 = ax_t2.table(cellText=rows2, colLabels=cols2, loc="center", cellLoc="center")
        t2.auto_set_font_size(False); t2.set_fontsize(8.8); t2.scale(1.0, 1.65)
        for (r_i, _), cell in t2.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if r_i == 0:
                cell.set_facecolor("#0F766E"); cell.set_text_props(color="white", fontweight="bold")
        fig.text(0.06, 0.03, f"Stage 1 YOLO26m Held-Out Test: Precision={s1.get('precision',0):.4f}  |  Recall={s1.get('recall',0):.4f}  |  F1={s1.get('f1',0):.4f}  |  mAP@0.5={s1.get('map50',0):.4f}  |  mAP@0.5:0.95={s1.get('map50_95',0):.4f}", fontsize=9, color="#334155")
        pdf.savefig(fig, facecolor="white"); plt.close(fig)

        # Page 2 & 3: ROC, PR, and F1-Confidence Curves (when test_predictions.npz is present)
        if npz is not None and "y_true" in npz:
            yt, epr = npz["y_true"], npz["probs_meta_stacker_ensemble"]  # yt: เฉลยชุด test, epr: ความน่าจะเป็นของ Meta-Stacker
            yb = (yt > 0).astype(int)  # yb: เฉลยแบบไบนารี (อุบัติเหตุ=1, ปกติ=0)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 5.2))  # a1/a2: กราฟซ้าย (Multi-class ROC) และขวา (Binary ROC)
            for ci, c in enumerate(STAGE2_CLASS_NAMES):
                if len(np.unique(yt == ci)) > 1:
                    fpr, tpr, _ = roc_curve((yt == ci).astype(int), epr[:, ci])  # fpr/tpr: อัตรา False Positive และ True Positive สำหรับเส้น ROC
                    a1.plot(fpr, tpr, lw=2.0, color=COLORS[ci], label=f"{SHORT_CLS[ci].replace(chr(10), ' ')} (AUC={ens.get('per_class_roc_auc', {}).get(c, 0):.3f})")
            a1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.45)
            a1.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"Multi-Class OvR ROC — Meta-Stacker (Macro AUC={ens.get('roc_auc_macro', 0):.4f})")
            a1.title.set_fontweight("bold"); a1.grid(True, ls="--", alpha=0.35); a1.legend(loc="lower right", fontsize=8.5)

            for i, nm in enumerate(names):
                if f"probs_{nm}" in npz and len(np.unique(yb)) > 1:
                    fpr, tpr, _ = roc_curve(yb, 1.0 - npz[f"probs_{nm}"][:, 0])
                    a2.plot(fpr, tpr, lw=2.6 if nm == "meta_stacker_ensemble" else 1.7, color=COLORS[i % len(COLORS)], label=f"{labels_m[i]} (AUC={s2[nm]['full_test'].get('roc_auc_accident', 0):.4f})")
            a2.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.45)
            a2.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False Positive Rate (Normal Traffic)", ylabel="True Positive Rate (Accident)", title="Binary Accident vs Normal ROC — All Models")
            a2.title.set_fontweight("bold"); a2.grid(True, ls="--", alpha=0.35); a2.legend(loc="lower right", fontsize=8.5)
            plt.tight_layout(); pdf.savefig(fig, facecolor="white"); plt.close(fig)

            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 5.2))  # a1/a2: กราฟซ้าย (PR Curve) และขวา (F1-Confidence)
            for i, nm in enumerate(names):
                if f"probs_{nm}" in npz and len(np.unique(yb)) > 1:
                    prec, rec, _ = precision_recall_curve(yb, 1.0 - npz[f"probs_{nm}"][:, 0])  # prec/rec: ค่า Precision และ Recall สำหรับวาด PR Curve
                    a1.plot(rec, prec, lw=2.6 if nm == "meta_stacker_ensemble" else 1.7, color=COLORS[i % len(COLORS)], label=f"{labels_m[i]} (PR-AUC={s2[nm]['full_test']['pr_auc_accident']:.4f})")
            a1.set(xlim=(0, 1), ylim=(0.5, 1.02), xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve (Accident vs Normal)")
            a1.title.set_fontweight("bold"); a1.grid(True, ls="--", alpha=0.35); a1.legend(loc="lower left", fontsize=8.5)
            _draw_f1_conf(a2, yt, epr, "F1-Confidence Curve — Meta-Stacker")
            plt.tight_layout(); pdf.savefig(fig, facecolor="white"); plt.close(fig)

        # Page 4: Per-Class F1 & Overall Evaluation Scorecard
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
        xc, bw = np.arange(len(STAGE2_CLASS_NAMES)), 0.78 / max(1, len(names))  # xc: ตำแหน่งคลาสแกน X, bw: ความกว้างแท่งกราฟ
        for i, nm in enumerate(names):
            a1.bar(xc + (i - (len(names) - 1) / 2.0) * bw, [s2[nm]["full_test"]["per_class_f1"][c] for c in STAGE2_CLASS_NAMES], bw, label=labels_m[i], color=COLORS[i % len(COLORS)])
        a1.set_xticks(xc); a1.set_xticklabels(SHORT_CLS, fontsize=8.5); a1.set_ylim(0, 1.12); a1.set_ylabel("F1 Score")
        a1.set_title("Per-Class F1 Score Comparison (All Models)", fontweight="bold"); a1.legend(fontsize=8); a1.grid(axis="y", ls="--", alpha=0.35)

        # m_keys: คู่ (ป้ายชื่อ, คีย์ JSON) ของ 6 เมตริกหลักใน Scorecard, xm: ตำแหน่งแกน X
        m_keys = [("Acc", "accuracy"), ("Macro-F1", "macro_f1"), ("W-F1", "weighted_f1"), ("ROC-Acc", "roc_auc_accident"), ("ROC-Mac", "roc_auc_macro"), ("PR-AUC", "pr_auc_accident")]
        xm = np.arange(len(m_keys))
        for i, nm in enumerate(names):
            a2.bar(xm + (i - (len(names) - 1) / 2.0) * bw, [s2[nm]["full_test"].get(k, 0.0) for _, k in m_keys], bw, label=labels_m[i], color=COLORS[i % len(COLORS)])
        a2.set_xticks(xm); a2.set_xticklabels([lbl for lbl, _ in m_keys], fontsize=8.5); a2.set_ylim(0, 1.18); a2.set_ylabel("Score")
        a2.set_title("Overall Evaluation Scorecard (Held-Out Test)", fontweight="bold"); a2.legend(fontsize=8, loc="upper center", ncol=2); a2.grid(axis="y", ls="--", alpha=0.35)
        plt.tight_layout(); pdf.savefig(fig, facecolor="white"); plt.close(fig)

        # Page 5: Confusion Matrix, Calibration Reliability Diagram & FAR
        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.0, 4.8))  # a1: Confusion Matrix, a2: Reliability Diagram, a3: กราฟ FAR
        _draw_cm(a1, ens["confusion_matrix"], "Meta-Stacker Confusion Matrix", SHORT_CLS)
        if npz is not None and "y_true" in npz:
            yt, bins = npz["y_true"], np.linspace(0, 1, 11)  # bins: ขอบแบ่ง 10 ช่วงความมั่นใจสำหรับวาด Reliability Diagram
            a2.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect")
            for i, nm in enumerate(names):
                if f"probs_{nm}" in npz:
                    pr_m = npz[f"probs_{nm}"]; conf, acc = pr_m.max(1), (pr_m.argmax(1) == yt).astype(float)  # pr_m: probs โมเดลนี้, conf/acc: ความมั่นใจและความถูกผิด
                    xs, ys = [], []  # xs/ys: พิกัด (ความมั่นใจเฉลี่ย, ความแม่นยำจริง) ของแต่ละช่วง bin
                    for b0, b1 in zip(bins[:-1], bins[1:]):
                        mk = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)  # mk: mask ตัวอย่างที่ตกในช่วง [b0, b1]
                        if np.sum(mk) >= 5:
                            xs.append(float(conf[mk].mean())); ys.append(float(acc[mk].mean()))
                    a2.plot(xs, ys, "o-", lw=2.0 if nm == "meta_stacker_ensemble" else 1.3, ms=4, color=COLORS[i % len(COLORS)], label=f"{labels_m[i]} (ECE={s2[nm]['full_test']['ece']:.3f})")
            a2.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Mean Confidence", ylabel="Empirical Accuracy", title="Reliability Diagram (Calibration)")
            a2.title.set_fontweight("bold"); a2.grid(True, ls="--", alpha=0.35); a2.legend(loc="lower right", fontsize=7.5)
        else:
            a2.bar(range(len(names)), [s2[n]["full_test"]["ece"] for n in names], color=COLORS[4])
            a2.set_xticks(range(len(names))); a2.set_xticklabels(labels_m, rotation=20, ha="right", fontsize=8); a2.set_title("ECE Calibration", fontweight="bold")
        fars = [s2[n]["full_test"]["false_alarm_rate_normal"] * 100 for n in names]  # fars: อัตราแจ้งเตือนผิดพลาด (%) ของแต่ละโมเดล
        bars = a3.bar(range(len(names)), fars, color=COLORS[3]); a3.axhline(2.0, color="#111", ls="--", lw=1.2, label="2.0% Target")
        for b, v in zip(bars, fars):
            a3.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
        a3.set_xticks(range(len(names))); a3.set_xticklabels(labels_m, rotation=20, ha="right", fontsize=8); a3.set_ylim(0, max(2.45, max(fars) + 0.45)); a3.set_ylabel("FAR (%)")
        a3.set_title("Normal-Traffic False Alarm Rate", fontweight="bold"); a3.legend(fontsize=8, loc="upper right"); a3.grid(axis="y", ls="--", alpha=0.35)
        fig.subplots_adjust(wspace=0.34); pdf.savefig(fig, facecolor="white", bbox_inches="tight"); plt.close(fig)

        # Page 6: Stage 1 YOLO26m Curves & Zero-Leakage Splits
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
        if Path(s1_csv).exists():
            rows = list(csv.DictReader(Path(s1_csv).open(encoding="utf-8")))  # rows: ข้อมูลแต่ละ epoch จากไฟล์ results.csv ของ YOLO
            eps = [int(float(r["epoch"])) for r in rows]  # eps: หมายเลข epoch บนแกน X
            for col, lbl, c in (("metrics/mAP50(B)", "Val mAP@0.5", COLORS[0]), ("metrics/mAP50-95(B)", "Val mAP@0.5:0.95", COLORS[1]), ("metrics/precision(B)", "Val Precision", COLORS[2]), ("metrics/recall(B)", "Val Recall", COLORS[4])):
                a1.plot(eps, [float(r[col]) for r in rows], "o-", lw=2.0, color=c, label=lbl)
            if s1.get("map50"):
                a1.axhline(s1["map50"], color=COLORS[0], ls=":", lw=1.6, label=f"Held-out Test mAP@0.5 ({s1['map50']:.3f})")
            a1.set(xlabel="Epoch", ylabel="Score", ylim=(0.35, 0.90), title="Stage 1 YOLO26m Learning Curves (LHT Zero-Flip)")
            a1.title.set_fontweight("bold"); a1.grid(True, ls="--", alpha=0.35); a1.legend(loc="lower right", fontsize=8)
        else:
            ks = [("P", "precision"), ("R", "recall"), ("F1", "f1"), ("mAP50", "map50"), ("mAP50-95", "map50_95")]  # ks: รายการเมตริก Stage 1 กรณีไม่มี CSV ราย epoch
            a1.bar([k for k, _ in ks], [float(s1.get(v, 0)) for _, v in ks], color=COLORS); a1.set_ylim(0, 1.05); a1.set_title("Stage 1 YOLO26m Test", fontweight="bold")
        x = np.arange(len(STAGE2_CLASS_NAMES))  # x: ตำแหน่งคลาสบนแกน X สำหรับกราฟสัดส่วนชุดข้อมูล
        for i, s in enumerate(("train", "val", "test")):
            a2.bar(x + (i - 1) * 0.25, [int(sp.get("stage2_counts", {}).get(s, {}).get(c, 0)) for c in STAGE2_CLASS_NAMES], 0.25, label=s.title(), color=COLORS[i])
        a2.set_xticks(x); a2.set_xticklabels(SHORT_CLS, fontsize=8.5); a2.set_ylabel("Crops")
        a2.set_title(f"Stage 2 Splits (Zero Leakage: {la.get('near_dup_test_frames_vs_train_val', 0)}/{la.get('total_test_frames', 0)} near-dups)", fontweight="bold")
        a2.legend(); a2.grid(axis="y", ls="--", alpha=0.35)
        plt.tight_layout(); pdf.savefig(fig, facecolor="white"); plt.close(fig)

    return str(out_p)


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Evaluate models and export single multi-page PDF report.")  # p: ตัวแยกพารามิเตอร์ CLI
    p.add_argument("--pdf-only", action="store_true"); p.add_argument("--skip-stage1", action="store_true"); p.add_argument("--device", default=None)
    a = p.parse_args()  # a: ค่าตัวเลือกที่รับเข้ามา
    out: Dict[str, Any] = {}  # out: ผลลัพธ์ JSON (eval และพาธไฟล์ PDF)
    if not a.pdf_only:
        out["eval"] = evaluate_all(device=a.device, skip_stage1=a.skip_stage1)
    out["pdf"] = generate_pdf_report()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
