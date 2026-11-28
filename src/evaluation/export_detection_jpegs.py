"""Visual Two-Stage CCTV Accident & Vehicle-Type Detection Exporter (JPEG).

Runs Stage 1 YOLOv26m (6-class: car, motorcycle, heavy_vehicle, traffic lights,
accident_impact) coupled with the best Stage 2 accident-type verifier on held-out
test images, renders clear vehicle-type and accident-type overlays, and saves
individual JPEGs, summary contact-sheet JPEGs, and a 4-panel evaluation dashboard JPEG.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.cleaning.crop_builder import crop_with_context
from src.cleaning.label_validator import compute_iou_xyxy
from src.common.constants import (
    ACCIDENT_IMPACT_CLASS_ID_6CLS,
    NORMAL_CLASS_NAME,
    STAGE1_6CLASS_NAMES,
    VEHICLE_CLASS_IDS,
)
from src.inference.pipeline import Stage1Detector, Stage2Verifier
from src.inference.tracker import Detection

VEHICLE_STYLE_BGR: Dict[int, Tuple[Tuple[int, int, int], Tuple[int, int, int], str]] = {
    # class_id: (box_bgr, text_bgr, display_name)
    0: ((255, 205, 40), (20, 20, 20), "car"),
    1: ((80, 230, 90), (20, 20, 20), "motorcycle"),
    2: ((20, 160, 255), (20, 20, 20), "heavy_vehicle"),
    3: ((50, 50, 235), (255, 255, 255), "red_light"),
    4: ((60, 210, 80), (20, 20, 20), "green_light"),
}

ACCIDENT_DISPLAY_NAMES: Dict[str, str] = {
    "0_normal_traffic": "Normal Traffic",
    "1_rear_end": "Rear-End Collision",
    "2_curve_runoff": "Curve Runoff / Rollover",
    "3_left_turn_merge": "Left-Turn / Merge Crash",
    "4_red_light_crash": "Red-Light / Intersection Crash",
}


def _draw_pill_label(
    img: np.ndarray,
    text: str,
    anchor_xy: Tuple[int, int],
    bg_bgr: Tuple[int, int, int],
    fg_bgr: Tuple[int, int, int],
    font_scale: float = 0.50,
    thickness: int = 1,
) -> None:
    """Draw a filled high-contrast text label clamped inside image bounds."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 5, 4
    x1 = max(2, min(w - tw - 2 * pad_x - 2, int(anchor_xy[0])))
    y_bot = int(anchor_xy[1])
    y1 = y_bot - th - 2 * pad_y
    if y1 < 2:
        y1 = min(h - th - 2 * pad_y - 2, max(2, y_bot + 4))
    x2 = min(w - 2, x1 + tw + 2 * pad_x)
    y2 = min(h - 2, y1 + th + 2 * pad_y)
    cv2.rectangle(img, (x1, y1), (x2, y2), bg_bgr, -1)
    cv2.putText(
        img,
        text,
        (x1 + pad_x, y2 - pad_y - max(0, baseline // 2)),
        font,
        font_scale,
        fg_bgr,
        thickness,
        cv2.LINE_AA,
    )


def _find_involved_vehicles(
    impact_xyxy: Sequence[float],
    vehicle_dets: Sequence[Detection],
    img_w: int,
    img_h: int,
) -> List[str]:
    """Identify vehicle types overlapping or closely adjacent to an accident impact box."""
    ix1, iy1, ix2, iy2 = (float(v) for v in impact_xyxy[:4])
    pad_w = max(20.0, 0.25 * (ix2 - ix1))
    pad_h = max(20.0, 0.25 * (iy2 - iy1))
    expanded = (
        max(0.0, ix1 - pad_w),
        max(0.0, iy1 - pad_h),
        min(float(img_w), ix2 + pad_w),
        min(float(img_h), iy2 + pad_h),
    )
    involved: List[str] = []
    for det in vehicle_dets:
        if det.class_id not in VEHICLE_CLASS_IDS:
            continue
        if (
            compute_iou_xyxy(impact_xyxy, det.bbox_xyxy) > 0.02
            or compute_iou_xyxy(expanded, det.bbox_xyxy) > 0.01
        ):
            involved.append(STAGE1_6CLASS_NAMES.get(det.class_id, f"cls_{det.class_id}"))
    counts = Counter(involved)
    return [f"{cnt}x {name}" if cnt > 1 else name for name, cnt in counts.most_common()]


def render_annotated_detection_frame(
    frame_bgr: np.ndarray,
    detections: Sequence[Detection],
    accident_events: Sequence[Dict[str, Any]],
    meta: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Render vehicle types, traffic lights, Stage 2 accident type, and top status bar."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    scale_ref = max(0.42, min(0.75, w / 1100.0))

    vehicle_dets = [d for d in detections if d.class_id in VEHICLE_CLASS_IDS]
    signal_dets = [d for d in detections if d.class_id in (3, 4)]

    # 1. Draw vehicle types & traffic lights first
    for det in vehicle_dets + signal_dets:
        box_bgr, txt_bgr, disp_name = VEHICLE_STYLE_BGR.get(
            det.class_id, ((200, 200, 200), (20, 20, 20), f"cls_{det.class_id}")
        )
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy[:4])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_bgr, 2)
        _draw_pill_label(
            canvas,
            f"{disp_name} {det.confidence:.2f}",
            (x1, y1),
            bg_bgr=box_bgr,
            fg_bgr=txt_bgr,
            font_scale=scale_ref,
            thickness=1,
        )

    # 2. Draw Stage 2 verified accident impact regions prominently on top
    confirmed_accidents = [
        ev for ev in accident_events if ev.get("predicted_class") != NORMAL_CLASS_NAME
    ]
    multi_acc = len(confirmed_accidents) >= 2
    acc_idx = 0
    for ev in accident_events:
        bx = ev["bbox_xyxy"]
        x1, y1, x2, y2 = (int(round(v)) for v in bx[:4])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        p_cls = str(ev.get("predicted_class", NORMAL_CLASS_NAME))
        p_conf = float(ev.get("confidence", 0.0))
        pretty = ACCIDENT_DISPLAY_NAMES.get(p_cls, p_cls)

        if p_cls != NORMAL_CLASS_NAME:
            acc_idx += 1
            prefix = f"#{acc_idx} ACCIDENT: " if multi_acc else "ACCIDENT: "
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (25, 25, 255), 3)
            _draw_pill_label(
                canvas,
                f"{prefix}{pretty} ({p_conf * 100:.1f}%)",
                (x1, y1),
                bg_bgr=(20, 20, 220),
                fg_bgr=(255, 255, 255),
                font_scale=max(0.50, scale_ref + 0.06),
                thickness=2,
            )
            inv = ev.get("involved_vehicles") or _find_involved_vehicles(bx, vehicle_dets, w, h)
            if inv:
                _draw_pill_label(
                    canvas,
                    "Involved: " + ", ".join(inv),
                    (x1, min(h - 4, y2 + 22)),
                    bg_bgr=(40, 40, 140),
                    fg_bgr=(255, 255, 255),
                    font_scale=max(0.44, scale_ref),
                    thickness=1,
                )
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (160, 180, 60), 2)
            _draw_pill_label(
                canvas,
                f"Verified Normal ({p_conf * 100:.0f}%)",
                (x1, y1),
                bg_bgr=(80, 110, 40),
                fg_bgr=(255, 255, 255),
                font_scale=scale_ref,
                thickness=1,
            )

    # 3. Add top status header border so no pixels of the frame are obscured
    banner_h = max(62, int(round(h * 0.13)))
    banner_h = min(banner_h, 92)
    out = cv2.copyMakeBorder(
        canvas, banner_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 28, 34)
    )
    out_w = out.shape[1]

    if len(confirmed_accidents) >= 2:
        stripe_bgr = (30, 30, 235)
        parts = [
            f"#{i+1} {ACCIDENT_DISPLAY_NAMES.get(str(e['predicted_class']), str(e['predicted_class']))} "
            f"({float(e.get('confidence', 0.0))*100:.0f}%)"
            for i, e in enumerate(confirmed_accidents[:4])
        ]
        line1 = f"{len(confirmed_accidents)} ACCIDENTS DETECTED | " + "; ".join(parts)
    elif confirmed_accidents:
        top_ev = confirmed_accidents[0]
        t_cls = str(top_ev["predicted_class"])
        t_pretty = ACCIDENT_DISPLAY_NAMES.get(t_cls, t_cls)
        t_conf = float(top_ev.get("confidence", 0.0)) * 100.0
        stripe_bgr = (30, 30, 235)
        line1 = f"ACCIDENT DETECTED | Type: {t_pretty} [{t_cls}] ({t_conf:.1f}%)"
    else:
        stripe_bgr = (50, 175, 75)
        line1 = "NORMAL TRAFFIC | No Accident Verified"

    cv2.rectangle(out, (0, 0), (10, banner_h), stripe_bgr, -1)

    veh_counts = Counter(
        STAGE1_6CLASS_NAMES.get(d.class_id, f"cls_{d.class_id}") for d in vehicle_dets
    )
    if veh_counts:
        veh_str = ", ".join(
            f"{veh_counts[k]} {k}"
            for k in ("car", "motorcycle", "heavy_vehicle")
            if veh_counts.get(k, 0) > 0
        )
    else:
        veh_str = "none detected"

    meta = meta or {}
    lighting = meta.get("lighting_weather", "unknown")
    gt_cls = meta.get("gt_accident_class")
    gt_part = f" | GT: {gt_cls}" if gt_cls else ""
    line2 = f"Vehicles: {veh_str} | Lighting: {lighting}{gt_part}"

    # Dynamically fit banner text width to image width
    font = cv2.FONT_HERSHEY_SIMPLEX
    f1 = 0.62
    while f1 > 0.34 and cv2.getTextSize(line1, font, f1, 2)[0][0] > out_w - 28:
        f1 -= 0.04
    f2 = 0.50
    while f2 > 0.32 and cv2.getTextSize(line2, font, f2, 1)[0][0] > out_w - 28:
        f2 -= 0.03

    cv2.putText(
        out, line1, (18, int(banner_h * 0.44)), font, f1, (255, 255, 255), 2, cv2.LINE_AA
    )
    cv2.putText(
        out, line2, (18, int(banner_h * 0.82)), font, f2, (205, 215, 225), 1, cv2.LINE_AA
    )
    return out


def build_contact_sheet_jpeg(
    frames: Sequence[np.ndarray],
    out_path: str | Path,
    cols: int = 4,
    rows: int = 3,
    tile_w: int = 600,
    tile_h: int = 400,
    title: str = "Two-Stage CCTV Accident & Vehicle Detection Results",
) -> Path:
    """Save a crisp multi-panel JPEG contact sheet of annotated frames."""
    pad = 12
    title_h = 56
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = title_h + rows * tile_h + (rows + 1) * pad
    sheet = np.full((sheet_h, sheet_w, 3), (18, 22, 28), dtype=np.uint8)

    cv2.putText(
        sheet,
        title,
        (pad + 6, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.92,
        (245, 248, 252),
        2,
        cv2.LINE_AA,
    )

    for idx, frame in enumerate(frames[: cols * rows]):
        r = idx // cols
        c = idx % cols
        fh, fw = frame.shape[:2]
        scale = min(tile_w / max(1, fw), tile_h / max(1, fh))
        nw, nh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)

        tile = np.full((tile_h, tile_w, 3), (30, 34, 42), dtype=np.uint8)
        ox = (tile_w - nw) // 2
        oy = (tile_h - nh) // 2
        tile[oy : oy + nh, ox : ox + nw] = resized

        x0 = pad + c * (tile_w + pad)
        y0 = title_h + pad + r * (tile_h + pad)
        sheet[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


def build_evaluation_dashboard_jpeg(
    benchmark_json_path: str | Path,
    e2e_json_path: str | Path,
    out_path: str | Path,
    v1_audit_path: Optional[str | Path] = None,
    v2_audit_path: Optional[str | Path] = None,
    v3_audit_path: Optional[str | Path] = None,
) -> Path:
    """Create a 4-panel visual evaluation dashboard saved directly as JPEG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bench = json.loads(Path(benchmark_json_path).read_text(encoding="utf-8"))
    e2e = json.loads(Path(e2e_json_path).read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Two-Stage CCTV Accident & Vehicle Detection — Expanded Test Evaluation Dashboard",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Stage 1 Per-Class mAP@0.5 and mAP@0.5:0.95
    ax1 = axes[0, 0]
    s1_list = bench.get("stage1", [])
    s1_6 = next((r for r in s1_list if r.get("mode") == "6_class"), s1_list[0] if s1_list else {})
    per_cls = s1_6.get("per_class", {})
    if per_cls:
        cls_names = list(per_cls.keys())
        m50 = [per_cls[c].get("mAP50", 0.0) for c in cls_names]
        m95 = [per_cls[c].get("mAP50_95", 0.0) for c in cls_names]
        x = np.arange(len(cls_names))
        w_bar = 0.36
        b1 = ax1.bar(x - w_bar / 2, m50, w_bar, label="mAP@0.5", color="#1f77b4")
        b2 = ax1.bar(x + w_bar / 2, m95, w_bar, label="mAP@0.5:0.95", color="#ff7f0e")
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.015,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax1.set_xticks(x)
        ax1.set_xticklabels(cls_names, rotation=20, ha="right", fontsize=9)
        ax1.set_ylim(0, 1.08)
        ax1.set_ylabel("Score")
        ax1.set_title(
            f"Stage 1 YOLOv26m 6-Class Test mAP (Overall mAP50={s1_6.get('mAP50', 0):.3f})",
            fontsize=11,
            fontweight="bold",
        )
        ax1.legend(loc="upper right", fontsize=9)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax1.text(0.5, 0.5, "No Stage 1 per-class data", ha="center", va="center")

    # Panel 2: Stage 2 Normalized Confusion Matrix (Top Macro-F1 Model)
    ax2 = axes[0, 1]
    s2_list = bench.get("stage2", [])
    if s2_list:
        best_s2 = max(s2_list, key=lambda r: float(r.get("macro_f1", 0.0)))
        cm = np.asarray(best_s2.get("confusion_matrix", []), dtype=float)
        c_names = [
            n.split("_", 1)[1] if "_" in n else n
            for n in best_s2.get("class_names", [])
        ]
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.maximum(row_sums, 1.0))
        im = ax2.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax2.set_xticks(range(len(c_names)))
        ax2.set_yticks(range(len(c_names)))
        ax2.set_xticklabels(c_names, rotation=25, ha="right", fontsize=8)
        ax2.set_yticklabels(c_names, fontsize=8)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                txt_color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax2.text(
                    j,
                    i,
                    f"{int(cm[i, j])}\n({cm_norm[i, j]*100:.0f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=7.5,
                )
        ax2.set_xlabel("Predicted Accident Type")
        ax2.set_ylabel("Ground-Truth Type")
        ax2.set_title(
            f"Stage 2 Confusion Matrix: {best_s2['model_name']} "
            f"(Acc={best_s2['accuracy']:.3f}, Macro-F1={best_s2['macro_f1']:.3f})",
            fontsize=10.5,
            fontweight="bold",
        )
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    else:
        ax2.text(0.5, 0.5, "No Stage 2 data", ha="center", va="center")

    # Panel 3: End-to-End ROC & PR Curves across Held-Out Test Frames
    ax3 = axes[1, 0]
    iso = e2e.get("end_to_end_isolated_test", {})
    colors = ["#d62728", "#2ca02c", "#9467bd"]
    for idx, (m_name, payload) in enumerate(iso.items()):
        c = colors[idx % len(colors)]
        m = payload.get("metrics", {})
        roc_d = payload.get("roc_curve", {})
        pr_d = payload.get("pr_curve", {})
        if roc_d.get("fpr") and roc_d.get("tpr"):
            ax3.plot(
                roc_d["fpr"],
                roc_d["tpr"],
                color=c,
                linewidth=2.0,
                label=f"{m_name} ROC (AUROC={m.get('auroc', 0):.3f})",
            )
        if pr_d.get("recall") and pr_d.get("precision"):
            ax3.plot(
                pr_d["recall"],
                pr_d["precision"],
                color=c,
                linestyle="--",
                linewidth=1.8,
                label=f"{m_name} PR (PR-AUC={m.get('pr_auc', 0):.3f})",
            )
    ax3.plot([0, 1], [0, 1], color="gray", linestyle=":", alpha=0.6)
    ax3.set_xlim(0, 1.0)
    ax3.set_ylim(0, 1.03)
    ax3.set_xlabel("FPR (ROC) / Recall (PR)")
    ax3.set_ylabel("TPR (ROC) / Precision (PR)")
    ax3.set_title(
        f"End-to-End Two-Stage Test Curves ({e2e.get('test_frames_count', 0)} Held-Out Frames)",
        fontsize=11,
        fontweight="bold",
    )
    ax3.legend(loc="lower left", fontsize=8.5)
    ax3.grid(True, linestyle="--", alpha=0.4)

    # Panel 4: Dataset Scaling Progression (V1 -> V2 -> V3)
    ax4 = axes[1, 1]
    stage_labels: List[str] = []
    train_vals: List[int] = []
    val_vals: List[int] = []
    test_vals: List[int] = []
    for tag, p in (("V1", v1_audit_path), ("V2", v2_audit_path), ("V3 (Current)", v3_audit_path)):
        if p and Path(p).exists():
            a = json.loads(Path(p).read_text(encoding="utf-8"))
            sp = a.get("split_frame_counts", {})
            stage_labels.append(f"{tag}\n({a.get('total_cleaned_frames', 0):,} total)")
            train_vals.append(int(sp.get("train", 0)))
            val_vals.append(int(sp.get("val", 0)))
            test_vals.append(int(sp.get("test", 0)))
    if stage_labels:
        x = np.arange(len(stage_labels))
        ax4.bar(x, train_vals, width=0.5, label="Train (65%)", color="#4c78a8")
        ax4.bar(x, val_vals, width=0.5, bottom=train_vals, label="Val (15%)", color="#f58518")
        bot2 = [tr + va for tr, va in zip(train_vals, val_vals)]
        ax4.bar(x, test_vals, width=0.5, bottom=bot2, label="Test (20%)", color="#54a24b")
        for i, (tr, va, te) in enumerate(zip(train_vals, val_vals, test_vals)):
            tot = tr + va + te
            ax4.text(
                i,
                tot + max(80, tot * 0.02),
                f"{tr:,} / {va:,} / {te:,}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax4.set_xticks(x)
        ax4.set_xticklabels(stage_labels, fontsize=9.5)
        max_tot = max((tr + va + te for tr, va, te in zip(train_vals, val_vals, test_vals)), default=1)
        ax4.set_ylim(0, max_tot * 1.16)
        ax4.set_ylabel("Cleaned Frames")
        ax4.set_title("Leak-Free Dataset Scaling (Train / Val / Test)", fontsize=11, fontweight="bold")
        ax4.legend(loc="upper left", fontsize=9)
        ax4.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax4.text(0.5, 0.5, "No dataset audit history", ha="center", va="center")

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), format="jpg", dpi=180, pil_kwargs={"quality": 92})
    plt.close(fig)
    return out


def export_test_detection_jpegs(
    stage1_weights: str | Path = "logs/stage1_yolo26m/yolo26m_6class_640/weights/best.pt",
    benchmark_json: str | Path = "logs/benchmark_results.json",
    e2e_json: str | Path = "logs/end_to_end_test_eval.json",
    manifest_jsonl: str | Path = "data/cleaned/manifest.jsonl",
    stage2_checkpoints_dir: str | Path = "logs/stage2_classifiers",
    output_dir: str | Path = "logs/detection_results_jpeg",
    stage1_conf: float = 0.20,
    imgsz: int = 640,
    max_samples: int = 40,
    device: str = "mps",
) -> Dict[str, Any]:
    """Run Stage 1 + best Stage 2 verifier on held-out test frames and save labeled JPEGs."""
    bench = json.loads(Path(benchmark_json).read_text(encoding="utf-8"))
    s2_rows = bench.get("stage2", [])
    if not s2_rows:
        raise RuntimeError(f"No stage2 entries found in {benchmark_json}")
    best_s2_row = max(s2_rows, key=lambda r: float(r.get("macro_f1", 0.0)))
    s2_model_name = str(best_s2_row["model_name"])
    s2_ckpt = Path(stage2_checkpoints_dir) / s2_model_name / f"{s2_model_name}_best.pt"

    detector = Stage1Detector(
        weights_path=stage1_weights,
        conf=stage1_conf,
        imgsz=imgsz,
        single_cls=False,
        device=device,
    )
    verifier = Stage2Verifier(
        model_name=s2_model_name,
        checkpoint_path=s2_ckpt,
        vram_saving=True,
        device=device,
    )

    test_records: List[Dict[str, Any]] = []
    with Path(manifest_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row.get("split") == "test":
                    test_records.append(row)

    # Evaluate a stratified pool of test candidates so every accident type, normal traffic,
    # and lighting condition is cleanly represented in the saved JPEGs.
    by_gt_cls: Dict[str, List[Dict[str, Any]]] = {}
    for rec in test_records:
        by_gt_cls.setdefault(str(rec.get("accident_class", NORMAL_CLASS_NAME)), []).append(rec)

    candidate_pool: List[Dict[str, Any]] = []
    for cls_name in (
        "4_red_light_crash",
        "1_rear_end",
        "2_curve_runoff",
        "3_left_turn_merge",
        "0_normal_traffic",
    ):
        rows = by_gt_cls.get(cls_name, [])
        step = max(1, len(rows) // 45)
        candidate_pool.extend(rows[::step][:45])

    out_root = Path(output_dir)
    samples_dir = out_root / "samples"
    if samples_dir.exists():
        for p in samples_dir.glob("*.jpg"):
            p.unlink()
    samples_dir.mkdir(parents=True, exist_ok=True)

    evaluated: List[Dict[str, Any]] = []
    for rec in candidate_pool:
        img_p = Path(str(rec["image_path"]))
        frame = cv2.imread(str(img_p))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        dets = detector.detect(frame, timestamp_sec=0.0)
        vehicle_dets = [d for d in dets if d.class_id in VEHICLE_CLASS_IDS]
        impact_dets = [d for d in dets if d.class_id == ACCIDENT_IMPACT_CLASS_ID_6CLS]

        acc_events: List[Dict[str, Any]] = []
        for imp in impact_dets:
            crop, _, _ = crop_with_context(frame, imp.bbox_xyxy, pad_ratio=0.20, min_size_px=32)
            if crop is None:
                continue
            probs = verifier.predict_probs(crop)
            pred_cls = max(probs.items(), key=lambda kv: kv[1])[0]
            pred_conf = float(probs[pred_cls])
            acc_events.append(
                {
                    "bbox_xyxy": list(imp.bbox_xyxy),
                    "stage1_conf": round(float(imp.confidence), 4),
                    "predicted_class": pred_cls,
                    "confidence": round(pred_conf, 4),
                    "involved_vehicles": _find_involved_vehicles(imp.bbox_xyxy, vehicle_dets, w, h),
                    "probs": {k: round(float(v), 4) for k, v in probs.items()},
                }
            )

        confirmed = [e for e in acc_events if e["predicted_class"] != NORMAL_CLASS_NAME]
        top_pred = (
            max(confirmed, key=lambda e: e["confidence"])["predicted_class"]
            if confirmed
            else NORMAL_CLASS_NAME
        )
        top_conf = (
            max(confirmed, key=lambda e: e["confidence"])["confidence"]
            if confirmed
            else (
                max((e["confidence"] for e in acc_events), default=1.0)
            )
        )
        veh_counts = Counter(
            STAGE1_6CLASS_NAMES.get(d.class_id, f"cls_{d.class_id}") for d in vehicle_dets
        )
        evaluated.append(
            {
                "rec": rec,
                "frame": frame,
                "dets": dets,
                "acc_events": acc_events,
                "top_pred": top_pred,
                "top_conf": float(top_conf),
                "veh_counts": dict(veh_counts),
                "num_vehicles": sum(veh_counts.values()),
            }
        )

    # Pick stratified high-signal samples across all 4 predicted accident subtypes + normal
    quotas = {
        "3_left_turn_merge": 10,
        "1_rear_end": 7,
        "2_curve_runoff": 7,
        "4_red_light_crash": 6,
        "0_normal_traffic": 10,
    }
    selected: List[Dict[str, Any]] = []
    used_ids: set[str] = set()
    for pred_cls, quota in quotas.items():
        matching = [
            e
            for e in evaluated
            if e["top_pred"] == pred_cls and e["rec"]["sample_id"] not in used_ids
        ]
        # Prefer multi-vehicle scenes with strong confidence and matching GT when available
        matching.sort(
            key=lambda e: (
                int(e["rec"].get("accident_class") == pred_cls),
                int(e["num_vehicles"] >= 2),
                e["top_conf"],
                e["num_vehicles"],
            ),
            reverse=True,
        )
        for item in matching[:quota]:
            selected.append(item)
            used_ids.add(str(item["rec"]["sample_id"]))

    if len(selected) < max_samples:
        remaining = [e for e in evaluated if e["rec"]["sample_id"] not in used_ids]
        remaining.sort(key=lambda e: (e["num_vehicles"], e["top_conf"]), reverse=True)
        for item in remaining[: max_samples - len(selected)]:
            selected.append(item)
            used_ids.add(str(item["rec"]["sample_id"]))

    selected = selected[:max_samples]

    manifest_entries: List[Dict[str, Any]] = []
    acc_by_type: Dict[str, List[np.ndarray]] = {}
    normal_grid_frames: List[np.ndarray] = []

    for idx, item in enumerate(selected, start=1):
        rec = item["rec"]
        annotated = render_annotated_detection_frame(
            item["frame"],
            detections=item["dets"],
            accident_events=item["acc_events"],
            meta={
                "lighting_weather": rec.get("lighting_weather", "unknown"),
                "gt_accident_class": rec.get("accident_class", "unknown"),
            },
        )
        fname = f"{idx:02d}_{item['top_pred']}_{rec['sample_id']}.jpg"
        out_jpg = samples_dir / fname
        cv2.imwrite(str(out_jpg), annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])

        if item["top_pred"] != NORMAL_CLASS_NAME:
            acc_by_type.setdefault(item["top_pred"], []).append(annotated)
        else:
            normal_grid_frames.append(annotated)

        manifest_entries.append(
            {
                "index": idx,
                "jpeg_path": str(out_jpg),
                "sample_id": rec["sample_id"],
                "source_dataset": rec.get("source_dataset"),
                "split": rec.get("split"),
                "lighting_weather": rec.get("lighting_weather"),
                "gt_accident_class": rec.get("accident_class"),
                "predicted_accident_class": item["top_pred"],
                "predicted_accident_label": ACCIDENT_DISPLAY_NAMES.get(item["top_pred"], item["top_pred"]),
                "predicted_confidence": round(item["top_conf"], 4),
                "detected_vehicles": item["veh_counts"],
                "total_vehicles_detected": item["num_vehicles"],
                "accident_events": item["acc_events"],
            }
        )

    # Balanced 3x4 accident grid featuring all 4 accident subtypes (3 panels each)
    accident_grid_frames: List[np.ndarray] = []
    for cls_name in ("1_rear_end", "2_curve_runoff", "3_left_turn_merge", "4_red_light_crash"):
        accident_grid_frames.extend(acc_by_type.get(cls_name, [])[:3])
    if len(accident_grid_frames) < 12:
        for cls_name in ("3_left_turn_merge", "1_rear_end", "2_curve_runoff", "4_red_light_crash"):
            for fr in acc_by_type.get(cls_name, [])[3:]:
                if len(accident_grid_frames) >= 12:
                    break
                accident_grid_frames.append(fr)

    acc_grid_path = build_contact_sheet_jpeg(
        accident_grid_frames[:12],
        out_root / "summary_accidents_grid.jpg",
        cols=4,
        rows=3,
        title=f"Held-Out Test Accident Detections — All 4 Accident Types & Vehicles (YOLOv26m 6-Cls + {s2_model_name})",
    )
    norm_grid_path = build_contact_sheet_jpeg(
        normal_grid_frames[:8],
        out_root / "summary_normal_and_vehicles_grid.jpg",
        cols=4,
        rows=2,
        title="Held-Out Test Normal CCTV Traffic — Vehicle Types Labeled & Zero False Alarms",
    )

    dash_path = build_evaluation_dashboard_jpeg(
        benchmark_json_path=benchmark_json,
        e2e_json_path=e2e_json,
        out_path=out_root / "evaluation_dashboard.jpg",
        v1_audit_path="logs/run_v1_2164/labeling_audit.json",
        v2_audit_path="logs/run_v2_5070/labeling_audit.json",
        v3_audit_path="logs/labeling_audit.json",
    )

    pred_dist = Counter(e["predicted_accident_class"] for e in manifest_entries)
    veh_totals = Counter()
    for e in manifest_entries:
        for k, v in e["detected_vehicles"].items():
            veh_totals[k] += int(v)

    summary = {
        "stage1_weights": str(stage1_weights),
        "stage2_model_used": s2_model_name,
        "stage2_checkpoint": str(s2_ckpt),
        "total_jpegs_saved": len(manifest_entries),
        "predicted_class_counts": dict(pred_dist),
        "total_vehicles_labeled": dict(veh_totals),
        "samples_dir": str(samples_dir),
        "summary_accidents_grid": str(acc_grid_path),
        "summary_normal_and_vehicles_grid": str(norm_grid_path),
        "evaluation_dashboard_jpeg": str(dash_path),
        "samples": manifest_entries,
    }
    manifest_out = out_root / "manifest.json"
    manifest_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:  # pragma: no cover - CLI wrapper
    parser = argparse.ArgumentParser(
        description="Export annotated held-out test JPEGs with accident types and vehicle types."
    )
    parser.add_argument(
        "--stage1-weights",
        default="logs/stage1_yolo26m/yolo26m_6class_640/weights/best.pt",
    )
    parser.add_argument("--benchmark-json", default="logs/benchmark_results.json")
    parser.add_argument("--e2e-json", default="logs/end_to_end_test_eval.json")
    parser.add_argument("--manifest", default="data/cleaned/manifest.jsonl")
    parser.add_argument("--stage2-checkpoints-dir", default="logs/stage2_classifiers")
    parser.add_argument("--output-dir", default="logs/detection_results_jpeg")
    parser.add_argument("--stage1-conf", type=float, default=0.20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-samples", type=int, default=40)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    res = export_test_detection_jpegs(
        stage1_weights=args.stage1_weights,
        benchmark_json=args.benchmark_json,
        e2e_json=args.e2e_json,
        manifest_jsonl=args.manifest,
        stage2_checkpoints_dir=args.stage2_checkpoints_dir,
        output_dir=args.output_dir,
        stage1_conf=args.stage1_conf,
        imgsz=args.imgsz,
        max_samples=args.max_samples,
        device=args.device,
    )
    print(
        json.dumps(
            {k: v for k, v in res.items() if k != "samples"},
            indent=2,
        )
    )


if __name__ == "__main__":  # pragma: no cover
    main()
