"""Evaluation & Benchmarking Suite for Stage 1 (YOLOv26m), Stage 2 (EfficientNet-B7,
NASNet-A, ShuffleNetV2), and Thailand Cross-Domain Generalization (Thai Roadway Pool).

Reference: Technical Specification Section 8
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.common.constants import (
    NORMAL_CLASS_IDX,
    STAGE2_CLASS_NAMES,
    THAI_REFERENCE_AUROC,
    select_device,
)
from src.training.losses import compute_ece
from src.training.train_classifier import (
    MODEL_SPECS,
    build_stage2_model,
    build_stage2_transforms,
    canonical_model_name,
    count_parameters,
)


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute non-parametric stratified/random bootstrap CI for any scalar metric."""
    n = len(y_true)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        try:
            v = float(metric_fn(yt, ys))
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if not vals:
        point = float(metric_fn(y_true, y_score))
        return {"mean": point, "ci_low": point, "ci_high": point}
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean": round(float(np.mean(vals)), 5),
        "ci_low": round(float(np.quantile(vals, alpha)), 5),
        "ci_high": round(float(np.quantile(vals, 1.0 - alpha)), 5),
    }


def compute_stage2_metrics(
    y_true: Sequence[int],
    y_probs: np.ndarray,
    class_names: Sequence[str] = STAGE2_CLASS_NAMES,
    normal_class_idx: int = NORMAL_CLASS_IDX,
    n_bootstrap: int = 300,
) -> Dict[str, Any]:
    """Compute Stage 2 Accuracy, per-class P/R/F1, 5x5 confusion matrix, FAR, PR-AUC, ECE, CI."""
    yt = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_probs, dtype=np.float64)
    if len(yt) == 0:
        return {"error": "empty_evaluation_set"}

    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(yt, preds))
    num_cls = len(class_names)
    labels_list = list(range(num_cls))

    prec, rec, f1, support = precision_recall_fscore_support(
        yt, preds, labels=labels_list, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        yt, preds, labels=labels_list, average="macro", zero_division=0
    )
    cm = confusion_matrix(yt, preds, labels=labels_list)

    # False Alarm Rate on 0_normal_traffic: normal frames predicted as any accident class
    normal_mask = yt == normal_class_idx
    if np.any(normal_mask):
        far_normal = float(np.mean(preds[normal_mask] != normal_class_idx))
    else:
        far_normal = 0.0

    # Binary accident-vs-normal PR-AUC
    y_bin = (yt != normal_class_idx).astype(int)
    accident_score = 1.0 - probs[:, normal_class_idx]
    pr_auc = (
        float(average_precision_score(y_bin, accident_score))
        if len(np.unique(y_bin)) > 1
        else 0.0
    )
    ece = compute_ece(probs, yt)

    macro_f1_ci = bootstrap_metric_ci(
        yt,
        preds,
        lambda a, b: float(
            precision_recall_fscore_support(
                a, b, labels=labels_list, average="macro", zero_division=0
            )[2]
        ),
        n_bootstrap=n_bootstrap,
    )

    weighted_f1 = float(
        precision_recall_fscore_support(
            yt, preds, labels=labels_list, average="weighted", zero_division=0
        )[2]
    )
    micro_f1 = float(
        precision_recall_fscore_support(
            yt, preds, labels=labels_list, average="micro", zero_division=0
        )[2]
    )
    per_class = {}
    for i, cname in enumerate(class_names):
        per_class[cname] = {
            "precision": round(float(prec[i]), 5),
            "recall": round(float(rec[i]), 5),
            "f1": round(float(f1[i]), 5),
            "support": int(support[i]),
        }

    return {
        "accuracy": round(acc, 5),
        "macro_precision": round(float(macro_p), 5),
        "macro_recall": round(float(macro_r), 5),
        "macro_f1": round(float(macro_f1), 5),
        "weighted_f1": round(weighted_f1, 5),
        "micro_f1": round(micro_f1, 5),
        "macro_f1_95ci": macro_f1_ci,
        "false_alarm_rate_normal": round(far_normal, 5),
        "pr_auc_accident": round(pr_auc, 5),
        "ece": round(ece, 5),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
    }


def _measure_memory_mb(device: str) -> float:
    if device == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        try:
            mps_bytes = torch.mps.current_allocated_memory()
            if mps_bytes > 0:
                return round(mps_bytes / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    # Fallback process RSS in MB (macOS ru_maxrss is bytes, Linux is KB)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (1024.0 * 1024.0), 2)


def benchmark_stage2_model(
    model_name: str,
    test_dir: str | Path,
    checkpoint_path: Optional[str | Path] = None,
    vram_saving: bool = False,
    batch_size: int = 16,
    device: Optional[str] = None,
    pretrained: bool = False,
) -> Dict[str, Any]:
    """Evaluate a Stage 2 model on test ImageFolder crops and measure latency & memory."""
    canon = canonical_model_name(model_name)
    dev = select_device(device)
    spec = MODEL_SPECS[canon]

    tf = build_stage2_transforms(canon, is_train=False, vram_saving=vram_saving)
    ds = ImageFolder(str(test_dir), transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    temperature = 1.0
    model = build_stage2_model(canon, num_classes=len(ds.classes), pretrained=pretrained)
    if checkpoint_path and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        temperature = float(ckpt.get("temperature", 1.0))

    model = model.to(dev).eval()
    params = count_parameters(model)

    if dev == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    total_infer_sec = 0.0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(dev)
            if dev == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
            t0 = time.perf_counter()
            logits = model(images) / max(temperature, 0.05)
            if dev == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            elif dev == "mps" and hasattr(torch, "mps"):
                torch.mps.synchronize()
            t1 = time.perf_counter()
            total_infer_sec += t1 - t0
            total_samples += int(labels.size(0))
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    probs_np = np.concatenate(all_probs, axis=0) if all_probs else np.empty((0, len(ds.classes)))
    labels_np = np.concatenate(all_labels, axis=0) if all_labels else np.empty((0,), dtype=int)

    metrics = compute_stage2_metrics(labels_np, probs_np, class_names=ds.classes)
    ms_per_crop = (total_infer_sec * 1000.0) / max(1, total_samples)
    fps = total_samples / max(1e-6, total_infer_sec)
    mem_mb = _measure_memory_mb(dev)

    metrics.update(
        {
            "model_name": canon,
            "device": dev,
            "img_size": spec.vram_saving_img_size if vram_saving else spec.img_size,
            "normalization": spec.normalization_label,
            "total_params": params["total_params"],
            "trainable_params": params["trainable_params"],
            "latency_ms_per_crop": round(ms_per_crop, 3),
            "throughput_fps": round(fps, 2),
            "memory_mb": mem_mb,
            "samples_evaluated": total_samples,
        }
    )
    return metrics


def evaluate_stage1_yolo(
    weights_path: str | Path,
    data_yaml: str | Path,
    imgsz: int = 1280,
    single_cls: bool = False,
    split: str = "test",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Ultralytics validation on Stage 1 YOLOv26m (6-class vs single_cls @ 640/1280)."""
    from ultralytics import YOLO

    dev = select_device(device)
    model = YOLO(str(weights_path))
    res = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=int(imgsz),
        single_cls=bool(single_cls),
        device=dev,
        workers=0 if dev in ("cpu", "mps") else 4,
        verbose=False,
    )
    box = res.box
    speed_ms = getattr(res, "speed", {})
    infer_ms = float(speed_ms.get("inference", 0.0)) if isinstance(speed_ms, dict) else 0.0
    fps = (1000.0 / infer_ms) if infer_ms > 0 else 0.0
    total_params = sum(p.numel() for p in model.model.parameters())
    size_mb = (
        Path(weights_path).stat().st_size / (1024.0 * 1024.0)
        if Path(weights_path).exists()
        else 0.0
    )

    per_class: Dict[str, Dict[str, float]] = {}
    try:
        names = getattr(res, "names", None) or getattr(model, "names", {}) or {}
        ap_cls_idx = getattr(box, "ap_class_index", None)
        ap50_arr = getattr(box, "ap50", None)
        ap_arr = getattr(box, "ap", None)
        p_arr = getattr(box, "p", None)
        r_arr = getattr(box, "r", None)
        if ap_cls_idx is not None and ap50_arr is not None:
            for pos, cid in enumerate(ap_cls_idx):
                cname = str(names.get(int(cid), f"class_{int(cid)}"))
                p_val = float(p_arr[pos]) if p_arr is not None and pos < len(p_arr) else 0.0
                r_val = float(r_arr[pos]) if r_arr is not None and pos < len(r_arr) else 0.0
                f1_val = (2.0 * p_val * r_val) / max(1e-9, p_val + r_val)
                per_class[cname] = {
                    "mAP50": round(float(ap50_arr[pos]), 5),
                    "mAP50_95": round(float(ap_arr[pos]), 5) if ap_arr is not None and pos < len(ap_arr) else 0.0,
                    "precision": round(p_val, 5),
                    "recall": round(r_val, 5),
                    "f1": round(f1_val, 5),
                }
    except Exception:
        per_class = {}

    return {
        "mode": "single_cls" if single_cls else "6_class",
        "imgsz": int(imgsz),
        "mAP50": round(float(box.map50), 5),
        "mAP50_95": round(float(box.map), 5),
        "precision": round(float(box.mp), 5),
        "recall": round(float(box.mr), 5),
        "per_class": per_class,
        "inference_ms": round(infer_ms, 3),
        "fps": round(fps, 2),
        "params": int(total_params),
        "weights_size_mb": round(size_mb, 2),
    }


def evaluate_thai_cross_domain(
    frame_labels: Sequence[int],
    frame_scores: Sequence[float],
    frame_predictions: Optional[Sequence[int]] = None,
    metadata: Optional[Sequence[Dict[str, Any]]] = None,
    score_threshold: float = 0.50,
    reference_auroc: float = THAI_REFERENCE_AUROC,
    total_video_hours: Optional[float] = None,
    incident_detection_delays_sec: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Evaluate held-out Thai Roadway Surveillance Pool (1,245 frames) vs 0.959 AUROC reference."""
    yt = np.asarray(frame_labels, dtype=int)
    ys = np.asarray(frame_scores, dtype=np.float64)
    if frame_predictions is not None:
        yp = np.asarray(frame_predictions, dtype=int)
    else:
        yp = (ys >= score_threshold).astype(int)

    positives = int(np.sum(yt == 1))
    negatives = int(np.sum(yt == 0))
    auroc = float(roc_auc_score(yt, ys)) if len(np.unique(yt)) > 1 else 0.0
    pr_auc = float(average_precision_score(yt, ys)) if len(np.unique(yt)) > 1 else 0.0
    auroc_ci = (
        bootstrap_metric_ci(yt, ys, roc_auc_score, n_bootstrap=500)
        if len(np.unique(yt)) > 1
        else {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    )

    neg_mask = yt == 0
    pos_mask = yt == 1
    false_alarms = int(np.sum(yp[neg_mask] == 1)) if np.any(neg_mask) else 0
    far = float(false_alarms / max(1, negatives))
    tpr = float(np.sum(yp[pos_mask] == 1) / max(1, positives)) if np.any(pos_mask) else 0.0

    # Stratified ablation by lighting_weather and occlusion_scope if metadata is supplied
    ablations: Dict[str, Dict[str, Any]] = {}
    if metadata is not None and len(metadata) == len(yt):
        for group_key in ("lighting_weather", "occlusion_bucket"):
            buckets: Dict[str, List[int]] = {}
            for idx, m in enumerate(metadata):
                if group_key == "occlusion_bucket":
                    occ = float(m.get("occlusion_ratio", 0.0))
                    bval = "gt_0.70_stress" if occ > 0.70 else "le_0.70_core"
                else:
                    bval = str(m.get(group_key, "unknown"))
                buckets.setdefault(bval, []).append(idx)

            group_res: Dict[str, Any] = {}
            for bval, idxs in sorted(buckets.items()):
                sub_y = yt[idxs]
                sub_s = ys[idxs]
                sub_p = yp[idxs]
                sub_neg = sub_y == 0
                sub_pos = sub_y == 1
                group_res[bval] = {
                    "count": len(idxs),
                    "positives": int(np.sum(sub_pos)),
                    "negatives": int(np.sum(sub_neg)),
                    "auroc": (
                        round(float(roc_auc_score(sub_y, sub_s)), 5)
                        if len(np.unique(sub_y)) > 1
                        else None
                    ),
                    "far": (
                        round(float(np.mean(sub_p[sub_neg] == 1)), 5)
                        if np.any(sub_neg)
                        else None
                    ),
                    "recall": (
                        round(float(np.mean(sub_p[sub_pos] == 1)), 5)
                        if np.any(sub_pos)
                        else None
                    ),
                }
            ablations[group_key] = group_res

    out: Dict[str, Any] = {
        "total_frames": int(len(yt)),
        "positive_frames": positives,
        "normal_frames": negatives,
        "auroc": round(auroc, 5),
        "auroc_95ci": auroc_ci,
        "reference_auroc": reference_auroc,
        "auroc_delta_vs_reference": round(auroc - reference_auroc, 5),
        "pr_auc": round(pr_auc, 5),
        "false_alarm_rate": round(far, 5),
        "false_alarms_count": false_alarms,
        "accident_recall_at_threshold": round(tpr, 5),
        "ablations": ablations,
    }
    if total_video_hours is not None and total_video_hours > 0:
        out["false_alarms_per_camera_hour"] = round(
            false_alarms / float(total_video_hours), 3
        )
    if incident_detection_delays_sec:
        arr = np.asarray(incident_detection_delays_sec, dtype=np.float64)
        out["time_to_accident_mean_sec"] = round(float(np.mean(arr)), 3)
        out["time_to_accident_median_sec"] = round(float(np.median(arr)), 3)
    return out


def plot_ultralytics_style_confusion_matrix(
    cm_true_by_pred: Sequence[Sequence[int | float]],
    class_names: Sequence[str],
    out_path: str | Path,
    normalize: bool = False,
    title: Optional[str] = None,
    save_jpg: bool = True,
) -> Dict[str, str]:
    """Plot a Stage 1 Ultralytics-style confusion matrix (Predicted on Y, True on X).

    Matches Ultralytics YOLO's visual convention:
    - Rows = Predicted class, Columns = True class (transposed from sklearn's true x pred).
    - Column-normalized by True class when normalize=True (diagonal = per-class recall).
    - Zero / <0.005 cells left blank on a clean white/Blues heatmap with vertical colorbar.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm_true_by_pred, dtype=np.float64)
    # Transpose so rows = Predicted (Y-axis) and cols = True (X-axis), matching Stage 1
    mat = cm.T.copy()
    if normalize:
        col_sums = mat.sum(axis=0, keepdims=True)
        mat = np.divide(mat, np.maximum(col_sums, 1.0))

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(9.5, 8.0), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Mask exact zeros (<0.005 if normalized) to pure white like Ultralytics
    display_mat = mat.copy()
    zero_mask = (display_mat < 0.005) if normalize else (display_mat <= 0)
    masked = np.ma.masked_where(zero_mask, display_mat)

    cmap = plt.get_cmap("Blues").with_extremes(bad="white")
    vmax = 1.0 if normalize else max(1.0, float(np.max(display_mat)))
    im = ax.imshow(masked, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=vmax)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(class_names, rotation=90, ha="center", fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel("True", fontsize=12, labelpad=12)
    ax.set_ylabel("Predicted", fontsize=12, labelpad=12)

    default_title = "Confusion Matrix Normalized" if normalize else "Confusion Matrix"
    ax.set_title(title or default_title, fontsize=13, pad=14)

    for spine in ax.spines.values():
        spine.set_visible(False)

    thresh = vmax * 0.52
    for i in range(n):
        for j in range(n):
            if zero_mask[i, j]:
                continue
            val = display_mat[i, j]
            label = f"{val:.2f}" if normalize else f"{int(round(val))}"
            color = "white" if val > thresh else "#111111"
            ax.text(j, i, label, ha="center", va="center", color=color, fontsize=11)

    plt.tight_layout()
    png_path = Path(out_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png_path), dpi=220, facecolor="white")
    saved: Dict[str, str] = {"png": str(png_path)}
    if save_jpg:
        jpg_path = png_path.with_suffix(".jpg")
        fig.savefig(str(jpg_path), format="jpg", dpi=220, facecolor="white", pil_kwargs={"quality": 93})
        saved["jpg"] = str(jpg_path)
    plt.close(fig)
    return saved


def save_stage2_confusion_matrices(
    stage2_results: Sequence[Dict[str, Any]],
    output_root: str | Path = "logs/stage2_classifiers",
    comparison_extra_jpg: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Generate Stage 1-style raw + normalized confusion matrices for every Stage 2 model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(output_root)
    per_model_paths: Dict[str, Dict[str, Any]] = {}
    valid_rows = [
        r for r in stage2_results if r.get("confusion_matrix") and r.get("class_names")
    ]

    for row in valid_rows:
        m_name = str(row["model_name"])
        m_dir = root / m_name
        m_dir.mkdir(parents=True, exist_ok=True)
        n_samples = int(row.get("samples_evaluated", np.sum(row["confusion_matrix"])))
        acc = float(row.get("accuracy", 0.0))
        mf1 = float(row.get("macro_f1", 0.0))

        raw_paths = plot_ultralytics_style_confusion_matrix(
            row["confusion_matrix"],
            row["class_names"],
            out_path=m_dir / "confusion_matrix.png",
            normalize=False,
            title=f"Confusion Matrix — {m_name} (n={n_samples}, Acc={acc:.3f}, Macro-F1={mf1:.3f})",
        )
        norm_paths = plot_ultralytics_style_confusion_matrix(
            row["confusion_matrix"],
            row["class_names"],
            out_path=m_dir / "confusion_matrix_normalized.png",
            normalize=True,
            title=f"Confusion Matrix Normalized — {m_name} (Acc={acc:.3f}, Macro-F1={mf1:.3f})",
        )
        per_model_paths[m_name] = {"raw": raw_paths, "normalized": norm_paths}

    comparison_paths: Dict[str, str] = {}
    if len(valid_rows) >= 2:
        k = len(valid_rows)
        fig, axes = plt.subplots(1, k, figsize=(7.2 * k, 7.8), dpi=200)
        if k == 1:
            axes = [axes]
        fig.patch.set_facecolor("white")
        fig.suptitle(
            "Stage 2 Classifiers — Normalized Confusion Matrices (Stage 1 Style: Predicted vs True)",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )
        cmap = plt.get_cmap("Blues").with_extremes(bad="white")

        for ax, row in zip(axes, valid_rows):
            cm = np.asarray(row["confusion_matrix"], dtype=np.float64).T
            mat = np.divide(cm, np.maximum(cm.sum(axis=0, keepdims=True), 1.0))
            zero_mask = mat < 0.005
            masked = np.ma.masked_where(zero_mask, mat)
            c_names = list(row["class_names"])
            n = len(c_names)

            ax.set_facecolor("white")
            im = ax.imshow(masked, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
            ax.set_xticks(np.arange(n))
            ax.set_yticks(np.arange(n))
            ax.set_xticklabels(c_names, rotation=90, ha="center", fontsize=9.5)
            ax.set_yticklabels(c_names, fontsize=9.5)
            ax.set_xlabel("True", fontsize=11, labelpad=8)
            ax.set_ylabel("Predicted", fontsize=11, labelpad=8)
            ax.set_title(
                f"{row['model_name']}\nAcc={row.get('accuracy', 0):.3f} | "
                f"Macro-F1={row.get('macro_f1', 0):.3f} | FAR={row.get('false_alarm_rate_normal', 0):.3f}",
                fontsize=11,
                fontweight="bold",
                pad=10,
            )
            for spine in ax.spines.values():
                spine.set_visible(False)
            for i in range(n):
                for j in range(n):
                    if zero_mask[i, j]:
                        continue
                    v = mat[i, j]
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        color="white" if v > 0.52 else "#111111",
                        fontsize=10,
                    )
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cbar.outline.set_visible(False)

        plt.tight_layout(rect=[0, 0.04, 1, 0.93])
        comp_png = root / "stage2_confusion_matrices_comparison.png"
        comp_jpg = root / "stage2_confusion_matrices_comparison.jpg"
        fig.savefig(str(comp_png), dpi=200, facecolor="white")
        fig.savefig(str(comp_jpg), format="jpg", dpi=200, facecolor="white", pil_kwargs={"quality": 93})
        comparison_paths = {"png": str(comp_png), "jpg": str(comp_jpg)}
        if comparison_extra_jpg:
            extra_p = Path(comparison_extra_jpg)
            extra_p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(extra_p), format="jpg", dpi=200, facecolor="white", pil_kwargs={"quality": 93})
            comparison_paths["extra_jpg"] = str(extra_p)
        plt.close(fig)

    return {"per_model": per_model_paths, "comparison": comparison_paths}


def compute_f1_confidence_curve(
    y_true: Sequence[int],
    y_probs: np.ndarray,
    class_names: Sequence[str] = STAGE2_CLASS_NAMES,
    num_thresholds: int = 201,
) -> Dict[str, Any]:
    """Compute Ultralytics-style per-class & all-classes F1 vs Confidence curves."""
    yt = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_probs, dtype=np.float64)
    thresholds = np.linspace(0.0, 1.0, int(num_thresholds))
    n_cls = len(class_names)

    per_class_curves: Dict[str, List[float]] = {}
    per_class_peak: Dict[str, Dict[str, float]] = {}
    mat = np.zeros((n_cls, len(thresholds)), dtype=np.float64)

    for c_idx, cname in enumerate(class_names):
        y_bin = (yt == c_idx).astype(int)
        p_c = probs[:, c_idx] if probs.size > 0 else np.zeros((0,), dtype=np.float64)
        f1s = np.zeros(len(thresholds), dtype=np.float64)
        for t_i, tau in enumerate(thresholds):
            if p_c.size == 0:
                continue
            yp = (p_c >= tau).astype(int)
            tp = int(np.sum((yp == 1) & (y_bin == 1)))
            fp = int(np.sum((yp == 1) & (y_bin == 0)))
            fn = int(np.sum((yp == 0) & (y_bin == 1)))
            denom = 2 * tp + fp + fn
            f1s[t_i] = (2.0 * tp / denom) if denom > 0 else 0.0
        mat[c_idx] = f1s
        per_class_curves[str(cname)] = [round(float(v), 5) for v in f1s]
        best_i = int(np.argmax(f1s))
        per_class_peak[str(cname)] = {
            "peak_f1": round(float(f1s[best_i]), 5),
            "best_confidence": round(float(thresholds[best_i]), 4),
        }

    all_classes_curve = mat.mean(axis=0) if n_cls > 0 else np.zeros(len(thresholds))
    best_all_i = int(np.argmax(all_classes_curve))
    return {
        "thresholds": [round(float(t), 4) for t in thresholds],
        "class_names": list(class_names),
        "per_class_f1_curve": per_class_curves,
        "per_class_peak": per_class_peak,
        "all_classes_f1_curve": [round(float(v), 5) for v in all_classes_curve],
        "best_all_classes_f1": round(float(all_classes_curve[best_all_i]), 5),
        "best_all_classes_confidence": round(float(thresholds[best_all_i]), 4),
    }


def plot_ultralytics_style_f1_curve(
    curve_data: Dict[str, Any],
    out_path: str | Path,
    title: Optional[str] = None,
    save_jpg: bool = True,
) -> Dict[str, str]:
    """Plot an Ultralytics-style F1-Confidence Curve (matching Stage 1 BoxF1_curve.png)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    thresholds = np.asarray(curve_data["thresholds"], dtype=np.float64)
    class_names = list(curve_data["class_names"])
    per_cls = curve_data["per_class_f1_curve"]
    all_curve = np.asarray(curve_data["all_classes_f1_curve"], dtype=np.float64)
    best_f1 = float(curve_data["best_all_classes_f1"])
    best_conf = float(curve_data["best_all_classes_confidence"])

    fig, ax = plt.subplots(figsize=(10.0, 6.2), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for cname in class_names:
        ax.plot(thresholds, per_cls[cname], linewidth=1.3, label=cname)

    ax.plot(
        thresholds,
        all_curve,
        linewidth=3.0,
        color="blue",
        label=f"all classes {best_f1:.2f} at {best_conf:.3f}",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Confidence", fontsize=11)
    ax.set_ylabel("F1", fontsize=11)
    ax.set_title(title or "F1-Confidence Curve", fontsize=13)
    ax.legend(bbox_to_anchor=(1.03, 1.0), loc="upper left", frameon=True, fontsize=10)

    plt.tight_layout()
    png_path = Path(out_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(png_path), dpi=220, facecolor="white")
    saved: Dict[str, str] = {"png": str(png_path)}
    if save_jpg:
        jpg_path = png_path.with_suffix(".jpg")
        fig.savefig(str(jpg_path), format="jpg", dpi=220, facecolor="white", pil_kwargs={"quality": 93})
        saved["jpg"] = str(jpg_path)
    plt.close(fig)
    return saved


def save_stage2_f1_curves(
    stage2_curves_by_model: Dict[str, Dict[str, Any]],
    output_root: str | Path = "logs/stage2_classifiers",
    comparison_extra_jpg: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Save Ultralytics-style F1-Confidence curves for every Stage 2 model + comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(output_root)
    per_model: Dict[str, Dict[str, str]] = {}
    for m_name, cdata in stage2_curves_by_model.items():
        m_dir = root / m_name
        m_dir.mkdir(parents=True, exist_ok=True)
        per_model[m_name] = plot_ultralytics_style_f1_curve(
            cdata,
            out_path=m_dir / "F1_curve.png",
            title=f"F1-Confidence Curve — {m_name}",
            save_jpg=True,
        )

    comparison: Dict[str, str] = {}
    models = list(stage2_curves_by_model.keys())
    if len(models) >= 2:
        k = len(models)
        fig, axes = plt.subplots(1, k, figsize=(7.0 * k, 5.4), dpi=200)
        if k == 1:
            axes = [axes]
        fig.patch.set_facecolor("white")
        fig.suptitle(
            "Stage 2 Classifiers — F1-Confidence Curves (Stage 1 Ultralytics Style)",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )
        for ax, m_name in zip(axes, models):
            cd = stage2_curves_by_model[m_name]
            th = np.asarray(cd["thresholds"], dtype=np.float64)
            for cname in cd["class_names"]:
                ax.plot(th, cd["per_class_f1_curve"][cname], linewidth=1.2, label=cname)
            ax.plot(
                th,
                cd["all_classes_f1_curve"],
                linewidth=2.8,
                color="blue",
                label=f"all classes {cd['best_all_classes_f1']:.2f} @ {cd['best_all_classes_confidence']:.3f}",
            )
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            ax.set_xlabel("Confidence", fontsize=10.5)
            ax.set_ylabel("F1", fontsize=10.5)
            ax.set_title(m_name, fontsize=11.5, fontweight="bold")
            ax.legend(loc="lower left", fontsize=8.0, frameon=True)
            ax.grid(True, linestyle="--", alpha=0.35)

        plt.tight_layout(rect=[0, 0.01, 1, 0.93])
        c_png = root / "stage2_F1_curves_comparison.png"
        c_jpg = root / "stage2_F1_curves_comparison.jpg"
        fig.savefig(str(c_png), dpi=200, facecolor="white")
        fig.savefig(str(c_jpg), format="jpg", dpi=200, facecolor="white", pil_kwargs={"quality": 93})
        comparison = {"png": str(c_png), "jpg": str(c_jpg)}
        if comparison_extra_jpg:
            ep = Path(comparison_extra_jpg)
            ep.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(ep), format="jpg", dpi=200, facecolor="white", pil_kwargs={"quality": 93})
            comparison["extra_jpg"] = str(ep)
        plt.close(fig)

    return {"per_model": per_model, "comparison": comparison}


def build_all_stages_f1_report_and_dashboard(
    benchmark_results: Dict[str, Any],
    stage2_curves_by_model: Dict[str, Dict[str, Any]],
    e2e_results: Dict[str, Any],
    output_dir: str | Path = "logs",
    extra_dashboard_jpg: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Compute & save comprehensive F1 JSON, Markdown report, and 4-panel Master F1 Dashboard."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Stage 1 F1 summary (overall + per-class from precision & recall)
    stage1_f1: List[Dict[str, Any]] = []
    for row in benchmark_results.get("stage1", []):
        p_all = float(row.get("precision", 0.0))
        r_all = float(row.get("recall", 0.0))
        overall_f1 = (2.0 * p_all * r_all) / max(1e-9, p_all + r_all)
        per_cls_f1: Dict[str, Dict[str, float]] = {}
        cls_f1_vals: List[float] = []
        for cname, vals in (row.get("per_class") or {}).items():
            pc = float(vals.get("precision", 0.0))
            rc = float(vals.get("recall", 0.0))
            fc = float(vals["f1"]) if "f1" in vals else (2.0 * pc * rc) / max(1e-9, pc + rc)
            cls_f1_vals.append(fc)
            per_cls_f1[cname] = {
                "precision": round(pc, 5),
                "recall": round(rc, 5),
                "f1": round(fc, 5),
                "mAP50": round(float(vals.get("mAP50", 0.0)), 5),
            }
        macro_cls_f1 = float(np.mean(cls_f1_vals)) if cls_f1_vals else overall_f1
        stage1_f1.append(
            {
                "mode": row.get("mode"),
                "imgsz": row.get("imgsz"),
                "overall_pr_f1": round(overall_f1, 5),
                "macro_class_f1": round(macro_cls_f1, 5),
                "per_class": per_cls_f1,
            }
        )

    # 2. Stage 2 F1 summary (argmax Macro/Weighted/Micro/Per-Class + peak curve F1)
    stage2_f1: Dict[str, Any] = {}
    for row in benchmark_results.get("stage2", []):
        m_name = str(row["model_name"])
        pc_map = row.get("per_class", {})
        supports = np.array([int(v.get("support", 0)) for v in pc_map.values()], dtype=np.float64)
        f1s = np.array([float(v.get("f1", 0.0)) for v in pc_map.values()], dtype=np.float64)
        weighted = float(np.sum(f1s * supports) / max(1.0, np.sum(supports))) if len(f1s) else 0.0
        curve = stage2_curves_by_model.get(m_name, {})
        stage2_f1[m_name] = {
            "samples_evaluated": int(row.get("samples_evaluated", 0)),
            "argmax_macro_f1": round(float(row.get("macro_f1", 0.0)), 5),
            "argmax_macro_f1_95ci": row.get("macro_f1_95ci", {}),
            "argmax_weighted_f1": round(float(row.get("weighted_f1", weighted)), 5),
            "argmax_micro_f1_accuracy": round(float(row.get("accuracy", 0.0)), 5),
            "peak_curve_macro_f1": curve.get("best_all_classes_f1"),
            "peak_curve_confidence": curve.get("best_all_classes_confidence"),
            "per_class_f1": {c: round(float(v.get("f1", 0.0)), 5) for c, v in pc_map.items()},
            "per_class_peak_curve_f1": curve.get("per_class_peak", {}),
        }

    # 3. End-to-End Two-Stage F1 (threshold sweep + lighting/occlusion stratified F1)
    e2e_f1: Dict[str, Any] = {}
    for m_name, payload in (e2e_results.get("end_to_end_isolated_test") or {}).items():
        sweep = payload.get("threshold_sweep", [])
        best_sw = max(sweep, key=lambda r: float(r.get("f1", 0.0))) if sweep else {}
        at_50 = next((r for r in sweep if abs(float(r.get("threshold", -1)) - 0.50) < 1e-6), {})

        # Compute exact stratified F1 for lighting_weather & occlusion_bucket at threshold 0.50
        stratified: Dict[str, Dict[str, Any]] = {}
        abl = payload.get("metrics", {}).get("ablations", {})
        for group_name, buckets in abl.items():
            stratified[group_name] = {}
            for bname, bstats in buckets.items():
                pos = int(bstats.get("positives", 0))
                neg = int(bstats.get("negatives", 0))
                rec = bstats.get("recall")
                far = bstats.get("far")
                tp = int(round(float(rec) * pos)) if rec is not None else 0
                fp = int(round(float(far) * neg)) if far is not None else 0
                fn = max(0, pos - tp)
                prec = tp / max(1, tp + fp)
                f1_val = (2.0 * tp) / max(1, 2 * tp + fp + fn)
                stratified[group_name][bname] = {
                    "count": int(bstats.get("count", 0)),
                    "positives": pos,
                    "negatives": neg,
                    "precision": round(float(prec), 5),
                    "recall": round(float(rec), 5) if rec is not None else None,
                    "f1": round(float(f1_val), 5),
                }

        e2e_f1[m_name] = {
            "f1_at_0.50": at_50.get("f1"),
            "precision_at_0.50": at_50.get("precision"),
            "recall_at_0.50": at_50.get("recall"),
            "best_sweep_f1": best_sw.get("f1"),
            "best_sweep_threshold": best_sw.get("threshold"),
            "best_sweep_precision": best_sw.get("precision"),
            "best_sweep_recall": best_sw.get("recall"),
            "threshold_sweep": sweep,
            "stratified_f1_at_0.50": stratified,
        }

    summary = {
        "stage1_f1": stage1_f1,
        "stage2_f1": stage2_f1,
        "end_to_end_f1": e2e_f1,
    }
    json_path = out / "f1_scores_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write concise Markdown F1 report
    md_lines: List[str] = ["# Comprehensive F1 Score Report (All Stages)", ""]
    if stage1_f1:
        s1 = stage1_f1[0]
        md_lines.extend(
            [
                f"## Stage 1: YOLOv26m `{s1['mode']}` (Held-Out Test Split)",
                f"- **Overall Precision/Recall F1:** `{s1['overall_pr_f1']:.4f}` | **Macro Class F1:** `{s1['macro_class_f1']:.4f}`",
                "",
                "| Class | Precision | Recall | F1 | mAP@0.5 |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for cname, vals in s1["per_class"].items():
            md_lines.append(
                f"| `{cname}` | {vals['precision']:.4f} | {vals['recall']:.4f} | **{vals['f1']:.4f}** | {vals['mAP50']:.4f} |"
            )
        md_lines.append("")

    if stage2_f1:
        md_lines.extend(
            [
                "## Stage 2: Accident-Type Classifiers (Held-Out Test Crops)",
                "",
                "| Model | Argmax Macro-F1 (95% CI) | Weighted-F1 | Micro-F1 (Acc) | Peak Curve Macro-F1 (@ Conf) | `0_normal` | `1_rear_end` | `2_curve` | `3_left_turn` | `4_red_light` |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m_name, d in stage2_f1.items():
            ci = d.get("argmax_macro_f1_95ci", {})
            pc = d["per_class_f1"]
            pk = f"{d['peak_curve_macro_f1']:.4f} @ {d['peak_curve_confidence']:.3f}" if d.get("peak_curve_macro_f1") is not None else "n/a"
            md_lines.append(
                f"| `{m_name}` | **{d['argmax_macro_f1']:.4f}** (`{ci.get('ci_low', 0):.3f}–{ci.get('ci_high', 0):.3f}`) | "
                f"{d['argmax_weighted_f1']:.4f} | {d['argmax_micro_f1_accuracy']:.4f} | {pk} | "
                f"{pc.get('0_normal_traffic', 0):.3f} | {pc.get('1_rear_end', 0):.3f} | "
                f"{pc.get('2_curve_runoff', 0):.3f} | {pc.get('3_left_turn_merge', 0):.3f} | {pc.get('4_red_light_crash', 0):.3f} |"
            )
        md_lines.append("")

    if e2e_f1:
        md_lines.extend(
            [
                "## End-to-End Two-Stage Pipeline (Held-Out Test Frames)",
                "",
                "| Coupled Pipeline | F1 @ 0.50 | Best Sweep F1 (@ Threshold) | Day F1 | Rain/Glare F1 | Night F1 | Core (`<=0.70`) F1 | Occluded Stress (`>0.70`) F1 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m_name, d in e2e_f1.items():
            lw = d["stratified_f1_at_0.50"].get("lighting_weather", {})
            occ = d["stratified_f1_at_0.50"].get("occlusion_bucket", {})
            md_lines.append(
                f"| `YOLOv26m + {m_name}` | {d.get('f1_at_0.50', 0):.4f} | "
                f"**{d.get('best_sweep_f1', 0):.4f}** @ `{d.get('best_sweep_threshold')}` | "
                f"{lw.get('day', {}).get('f1', 0):.4f} | {lw.get('rain_glare', {}).get('f1', 0):.4f} | "
                f"{lw.get('night', {}).get('f1', 0):.4f} | {occ.get('le_0.70_core', {}).get('f1', 0):.4f} | "
                f"{occ.get('gt_0.70_stress', {}).get('f1', 0):.4f} |"
            )
        md_lines.append("")

    md_path = out / "f1_scores_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Build 4-panel Master F1 Dashboard JPEG & PNG
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Complete F1 Score Analysis — Stage 1, Stage 2 Classifiers & End-to-End Pipeline",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Stage 1 Per-Class F1
    ax1 = axes[0, 0]
    if stage1_f1 and stage1_f1[0]["per_class"]:
        s1 = stage1_f1[0]
        cnames = list(s1["per_class"].keys()) + ["MACRO MEAN"]
        vals = [s1["per_class"][c]["f1"] for c in s1["per_class"]] + [s1["macro_class_f1"]]
        bar_cols = ["#1f77b4"] * len(s1["per_class"]) + ["#d62728"]
        bars = ax1.bar(np.arange(len(cnames)), vals, color=bar_cols, width=0.58)
        for b in bars:
            h_val = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h_val + 0.015, f"{h_val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax1.set_xticks(np.arange(len(cnames)))
        ax1.set_xticklabels(cnames, rotation=22, ha="right", fontsize=9)
        ax1.set_ylim(0, 1.05)
        ax1.set_ylabel("F1 Score")
        ax1.set_title("Stage 1 YOLOv26m 6-Class Held-Out Test F1", fontsize=11.5, fontweight="bold")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax1.text(0.5, 0.5, "No Stage 1 F1 data", ha="center", va="center")

    # Panel 2: Stage 2 Per-Class + Macro + Weighted F1 across all 3 models
    ax2 = axes[0, 1]
    if stage2_f1:
        m_names = list(stage2_f1.keys())
        categories = [
            "0_normal_traffic",
            "1_rear_end",
            "2_curve_runoff",
            "3_left_turn_merge",
            "4_red_light_crash",
            "Macro-F1",
            "Weighted-F1",
        ]
        short_cats = ["normal", "rear_end", "curve", "left_turn", "red_light", "Macro-F1", "Weighted-F1"]
        x = np.arange(len(categories))
        bw = 0.25
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for i, m in enumerate(m_names):
            d = stage2_f1[m]
            ys = [d["per_class_f1"].get(c, 0.0) for c in categories[:5]] + [
                d["argmax_macro_f1"],
                d["argmax_weighted_f1"],
            ]
            bars = ax2.bar(x + (i - (len(m_names) - 1) / 2) * bw, ys, bw, label=m, color=palette[i % len(palette)])
            for b in bars:
                hv = b.get_height()
                if hv >= 0.15:
                    ax2.text(b.get_x() + b.get_width() / 2, hv + 0.01, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
        ax2.set_xticks(x)
        ax2.set_xticklabels(short_cats, rotation=20, ha="right", fontsize=9)
        ax2.set_ylim(0, 1.15)
        ax2.set_ylabel("F1 Score")
        ax2.set_title("Stage 2 Classifiers — Per-Class, Macro & Weighted F1", fontsize=11.5, fontweight="bold")
        ax2.legend(loc="upper right", fontsize=8.5)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax2.text(0.5, 0.5, "No Stage 2 F1 data", ha="center", va="center")

    # Panel 3: Stage 2 All-Classes F1-Confidence Curves Overlay
    ax3 = axes[1, 0]
    if stage2_curves_by_model:
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for i, (m_name, cd) in enumerate(stage2_curves_by_model.items()):
            th = np.asarray(cd["thresholds"], dtype=np.float64)
            ac = np.asarray(cd["all_classes_f1_curve"], dtype=np.float64)
            bf1 = cd["best_all_classes_f1"]
            bconf = cd["best_all_classes_confidence"]
            ax3.plot(th, ac, linewidth=2.4, color=palette[i % len(palette)], label=f"{m_name} ({bf1:.3f} @ {bconf:.2f})")
            ax3.scatter([bconf], [bf1], color=palette[i % len(palette)], s=45, zorder=5)
        ax3.set_xlim(0.0, 1.0)
        ax3.set_ylim(0.0, 0.80)
        ax3.set_xlabel("Confidence Threshold")
        ax3.set_ylabel("All-Classes Mean F1")
        ax3.set_title("Stage 2 All-Classes F1-Confidence Curves (Held-Out Test)", fontsize=11.5, fontweight="bold")
        ax3.legend(loc="lower center", fontsize=9)
        ax3.grid(True, linestyle="--", alpha=0.4)
    else:
        ax3.text(0.5, 0.5, "No Stage 2 curve data", ha="center", va="center")

    # Panel 4: End-to-End Two-Stage Threshold Sweep F1 & Stratified F1
    ax4 = axes[1, 1]
    if e2e_f1:
        palette = ["#d62728", "#2ca02c", "#9467bd"]
        for i, (m_name, d) in enumerate(e2e_f1.items()):
            sw = d.get("threshold_sweep", [])
            if sw:
                ts = [r["threshold"] for r in sw]
                f1s = [r["f1"] for r in sw]
                ax4.plot(
                    ts,
                    f1s,
                    marker="o",
                    linewidth=2.2,
                    color=palette[i % len(palette)],
                    label=f"YOLOv26m + {m_name} (peak {d['best_sweep_f1']:.3f} @ {d['best_sweep_threshold']})",
                )
                for tx, fy in zip(ts, f1s):
                    ax4.text(tx, fy + (0.012 if i == 0 else -0.024), f"{fy:.3f}", ha="center", fontsize=8, color=palette[i % len(palette)])
        # Add concise stratified F1 summary box inside bottom-left of Panel 4
        box_lines = ["Stratified F1 (@ 0.50):"]
        for m_name, d in e2e_f1.items():
            lw = d["stratified_f1_at_0.50"].get("lighting_weather", {})
            occ = d["stratified_f1_at_0.50"].get("occlusion_bucket", {})
            box_lines.append(
                f"{m_name}: day={lw.get('day',{}).get('f1',0):.3f}, "
                f"rain={lw.get('rain_glare',{}).get('f1',0):.3f}, "
                f"night={lw.get('night',{}).get('f1',0):.3f}, "
                f"occ>0.7={occ.get('gt_0.70_stress',{}).get('f1',0):.3f}"
            )
        ax4.text(
            0.03,
            0.06,
            "\n".join(box_lines),
            transform=ax4.transAxes,
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f7f9fc", "edgecolor": "#cbd5e1"},
        )
        ax4.set_xlim(0.20, 0.75)
        ax4.set_ylim(0.55, 1.00)
        ax4.set_xlabel("Accident Confidence Threshold")
        ax4.set_ylabel("End-to-End Binary Accident F1")
        ax4.set_title("End-to-End Two-Stage F1 Sweep & Stratified Ablation", fontsize=11.5, fontweight="bold")
        ax4.legend(loc="upper right", fontsize=8.5)
        ax4.grid(True, linestyle="--", alpha=0.4)
    else:
        ax4.text(0.5, 0.5, "No E2E F1 data", ha="center", va="center")

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    dash_png = out / "f1_scores_all_stages.png"
    dash_jpg = out / "f1_scores_all_stages.jpg"
    fig.savefig(str(dash_png), dpi=180, facecolor="white")
    fig.savefig(str(dash_jpg), format="jpg", dpi=180, facecolor="white", pil_kwargs={"quality": 93})
    saved_dash = {"png": str(dash_png), "jpg": str(dash_jpg)}
    if extra_dashboard_jpg:
        ep = Path(extra_dashboard_jpg)
        ep.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(ep), format="jpg", dpi=180, facecolor="white", pil_kwargs={"quality": 93})
        saved_dash["extra_jpg"] = str(ep)
    plt.close(fig)

    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "dashboard": saved_dash,
        "summary": summary,
    }


def generate_comparison_report(
    results: Dict[str, Any],
    output_dir: str | Path = "logs",
) -> Dict[str, str]:
    """Write side-by-side Markdown report, CSV table, and JSON benchmark artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "benchmark_results.json"
    md_path = out / "benchmark_report.md"
    csv_path = out / "benchmark_summary.csv"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines: List[str] = [
        "# Benchmark & Cross-Domain Evaluation Report",
        "",
    ]

    csv_rows: List[Dict[str, Any]] = []

    stage1 = results.get("stage1", [])
    if stage1:
        lines.extend(
            [
                "## Stage 1: YOLOv26m Detection (6-Class vs Single-Class)",
                "",
                "| Mode | Resolution | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | FPS |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in stage1:
            lines.append(
                f"| {row.get('mode')} | {row.get('imgsz')}x{row.get('imgsz')} | "
                f"{row.get('mAP50', 0):.4f} | {row.get('mAP50_95', 0):.4f} | "
                f"{row.get('precision', 0):.4f} | {row.get('recall', 0):.4f} | {row.get('fps', 0):.1f} |"
            )
            csv_rows.append({"section": "stage1", "name": f"{row.get('mode')}_{row.get('imgsz')}", **row})
        lines.append("")

    stage2 = results.get("stage2", [])
    if stage2:
        lines.extend(
            [
                "## Stage 2: Classifier Comparison (EfficientNet-B7 vs NASNet-A vs ShuffleNetV2)",
                "",
                "| Model | Input | Accuracy | Macro-F1 | FAR (Normal) | PR-AUC | ECE | ms/crop | FPS | Memory (MB) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in stage2:
            lines.append(
                f"| {row.get('model_name')} | {row.get('img_size')}x{row.get('img_size')} | "
                f"{row.get('accuracy', 0):.4f} | {row.get('macro_f1', 0):.4f} | "
                f"{row.get('false_alarm_rate_normal', 0):.4f} | {row.get('pr_auc_accident', 0):.4f} | "
                f"{row.get('ece', 0):.4f} | {row.get('latency_ms_per_crop', 0):.2f} | "
                f"{row.get('throughput_fps', 0):.1f} | {row.get('memory_mb', 0):.1f} |"
            )
            csv_rows.append(
                {
                    "section": "stage2",
                    "name": row.get("model_name"),
                    "accuracy": row.get("accuracy"),
                    "macro_f1": row.get("macro_f1"),
                    "far": row.get("false_alarm_rate_normal"),
                    "pr_auc": row.get("pr_auc_accident"),
                    "ece": row.get("ece"),
                    "latency_ms_per_crop": row.get("latency_ms_per_crop"),
                    "fps": row.get("throughput_fps"),
                    "memory_mb": row.get("memory_mb"),
                }
            )
        lines.append("")

    thai = results.get("thai_cross_domain")
    if thai:
        lines.extend(
            [
                "## Thailand Cross-Domain Generalization (Thai Roadway Surveillance Pool)",
                "",
                f"- **Total Frames:** {thai.get('total_frames')} "
                f"(Positive: {thai.get('positive_frames')}, Normal: {thai.get('normal_frames')})",
                f"- **Frame-Level AUROC:** {thai.get('auroc', 0):.4f} "
                f"(95% CI: {thai.get('auroc_95ci', {}).get('ci_low', 0):.4f}–"
                f"{thai.get('auroc_95ci', {}).get('ci_high', 0):.4f}) "
                f"vs Reference **{thai.get('reference_auroc', THAI_REFERENCE_AUROC):.3f}** "
                f"(Delta: {thai.get('auroc_delta_vs_reference', 0):+.4f})",
                f"- **PR-AUC:** {thai.get('pr_auc', 0):.4f}",
                f"- **False Alarm Rate (FAR):** {thai.get('false_alarm_rate', 0):.4f} "
                f"({thai.get('false_alarms_count', 0)} false alarms)",
                "",
            ]
        )
        csv_rows.append(
            {
                "section": "thai_cross_domain",
                "name": "thai_pool",
                "auroc": thai.get("auroc"),
                "reference_auroc": thai.get("reference_auroc"),
                "pr_auc": thai.get("pr_auc"),
                "far": thai.get("false_alarm_rate"),
            }
        )

    md_path.write_text("\n".join(lines), encoding="utf-8")

    if csv_rows:
        all_keys: List[str] = []
        for r in csv_rows:
            for k in r.keys():
                if k not in all_keys:
                    all_keys.append(k)
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()
            for r in csv_rows:
                writer.writerow(r)
    else:
        csv_path.write_text("section,name\n", encoding="utf-8")

    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "csv": str(csv_path),
    }


def main() -> None:  # pragma: no cover - CLI wrapper
    parser = argparse.ArgumentParser(
        description="Benchmark Stage 1 YOLOv26m, Stage 2 classifiers, and Thai cross-domain test."
    )
    parser.add_argument("--stage1-6class-weights", default=None)
    parser.add_argument("--stage1-single-cls-weights", default=None)
    parser.add_argument("--stage1-6class-yaml", default="configs/accident_data.yaml")
    parser.add_argument("--stage1-single-cls-yaml", default="configs/accident_data_single_cls.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--stage1-split", default="test")
    parser.add_argument("--stage2-test-dir", default="data/stage2_crops/test")
    parser.add_argument("--stage2-checkpoints-dir", default="logs/stage2_classifiers")
    parser.add_argument("--vram-saving", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="logs")
    args = parser.parse_args()

    results: Dict[str, Any] = {"stage1": [], "stage2": []}
    if args.stage1_6class_weights and Path(args.stage1_6class_weights).exists():
        results["stage1"].append(
            evaluate_stage1_yolo(
                weights_path=args.stage1_6class_weights,
                data_yaml=args.stage1_6class_yaml,
                imgsz=args.imgsz,
                single_cls=False,
                split=args.stage1_split,
                device=args.device,
            )
        )
    if args.stage1_single_cls_weights and Path(args.stage1_single_cls_weights).exists():
        results["stage1"].append(
            evaluate_stage1_yolo(
                weights_path=args.stage1_single_cls_weights,
                data_yaml=args.stage1_single_cls_yaml,
                imgsz=args.imgsz,
                single_cls=True,
                split=args.stage1_split,
                device=args.device,
            )
        )

    test_dir = Path(args.stage2_test_dir)
    if test_dir.exists() and any(test_dir.glob("*/*")):
        for m_name in MODEL_SPECS.keys():
            ckpt = Path(args.stage2_checkpoints_dir) / m_name / f"{m_name}_best.pt"
            results["stage2"].append(
                benchmark_stage2_model(
                    model_name=m_name,
                    test_dir=test_dir,
                    checkpoint_path=ckpt if ckpt.exists() else None,
                    vram_saving=args.vram_saving,
                    device=args.device,
                )
            )
    paths = generate_comparison_report(results, output_dir=args.output_dir)
    if results.get("stage2"):
        cm_paths = save_stage2_confusion_matrices(
            results["stage2"],
            output_root=args.stage2_checkpoints_dir,
            comparison_extra_jpg=Path(args.output_dir)
            / "detection_results_jpeg"
            / "stage2_confusion_matrices_comparison.jpg",
        )
        paths["stage2_confusion_matrices"] = cm_paths
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
