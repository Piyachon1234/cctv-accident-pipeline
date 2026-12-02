"""Stage 1 YOLO26m 6-class detector trainer enforcing Thailand Left-Hand Traffic (zero-flip)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.common.config import load_yaml_config


def train_stage1_yolo(
    config_path: str | Path = "configs/train_yolo26m.yaml",
    base_weights: str | Path = "models/base/yolo26m.pt",
    output_weights: str | Path = "models/stage1/yolo26m_best.pt",
    data_yaml: str | Path = "configs/accident_data.yaml",
    epochs: int = 10,
    imgsz: int = 640,
    batch: int = 8,
    device: Optional[str] = None,
    fliplr: float = 0.0,
    flipud: float = 0.0,
) -> Dict[str, Any]:
    """Train YOLO26m with hard LHT zero-flip enforcement and copy best weights to models/stage1/."""
    if float(fliplr) != 0.0 or float(flipud) != 0.0:
        raise ValueError("Thailand Left-Hand Traffic requires fliplr=0.0 and flipud=0.0.")

    cfg = load_yaml_config(config_path) if Path(config_path).exists() else {}
    dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    workers = 0 if dev in ("mps", "cpu") else int(cfg.get("workers", 4))

    from ultralytics import YOLO

    base_p = Path(base_weights)
    if not base_p.exists():
        raise FileNotFoundError(f"Base YOLO26m weights not found: {base_p}")

    project_dir = Path("logs/stage1_yolo26m")
    run_name = f"yolo26m_6class_{imgsz}"
    model = YOLO(str(base_p))
    results = model.train(
        data=str(data_yaml),
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=int(batch),
        device=dev,
        workers=workers,
        project=str(project_dir.resolve()),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        freeze=int(cfg.get("freeze", 10)),
        patience=int(cfg.get("patience", 20)),
        lr0=float(cfg.get("lr0", 0.01)),
        lrf=float(cfg.get("lrf", 0.01)),
        weight_decay=float(cfg.get("weight_decay", 0.0005)),
        seed=int(cfg.get("seed", 42)),
        fliplr=0.0,
        flipud=0.0,
        degrees=float(cfg.get("degrees", 5.0)),
        translate=float(cfg.get("translate", 0.1)),
        scale=float(cfg.get("scale", 0.4)),
        hsv_h=float(cfg.get("hsv_h", 0.015)),
        hsv_s=float(cfg.get("hsv_s", 0.5)),
        hsv_v=float(cfg.get("hsv_v", 0.4)),
        mosaic=float(cfg.get("mosaic", 0.8)),
        close_mosaic=min(int(cfg.get("close_mosaic", 3)), max(1, int(epochs) // 3)),
        plots=True,
    )

    best_src = project_dir / run_name / "weights" / "best.pt"
    out_p = Path(output_weights)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if best_src.exists():
        shutil.copy2(best_src, out_p)

    metrics = {k: round(float(v), 5) for k, v in (getattr(results, "results_dict", {}) or {}).items()}
    summary = {
        "base_weights": str(base_p),
        "output_weights": str(out_p),
        "device": dev,
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "fliplr": 0.0,
        "flipud": 0.0,
        "metrics": metrics,
    }
    (project_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Train Stage 1 YOLO26m 6-class detector (LHT zero-flip).")
    p.add_argument("--config", default="configs/train_yolo26m.yaml")
    p.add_argument("--base-weights", default="models/base/yolo26m.pt")
    p.add_argument("--output-weights", default="models/stage1/yolo26m_best.pt")
    p.add_argument("--data", default="configs/accident_data.yaml")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    print(json.dumps(train_stage1_yolo(
        args.config, args.base_weights, args.output_weights, args.data,
        args.epochs, args.imgsz, args.batch, args.device,
    ), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
