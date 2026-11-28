"""Stage 1 YOLOv26m training wrapper enforcing Left-Hand Traffic preservation (fliplr=0.0),
backbone freezing (freeze=10), and clean 6-class vs single_cls=True routing.

Reference: Technical Specification Section 5
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

from src.common.constants import seed_everything, select_device
from src.common.logging_utils import load_yaml_config


def enforce_left_hand_traffic_safety(train_args: Dict[str, Any]) -> None:
    """Reject any non-zero horizontal/vertical flip that would corrupt Thailand LHT semantics."""
    fliplr = float(train_args.get("fliplr", 0.0))
    flipud = float(train_args.get("flipud", 0.0))
    if fliplr != 0.0:
        raise ValueError(
            f"Critical Left-Hand Traffic Violation: fliplr must be 0.0, got {fliplr}. "
            "Horizontal flipping converts 3_left_turn_merge into a right-turn maneuver."
        )
    if flipud != 0.0:
        raise ValueError(
            f"Critical Orientation Violation: flipud must be 0.0, got {flipud}."
        )


def validate_dataset_yaml_for_mode(data_yaml_path: str | Path, single_cls: bool) -> Dict[str, Any]:
    """Verify dataset YAML matches single_cls mode so normal vehicles don't collapse into impact."""
    data_cfg = load_yaml_config(data_yaml_path)
    nc = int(data_cfg.get("nc", 0))
    names = data_cfg.get("names", {})
    if single_cls:
        if nc != 1:
            raise ValueError(
                f"single_cls=True must point to a 1-class (accident_impact-only) YAML (nc=1), "
                f"got nc={nc} in {data_yaml_path}. Passing a 6-class YAML would collapse cars "
                "and traffic lights into accident_impact."
            )
    else:
        if nc != 6:
            raise ValueError(
                f"single_cls=False requires 6-class Dataset A YAML (nc=6), "
                f"got nc={nc} in {data_yaml_path}. Names={names}"
            )
    return data_cfg


def build_yolo_train_args(
    config: Dict[str, Any],
    single_cls: Optional[bool] = None,
    imgsz: Optional[int] = None,
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    weights: Optional[str] = None,
    data_yaml: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Build validated Ultralytics YOLO26m training keyword arguments."""
    use_single_cls = (
        bool(config.get("single_cls", False)) if single_cls is None else bool(single_cls)
    )
    resolved_imgsz = int(imgsz if imgsz is not None else config.get("imgsz", 1280))
    if resolved_imgsz not in (640, 1280):
        raise ValueError(
            f"PDF benchmark specification requires imgsz 640 or 1280, got {resolved_imgsz}"
        )

    if data_yaml is not None:
        resolved_data = data_yaml
    else:
        resolved_data = (
            str(config.get("data_single_cls", "configs/accident_data_single_cls.yaml"))
            if use_single_cls
            else str(config.get("data_6class", "configs/accident_data.yaml"))
        )

    validate_dataset_yaml_for_mode(resolved_data, single_cls=use_single_cls)

    dev = select_device(device)
    workers = 0 if dev in ("cpu", "mps") else int(config.get("workers", 8))
    resolved_epochs = int(epochs if epochs is not None else config.get("epochs", 100))
    resolved_project = str(Path(config.get("project", "logs/stage1_yolo26m")).resolve())
    resolved_close_mosaic = min(
        int(config.get("close_mosaic", 10)),
        max(2, resolved_epochs // 3),
    )

    mode_tag = "single_cls" if use_single_cls else "6class"
    resolved_name = f"yolo26m_{mode_tag}_{resolved_imgsz}"

    train_args: Dict[str, Any] = {
        "data": resolved_data,
        "epochs": resolved_epochs,
        "batch": int(batch if batch is not None else config.get("batch", 16)),
        "imgsz": resolved_imgsz,
        "patience": int(config.get("patience", 20)),
        "freeze": int(config.get("freeze", 10)),
        "single_cls": use_single_cls,
        "optimizer": str(config.get("optimizer", "auto")),
        "lr0": float(config.get("lr0", 0.01)),
        "lrf": float(config.get("lrf", 0.01)),
        "weight_decay": float(config.get("weight_decay", 0.0005)),
        "workers": workers,
        "seed": int(config.get("seed", 42)),
        "deterministic": False if dev == "mps" else True,
        "project": resolved_project,
        "name": resolved_name,
        "device": dev,
        # Hard-enforced Left-Hand Traffic & CCTV orientation safety
        "fliplr": float(config.get("fliplr", 0.0)),
        "flipud": float(config.get("flipud", 0.0)),
        "degrees": min(5.0, float(config.get("degrees", 5.0))),
        "translate": float(config.get("translate", 0.1)),
        "scale": float(config.get("scale", 0.4)),
        "hsv_h": float(config.get("hsv_h", 0.015)),
        "hsv_s": float(config.get("hsv_s", 0.5)),
        "hsv_v": float(config.get("hsv_v", 0.4)),
        "mosaic": float(config.get("mosaic", 0.8)),
        "close_mosaic": resolved_close_mosaic,
        "exist_ok": True,
    }
    enforce_left_hand_traffic_safety(train_args)

    model_weights = str(weights if weights is not None else config.get("model", "yolo26m.pt"))
    return {"weights": model_weights, "train_args": train_args}


def train_stage1(
    config_path: str | Path = "configs/train_yolo26m.yaml",
    single_cls: Optional[bool] = None,
    imgsz: Optional[int] = None,
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    weights: Optional[str] = None,
    data_yaml: Optional[str] = None,
    device: Optional[str] = None,
    export_onnx: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Train YOLOv26m Stage 1 detector (6-class or single_cls=True)."""
    config = load_yaml_config(config_path)
    seed_everything(int(config.get("seed", 42)))

    spec = build_yolo_train_args(
        config=config,
        single_cls=single_cls,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        weights=weights,
        data_yaml=data_yaml,
        device=device,
    )
    if dry_run:
        return {"dry_run": True, **spec}

    from ultralytics import YOLO

    model = YOLO(spec["weights"])
    results = model.train(**spec["train_args"])
    exported_path = None
    if export_onnx:
        exported_path = model.export(format="onnx", imgsz=spec["train_args"]["imgsz"])
    return {"dry_run": False, "spec": spec, "results": results, "onnx_path": exported_path}


def main() -> None:  # pragma: no cover - CLI wrapper
    import json

    parser = argparse.ArgumentParser(
        description="Train Stage 1 YOLOv26m detector (6-class or single_cls=True)."
    )
    parser.add_argument("--config", default="configs/train_yolo26m.yaml")
    parser.add_argument("--single-cls", action="store_true", help="Train accident_impact-only mode")
    parser.add_argument("--imgsz", type=int, choices=[640, 1280], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--data", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out = train_stage1(
        config_path=args.config,
        single_cls=args.single_cls if args.single_cls else None,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        weights=args.weights,
        data_yaml=args.data,
        device=args.device,
        export_onnx=args.export_onnx,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
