"""Canonical constants, class mappings, seed, and device helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np

# Tier 1: Stage 1 Object & Impact Detection (Dataset A)
STAGE1_6CLASS_NAMES: Dict[int, str] = {
    0: "car",
    1: "motorcycle",
    2: "heavy_vehicle",
    3: "traffic_light_red",
    4: "traffic_light_green",
    5: "accident_impact",
}

STAGE1_SINGLE_CLASS_NAMES: Dict[int, str] = {
    0: "accident_impact",
}

VEHICLE_CLASS_IDS = frozenset({0, 1, 2})
ACCIDENT_IMPACT_CLASS_ID_6CLS = 5
TRAFFIC_LIGHT_RED_ID = 3
TRAFFIC_LIGHT_GREEN_ID = 4

# Tier 3: Stage 2 Event Crop Classification (Dataset B)
STAGE2_CLASS_NAMES: List[str] = [
    "0_normal_traffic",
    "1_rear_end",
    "2_curve_runoff",
    "3_left_turn_merge",
    "4_red_light_crash",
]

STAGE2_NAME_TO_IDX: Dict[str, int] = {
    name: idx for idx, name in enumerate(STAGE2_CLASS_NAMES)
}

ACCIDENT_CLASSES: List[str] = STAGE2_CLASS_NAMES[1:]
NORMAL_CLASS_NAME: str = "0_normal_traffic"
NORMAL_CLASS_IDX: int = 0

# Tier 2: Per-camera static ROI polygon names
ZONE_NAMES: List[str] = [
    "Curve_Boundary_Zone",
    "Left_Turn_Merge_Zone",
    "Intersection_Conflict_Zone",
]

# Published Thailand cross-domain reference AUROC (Thai Roadway Surveillance Pool 2026)
THAI_REFERENCE_AUROC: float = 0.959

# Supported image/video file extensions
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".ts", ".flv", ".webm"})


def get_project_root() -> Path:
    """Return repository root directory."""
    return Path(__file__).resolve().parents[2]


def seed_everything(seed: int = 42) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def select_device(preferred: str | None = None) -> str:
    """Select best compute device (cuda -> mps -> cpu), respecting explicit override."""
    if preferred and preferred.lower() != "auto":
        return preferred
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
