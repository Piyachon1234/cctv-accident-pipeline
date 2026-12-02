"""Shared constants, YAML/JSONL I/O, and CSV audit logging."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import yaml

STAGE1_CLASS_NAMES: Dict[int, str] = {
    0: "car",
    1: "motorcycle",
    2: "heavy_vehicle",
    3: "traffic_light_red",
    4: "traffic_light_green",
    5: "accident_impact",
}
VEHICLE_CLASS_IDS = (0, 1, 2)
TRAFFIC_LIGHT_CLASS_IDS = (3, 4)
ACCIDENT_IMPACT_CLASS_ID = 5

STAGE2_CLASS_NAMES: List[str] = [
    "0_normal_traffic",
    "1_rear_end",
    "2_curve_runoff",
    "3_left_turn_merge",
    "4_red_light_crash",
]
NORMAL_CLASS_NAME = "0_normal_traffic"
ACCIDENT_CLASS_NAMES = STAGE2_CLASS_NAMES[1:]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MODELS_DIR = Path("models")


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return p


@dataclass
class AuditEvent:
    timestamp_utc: str
    stage: str
    sample_id: str
    source_dataset: str
    file_path: str
    action: str
    reason: str
    details: str = ""


class AuditLogger:
    """In-memory CSV logger recording every dropped or modified sample."""

    def __init__(self, csv_path: str | Path = "logs/dropped_samples.csv") -> None:
        self.csv_path = Path(csv_path)
        self.events: List[AuditEvent] = []

    def log_event(
        self,
        stage: str,
        sample_id: str,
        source_dataset: str,
        file_path: str | Path,
        action: str,
        reason: str,
        details: str = "",
    ) -> None:
        self.events.append(
            AuditEvent(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                stage=stage,
                sample_id=str(sample_id),
                source_dataset=str(source_dataset),
                file_path=str(file_path),
                action=action,
                reason=reason,
                details=details,
            )
        )

    def save(self) -> Path:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        fields = list(AuditEvent.__dataclass_fields__.keys())
        with self.csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for ev in self.events:
                writer.writerow(asdict(ev))
        return self.csv_path
