"""Deterministic audit logging for cleaning_report.json and dropped_samples.csv."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DROPPED_SAMPLES_COLUMNS = [
    "timestamp_utc",
    "stage",
    "sample_id",
    "source_dataset",
    "file_path",
    "action",
    "reason",
    "details",
]


@dataclass
class DroppedSampleRecord:
    """Audit record for any dropped, quarantined, or modified sample."""

    stage: str
    sample_id: str
    source_dataset: str
    file_path: str
    action: str  # dropped | quarantined | modified | isolated
    reason: str
    details: str = ""
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class AuditLogger:
    """Tracks pipeline cleaning metrics and emits deterministic JSON + CSV audit logs."""

    def __init__(
        self,
        report_path: str | Path = "logs/cleaning_report.json",
        dropped_csv_path: str | Path = "logs/dropped_samples.csv",
    ) -> None:
        self.report_path = Path(report_path)
        self.dropped_csv_path = Path(dropped_csv_path)
        self.records: List[DroppedSampleRecord] = []
        self.counters: Dict[str, Counter[str]] = {}
        self.metadata: Dict[str, Any] = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    def increment(self, stage: str, metric: str, value: int = 1) -> None:
        """Increment a named counter for a pipeline stage."""
        if stage not in self.counters:
            self.counters[stage] = Counter()
        self.counters[stage][metric] += value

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
        """Record a dropped, quarantined, isolated, or modified sample event."""
        rec = DroppedSampleRecord(
            stage=stage,
            sample_id=str(sample_id),
            source_dataset=str(source_dataset),
            file_path=str(file_path),
            action=str(action),
            reason=str(reason),
            details=str(details),
        )
        self.records.append(rec)
        self.increment(stage, f"{action}:{reason}")

    def set_metadata(self, key: str, value: Any) -> None:
        """Store top-level metadata in cleaning_report.json."""
        self.metadata[key] = value

    def build_summary(self) -> Dict[str, Any]:
        """Build JSON-serializable summary of all cleaning actions and counts."""
        action_counts = Counter(r.action for r in self.records)
        reason_counts = Counter(f"{r.stage}/{r.reason}" for r in self.records)
        return {
            **self.metadata,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_events": len(self.records),
            "action_totals": dict(action_counts),
            "reason_totals": dict(reason_counts),
            "stage_counters": {k: dict(v) for k, v in self.counters.items()},
        }

    def save(self) -> None:
        """Persist cleaning_report.json and dropped_samples.csv atomically."""
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.dropped_csv_path.parent.mkdir(parents=True, exist_ok=True)

        summary = self.build_summary()
        tmp_json = self.report_path.with_suffix(".json.tmp")
        with tmp_json.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
        tmp_json.replace(self.report_path)

        tmp_csv = self.dropped_csv_path.with_suffix(".csv.tmp")
        with tmp_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=DROPPED_SAMPLES_COLUMNS)
            writer.writeheader()
            for rec in self.records:
                writer.writerow(asdict(rec))
        tmp_csv.replace(self.dropped_csv_path)


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file safely."""
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}
