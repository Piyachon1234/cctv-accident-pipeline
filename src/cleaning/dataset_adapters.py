"""Dataset ingestion adapters mapping international benchmarks and Thai CCTV sources
to the unified canonical manifest schema.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.cleaning.label_validator import YoloBox
from src.common.constants import (
    ACCIDENT_IMPACT_CLASS_ID_6CLS,
    IMAGE_EXTENSIONS,
    NORMAL_CLASS_NAME,
    VIDEO_EXTENSIONS,
)


@dataclass
class CanonicalSampleRecord:
    """Unified provenance metadata tracked across cleaning, splitting, and ablation."""

    sample_id: str
    video_id: str
    camera_id: str
    source_dataset: str
    image_path: str
    label_path: str = ""
    incident_id: str = ""
    viewpoint: str = "cctv"  # cctv | dashcam
    is_synthetic: bool = False
    lighting_weather: str = "day"  # day | night | rain_glare
    occlusion_ratio: float = 0.0
    stress_test_occluded: bool = False
    accident_class: str = NORMAL_CLASS_NAME
    split: str = "train"
    frame_idx: int = 0
    timestamp_sec: float = 0.0
    width: int = 1280
    height: int = 720
    sha256: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest for provenance reproducibility."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def map_source_label_to_stage2(raw_label: str) -> str:
    """Normalize source-specific accident taxonomy names to the 5 Stage 2 classes."""
    norm = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "normal": "0_normal_traffic",
        "normal_traffic": "0_normal_traffic",
        "0_normal_traffic": "0_normal_traffic",
        "negative": "0_normal_traffic",
        "rear_end": "1_rear_end",
        "1_rear_end": "1_rear_end",
        "curve_runoff": "2_curve_runoff",
        "single_vehicle": "2_curve_runoff",
        "rollover": "2_curve_runoff",
        "2_curve_runoff": "2_curve_runoff",
        "left_turn_merge": "3_left_turn_merge",
        "sideswipe": "3_left_turn_merge",
        "3_left_turn_merge": "3_left_turn_merge",
        "red_light_crash": "4_red_light_crash",
        "t_bone": "4_red_light_crash",
        "signalized_intersection": "4_red_light_crash",
        "4_red_light_crash": "4_red_light_crash",
    }
    return mapping.get(norm, "0_normal_traffic")


def load_dataset_metadata(raw_dir: str | Path, source_dataset: str) -> List[Dict[str, Any]]:
    """Discover raw videos/images & optional metadata.json/jsonl for a given source dataset."""
    root = Path(raw_dir)
    if not root.exists():
        return []

    meta_file = root / "metadata.jsonl"
    if meta_file.exists():
        records = []
        for line in meta_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                rec.setdefault("source_dataset", source_dataset)
                rec["accident_class"] = map_source_label_to_stage2(
                    str(rec.get("accident_class", "0_normal_traffic"))
                )
                records.append(rec)
        return records

    non_data_dirs = {"supplementary", "weights", "code", "__macosx"}
    discovered: List[Dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(
            part.startswith(("_", ".")) or part.lower() in non_data_dirs
            for part in rel_parts[:-1]
        ):
            continue
        ext = path.suffix.lower()
        if ext in VIDEO_EXTENSIONS or ext in IMAGE_EXTENSIONS:
            is_synth = "carla" in str(path).lower() or "synthetic" in str(path).lower()
            is_dashcam = source_dataset.lower() in {"ccd", "car_crash_dataset", "dashcam"}
            acc_cls = map_source_label_to_stage2(path.parent.name)
            discovered.append(
                {
                    "sample_id": f"{source_dataset}_{path.stem}",
                    "video_id": f"{source_dataset}_{path.stem}",
                    "camera_id": f"{source_dataset}_cam",
                    "source_dataset": source_dataset,
                    "file_path": str(path),
                    "is_synthetic": is_synth,
                    "viewpoint": "dashcam" if is_dashcam else "cctv",
                    "accident_class": acc_cls,
                }
            )
    return discovered


def _map_object_label_to_tier1(raw_label: str) -> Optional[int]:
    """Map heterogeneous source object label strings to Tier 1 6-class IDs."""
    lbl = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if lbl in {"car", "sedan", "pickup", "suv", "van", "taxi", "vehicle"}:
        return 0
    if lbl in {"motorcycle", "motorbike", "bicycle", "scooter", "bike", "2_wheeler"}:
        return 1
    if lbl in {"bus", "truck", "heavy_vehicle", "trailer", "lorry", "pickup_truck"}:
        return 2
    if lbl in {"traffic_light_red", "red_light"}:
        return 3
    if lbl in {"traffic_light_green", "traffic_light_yellow", "green_light"}:
        return 4
    if lbl in {"accident", "accident_impact", "crash", "collision", "impact"}:
        return ACCIDENT_IMPACT_CLASS_ID_6CLS
    return None


def parse_cadp_vatic_file(
    vatic_path: str | Path,
    img_w: int,
    img_h: int,
) -> Dict[int, List[YoloBox]]:
    """Parse CADP VATIC annotation file into {frame_idx: [YoloBox, ...]}."""
    frame_boxes: Dict[int, List[YoloBox]] = {}
    p = Path(vatic_path)
    if not p.exists():
        return frame_boxes

    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 10:
            continue
        try:
            xmin, ymin, xmax, ymax = (float(parts[i]) for i in range(1, 5))
            frame_idx = int(parts[5])
            lost = int(parts[6])
            label = " ".join(parts[9:]).strip('"').strip("'")
        except ValueError:
            continue
        if lost == 1:
            continue
        cls_id = _map_object_label_to_tier1(label)
        if cls_id is None:
            continue
        bw = max(0.0, xmax - xmin)
        bh = max(0.0, ymax - ymin)
        if bw <= 0 or bh <= 0:
            continue
        xc = max(0.0, min(1.0, (xmin + bw / 2.0) / max(1, img_w)))
        yc = max(0.0, min(1.0, (ymin + bh / 2.0) / max(1, img_h)))
        nw = max(0.0, min(1.0, bw / max(1, img_w)))
        nh = max(0.0, min(1.0, bh / max(1, img_h)))
        frame_boxes.setdefault(frame_idx, []).append(
            YoloBox(cls_id, xc, yc, nw, nh)
        )
    return frame_boxes


def parse_accident_benchmark_metadata(meta_path: str | Path) -> List[Dict[str, Any]]:
    """Parse ACCIDENT benchmark CSV/JSON metadata into canonical video records."""
    p = Path(meta_path)
    if not p.exists():
        return []
    records: List[Dict[str, Any]] = []
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = raw if isinstance(raw, list) else raw.get("clips", raw.get("data", []))
    else:
        with p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    for idx, row in enumerate(rows):
        vid = str(row.get("video_id") or row.get("clip_id") or f"accident_{idx:04d}")
        coll = str(row.get("collision_type") or row.get("accident_type") or "normal")
        is_synth = str(row.get("is_synthetic", row.get("source", ""))).lower() in {
            "1",
            "true",
            "yes",
            "carla",
        }
        records.append(
            {
                "sample_id": vid,
                "video_id": vid,
                "camera_id": str(row.get("camera_id") or f"acc_cam_{idx}"),
                "source_dataset": "accident_benchmark",
                "file_path": str(row.get("file_path") or row.get("video_path") or ""),
                "is_synthetic": is_synth,
                "accident_class": map_source_label_to_stage2(coll),
                "subtype_label_source": "gt_metadata",
                "extra": dict(row),
            }
        )
    return records


def parse_tumtraf_openlabel_file(
    openlabel_path: str | Path,
    img_w: int,
    img_h: int,
) -> Dict[int, List[YoloBox]]:
    """Parse TUMTraf-A ASAM OpenLABEL JSON 2D boxes into {frame_idx: [YoloBox, ...]}."""
    frame_boxes: Dict[int, List[YoloBox]] = {}
    p = Path(openlabel_path)
    if not p.exists():
        return frame_boxes
    data = json.loads(p.read_text(encoding="utf-8"))
    ol = data.get("openlabel", data)
    frames = ol.get("frames", {})
    for f_key, f_val in frames.items():
        try:
            f_idx = int(f_key)
        except ValueError:
            f_idx = 0
        objects = f_val.get("objects", {})
        for obj in objects.values():
            obj_data = obj.get("object_data", {})
            raw_type = str(obj_data.get("type") or obj.get("type") or "")
            cls_id = _map_object_label_to_tier1(raw_type)
            if cls_id is None:
                continue
            for bb in obj_data.get("bbox", []):
                vals = bb.get("val", [])
                if len(vals) != 4:
                    continue
                # OpenLABEL bbox val: [cx, cy, w, h] in pixels
                cx, cy, bw, bh = (float(v) for v in vals)
                if bw <= 0 or bh <= 0:
                    continue
                frame_boxes.setdefault(f_idx, []).append(
                    YoloBox(
                        cls_id,
                        max(0.0, min(1.0, cx / max(1, img_w))),
                        max(0.0, min(1.0, cy / max(1, img_h))),
                        max(0.0, min(1.0, bw / max(1, img_w))),
                        max(0.0, min(1.0, bh / max(1, img_h))),
                    )
                )
    return frame_boxes


def parse_thai_roadway_pool(pool_dir: str | Path) -> List[Dict[str, Any]]:
    """Parse held-out Thai Roadway Surveillance Pool frames and optional YOLO labels."""
    return load_dataset_metadata(pool_dir, source_dataset="thai_cross_domain_test")


def write_manifest_jsonl(
    records: List[Dict[str, Any]],
    manifest_path: str | Path = "data/cleaned/manifest.jsonl",
) -> Path:
    """Persist canonical sample records to JSONL."""
    out = Path(manifest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            clean_rec = {k: v for k, v in rec.items() if k != "frame_bgr"}
            f.write(json.dumps(clean_rec, sort_keys=True) + "\n")
    return out
