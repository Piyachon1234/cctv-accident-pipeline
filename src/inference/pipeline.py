"""Real-time two-stage CCTV accident inference pipeline loading unified models/ checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from src.cleaning.build_datasets import crop_with_context
from src.cleaning.clean_and_split import PrivacySanitizer
from src.common.config import NORMAL_CLASS_NAME, STAGE2_CLASS_NAMES, VEHICLE_CLASS_IDS
from src.inference.alerts import AlertDispatcher, AlertPayload, EmailAlertNotifier
from src.inference.tracker_roi import AccidentRuleEvaluator, Detection, SimpleIOUTracker, ZoneManager
from src.training.stage2_models import build_stage2_model, preprocess_crop_for_model, select_device
from src.training.stage2_train import apply_meta_stacker


class Stage1Detector:
    """Ultralytics YOLO26m 6-class Stage 1 detector."""

    def __init__(self, weights_path: str | Path = "models/stage1/yolo26m_best.pt", conf: float = 0.25, device: Optional[str] = None) -> None:
        from ultralytics import YOLO

        self.weights_path = Path(weights_path)
        self.conf = float(conf)
        self.device = select_device(device)
        self.model = YOLO(str(self.weights_path))

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        res = self.model.predict(frame_bgr, conf=self.conf, device=self.device, verbose=False)
        out: List[Detection] = []
        if res and res[0].boxes is not None:
            boxes = res[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for b, c, cid in zip(xyxy, confs, clss):
                out.append(Detection((float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(c), int(cid)))
        return out


class Stage2Verifier:
    """Single Stage 2 classifier checkpoint verifier with temperature calibration."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        custom_predictor: Optional[Callable[[np.ndarray], Dict[str, float]]] = None,
    ) -> None:
        self.custom_predictor = custom_predictor
        self.device = select_device(device)
        self.class_names = list(STAGE2_CLASS_NAMES)
        self.temperature = 1.0
        self.per_class_thresholds: Dict[str, float] = {}
        self.model_name = "shufflenet_v2_x2_0"
        self.vram_saving = True
        self.model = None

        if custom_predictor is None:
            if not checkpoint_path:
                raise ValueError("Stage2Verifier requires checkpoint_path or custom_predictor.")
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            self.model_name = str(ckpt["model_name"])
            self.class_names = list(ckpt.get("class_names", STAGE2_CLASS_NAMES))
            self.vram_saving = bool(ckpt.get("vram_saving", True))
            t = float(ckpt.get("temperature", 1.0))
            self.temperature = t if math.isfinite(t) and t > 0 else 1.0
            self.per_class_thresholds = {str(k): float(v) for k, v in (ckpt.get("per_class_thresholds") or {}).items()}
            self.model = build_stage2_model(self.model_name, len(self.class_names), pretrained=False)
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_raw_logits(self, crop_bgr: np.ndarray) -> np.ndarray:
        assert self.model is not None
        x = preprocess_crop_for_model(crop_bgr, self.model_name, self.vram_saving).to(self.device)
        return self.model(x).float().squeeze(0).cpu().numpy()

    def predict_probs(self, crop_bgr: np.ndarray) -> Dict[str, float]:
        if self.custom_predictor is not None:
            return self.custom_predictor(crop_bgr)
        z = self.predict_raw_logits(crop_bgr) / max(self.temperature, 0.05)
        z = z - float(np.max(z))
        e = np.exp(z)
        p = e / max(1e-9, float(e.sum()))
        return {c: float(p[i]) for i, c in enumerate(self.class_names)}


class Stage2EnsembleVerifier:
    """Loads models/stage2/meta_stacker.json (all 3 architectures across folds) for live inference."""

    def __init__(self, meta_stacker_path: str | Path = "models/stage2/meta_stacker.json", device: Optional[str] = None) -> None:
        self.meta = json.loads(Path(meta_stacker_path).read_text(encoding="utf-8"))
        self.device = select_device(device)
        self.class_names = list(STAGE2_CLASS_NAMES)
        self.per_class_thresholds = {str(k): float(v) for k, v in (self.meta.get("per_class_thresholds") or {}).items()}
        self.members: Dict[str, List[Stage2Verifier]] = {
            nm: [Stage2Verifier(p, device=self.device) for p in paths]
            for nm, paths in self.meta["member_checkpoints"].items()
        }

    def predict_probs(self, crop_bgr: np.ndarray) -> Dict[str, float]:
        raw_by_member: Dict[str, np.ndarray] = {}
        for nm, fold_vers in self.members.items():
            mean_z = np.mean([v.predict_raw_logits(crop_bgr) for v in fold_vers], axis=0, keepdims=True)
            raw_by_member[nm] = mean_z
        probs = apply_meta_stacker(self.meta, raw_by_member)[0]
        return {c: float(probs[i]) for i, c in enumerate(self.class_names)}


class AccidentInferencePipeline:
    """End-to-end real-time CCTV accident detection, ROI rules, Stage 2 verification, PDPA blur & alerting."""

    def __init__(
        self,
        stage1: Any,
        stage2: Any,
        zones_path: str | Path = "configs/zones.json",
        alert_dispatcher: Optional[AlertDispatcher] = None,
        confidence_threshold: float = 0.55,
        privacy_blur: bool = True,
    ) -> None:
        self.stage1 = stage1
        self.stage2 = stage2
        self.zone_manager = ZoneManager(zones_path)
        self.tracker = SimpleIOUTracker()
        self.rules = AccidentRuleEvaluator(self.zone_manager)
        self.alerts = alert_dispatcher or AlertDispatcher()
        self.confidence_threshold = float(confidence_threshold)
        self.sanitizer = PrivacySanitizer() if privacy_blur else None

    def process_frame(self, frame_bgr: np.ndarray, timestamp_sec: float, camera_id: str = "cam_01") -> Dict[str, Any]:
        detections = self.stage1.detect(frame_bgr)
        tracks = self.tracker.update(detections, timestamp_sec)
        candidates = self.rules.evaluate_all(tracks, detections, timestamp_sec, camera_id)
        veh_boxes = [d.bbox_xyxy for d in detections if d.class_id in VEHICLE_CLASS_IDS]

        dispatched: List[Dict[str, Any]] = []
        verified: List[Dict[str, Any]] = []
        taus = getattr(self.stage2, "per_class_thresholds", {}) or {}

        for cand in candidates:
            crop, _, reason = crop_with_context(frame_bgr, cand.bbox_xyxy, pad_ratio=0.20)
            if crop is None:
                continue
            probs = self.stage2.predict_probs(crop)
            top_cls, top_p = max(probs.items(), key=lambda kv: kv[1])
            req_tau = max(self.confidence_threshold, float(taus.get(top_cls, self.confidence_threshold)))
            rec = {"candidate_type": cand.candidate_type, "predicted_class": top_cls, "confidence": round(top_p, 4), "bbox_xyxy": list(cand.bbox_xyxy), "probabilities": {k: round(v, 4) for k, v in probs.items()}}
            verified.append(rec)

            if top_cls != NORMAL_CLASS_NAME and top_p >= req_tau:
                snap = frame_bgr.copy()
                if self.sanitizer is not None:
                    snap, _ = self.sanitizer.sanitize_frame(snap, vehicle_boxes_xyxy=veh_boxes, force=True)
                x1, y1, x2, y2 = (int(v) for v in cand.bbox_xyxy)
                cv2.rectangle(snap, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(snap, f"{top_cls} {top_p:.0%}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                payload = AlertPayload(
                    camera_id=camera_id,
                    accident_type=top_cls,
                    confidence=round(top_p, 4),
                    bbox_xyxy=cand.bbox_xyxy,
                    probabilities=rec["probabilities"],
                    rule_evidence=cand.rule_evidence,
                )
                sent = self.alerts.dispatch(payload, frame_bgr=snap)
                if sent:
                    dispatched.append(sent)

        return {"detections": len(detections), "tracks": len(tracks), "candidates": len(candidates), "verified": verified, "alerts": dispatched}

    def run_video(self, source: str | Path, camera_id: str = "cam_01", max_frames: Optional[int] = None) -> Dict[str, Any]:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise FileNotFoundError(f"Unable to open video source: {source}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        frames, alerts = 0, []
        try:
            while True:
                if max_frames and frames >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                res = self.process_frame(frame, frames / max(fps, 1.0), camera_id=camera_id)
                alerts.extend(res["alerts"])
                frames += 1
        finally:
            cap.release()
        return {"source": str(source), "frames_processed": frames, "alerts_dispatched": len(alerts)}


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Run 2-stage CCTV accident detection pipeline.")
    p.add_argument("--source", required=True, help="Video file or RTSP stream URL")
    p.add_argument("--camera-id", default="cam_01")
    p.add_argument("--stage1", default="models/stage1/yolo26m_best.pt")
    p.add_argument("--stage2-meta", default="models/stage2/meta_stacker.json")
    p.add_argument("--zones", default="configs/zones.json")
    p.add_argument("--conf", type=float, default=0.55)
    p.add_argument("--webhook-url", default=None)
    p.add_argument("--email-to", default=None)
    p.add_argument("--smtp-host", default=None)
    p.add_argument("--smtp-port", type=int, default=587)
    p.add_argument("--smtp-user", default=None)
    p.add_argument("--email-from", default=None)
    p.add_argument("--smtp-ssl", action="store_true")
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args()

    notifiers = []
    if args.email_to:
        if not args.smtp_host:
            raise SystemExit("--smtp-host is required when --email-to is set.")
        notifiers.append(EmailAlertNotifier(
            smtp_host=args.smtp_host, to_addrs=args.email_to, from_addr=args.email_from,
            smtp_port=args.smtp_port, username=args.smtp_user, use_ssl=args.smtp_ssl,
        ))
    dispatcher = AlertDispatcher(webhook_url=args.webhook_url, notifiers=notifiers)
    pipe = AccidentInferencePipeline(
        stage1=Stage1Detector(args.stage1),
        stage2=Stage2EnsembleVerifier(args.stage2_meta),
        zones_path=args.zones,
        alert_dispatcher=dispatcher,
        confidence_threshold=args.conf,
    )
    print(json.dumps(pipe.run_video(args.source, args.camera_id, args.max_frames), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
