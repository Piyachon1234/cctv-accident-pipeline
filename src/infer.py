"""Real-time two-stage CCTV inference: IoU tracker, 4 Thailand LHT ROI rules, PDPA blur & alerting."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from src.alerts import AlertDispatcher, AlertPayload, EmailAlertNotifier
from src.common import ACCIDENT_IMPACT_CLASS_ID, NORMAL_CLASS_NAME, STAGE2_CLASS_NAMES, VEHICLE_CLASS_IDS
from src.data import PrivacySanitizer, compute_iou_xyxy, crop_with_context
from src.models import build_stage2_model, preprocess_crop, select_device
from src.train import apply_meta_stacker


@dataclass
class Detection:
    bbox_xyxy: Tuple[float, float, float, float]  # พิกัดกรอบวัตถุ (x1, y1, x2, y2) จาก Stage 1 YOLO
    confidence: float  # ความมั่นใจของกรอบที่ตรวจพบ (0.0-1.0)
    class_id: int  # รหัสคลาสวัตถุ (0-5 ตาม STAGE1_CLASS_NAMES)


@dataclass
class TrackedObject:
    track_id: int  # รหัสติดตามเฉพาะของรถแต่ละคันข้ามเฟรม
    class_id: int  # รหัสคลาสยานพาหนะ (0=car, 1=motorcycle, 2=heavy_vehicle)
    bbox_xyxy: Tuple[float, float, float, float]  # พิกัดกรอบรถในเฟรมล่าสุด
    last_ts: float  # เวลาของเฟรมล่าสุดที่เห็นรถคันนี้ (วินาที)
    speed: float = 0.0  # ความเร็วการเคลื่อนที่ของรถ (พิกเซล/วินาที)
    accel: float = 0.0  # ความเร่ง/ความหน่วง (พิกเซล/วินาที², ติดลบมาก = เบรคกะทันหัน/ชน)
    angle_deg: float = 0.0  # มุมทิศทางการเคลื่อนที่ของรถ (0-360 องศา)
    missed: int = 0  # จำนวนเฟรมต่อเนื่องที่ตรวจไม่พบรถคันนี้ ใช้ตัด track ที่ออกนอกจอ

    @property
    def is_vehicle(self) -> bool:
        return self.class_id in VEHICLE_CLASS_IDS

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.bbox_xyxy[0] + self.bbox_xyxy[2]) / 2.0, (self.bbox_xyxy[1] + self.bbox_xyxy[3]) / 2.0)


@dataclass
class CandidateEvent:
    candidate_type: str  # ประเภทเหตุต้องสงสัยเบื้องต้นจากกฎเรขาคณิตหรือจุดชน Stage 1
    bbox_xyxy: Tuple[float, float, float, float]  # กรอบจุดเกิดเหตุที่จะครอปส่งให้ Stage 2 ยืนยัน
    track_ids: List[int] = field(default_factory=list)  # รายการ track_id ของรถที่เกี่ยวข้องในเหตุการณ์
    rule_evidence: Dict[str, Any] = field(default_factory=dict)  # หลักฐานประกอบจากกฎ (เช่น IoU, สถานะไฟจราจร, ออกนอกขอบถนน)


def _ang_diff(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)  # d: ผลต่างมุมดิบ ก่อนพับให้อยู่ในช่วงมุมแหลม-ป้าน 0-180 องศา
    return min(d, 360.0 - d)


def _union(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float, float]:
    return (min(float(a[0]), float(b[0])), min(float(a[1]), float(b[1])), max(float(a[2]), float(b[2])), max(float(a[3]), float(b[3])))


class SimpleIOUTracker:
    def __init__(self, iou_thresh: float = 0.25, max_missed: int = 12) -> None:
        # iou_thresh: เกณฑ์ IoU ขั้นต่ำสำหรับจับคู่รถเดิม, max_missed: เฟรมสูงสุดก่อนลบ track, _nid: ตัวนับ track_id ใหม่, _tracks: dict รถที่กำลังติดตาม
        self.iou_thresh, self.max_missed, self._nid, self._tracks = iou_thresh, max_missed, 1, {}

    def update(self, detections: Sequence[Detection], ts: float) -> List[TrackedObject]:
        vehs = [d for d in detections if d.class_id in VEHICLE_CLASS_IDS]  # vehs: กรองเฉพาะกรอบที่เป็นยานพาหนะ
        # pairs: ลิสต์คู่ (IoU, track_id, ดัชนี detection) ที่คลาสตรงและ IoU ผ่านเกณฑ์ เรียงจาก IoU สูงสุดก่อน
        pairs = sorted(((compute_iou_xyxy(tr.bbox_xyxy, d.bbox_xyxy), tid, di) for tid, tr in self._tracks.items() for di, d in enumerate(vehs) if d.class_id == tr.class_id and compute_iou_xyxy(tr.bbox_xyxy, d.bbox_xyxy) >= self.iou_thresh), reverse=True)
        mt, md = set(), set()  # mt/md: เซต track_id และ detection ที่ถูกจับคู่ไปแล้วในเฟรมนี้
        for _, tid, di in pairs:
            if tid in mt or di in md:
                continue
            mt.add(tid); md.add(di)
            tr, d = self._tracks[tid], vehs[di]  # tr: ออบเจ็กต์รถเดิม, d: กรอบที่ตรวจพบใหม่
            dt, (ox, oy) = max(1e-3, ts - tr.last_ts), tr.center  # dt: ช่วงเวลาระหว่างเฟรม, (ox,oy): จุดศูนย์กลางเดิม
            tr.bbox_xyxy = d.bbox_xyxy
            nx, ny = tr.center  # (nx,ny): จุดศูนย์กลางตำแหน่งใหม่
            spd = math.hypot(nx - ox, ny - oy) / dt  # spd: ความเร็วใหม่ของรถ (พิกเซล/วินาที)
            tr.accel, tr.speed, tr.last_ts, tr.missed = (spd - tr.speed) / dt, spd, ts, 0
            if math.hypot(nx - ox, ny - oy) > 1.5:
                tr.angle_deg = math.degrees(math.atan2(ny - oy, nx - ox)) % 360.0
        for tid in list(self._tracks):
            if tid not in mt:
                self._tracks[tid].missed += 1
                if self._tracks[tid].missed > self.max_missed:
                    del self._tracks[tid]
        for di, d in enumerate(vehs):
            if di not in md:
                self._tracks[self._nid] = TrackedObject(self._nid, d.class_id, d.bbox_xyxy, ts); self._nid += 1
        return [t for t in self._tracks.values() if t.missed == 0]


class ZoneManager:
    def __init__(self, zones_path: Optional[str | Path] = "configs/zones.json") -> None:
        raw = json.loads(Path(zones_path).read_text(encoding="utf-8")) if (zones_path and Path(zones_path).exists()) else {}  # raw: ข้อมูลโซนที่โหลดจาก zones.json
        cams = raw.get("cameras", raw) if isinstance(raw, dict) else {}  # cams: บล็อกกำหนดโซนแยกตามรหัสกล้อง
        # _cams: แผนที่ camera_id -> โซนรูปหลายเหลี่ยม (แปลงลิสต์พิกัดเป็น numpy array Nx2 สำหรับ pointPolygonTest)
        self._cams = {cid: {k: (np.asarray(v, np.float32).reshape(-1, 2) if isinstance(v, list) and len(v) >= 3 else v) for k, v in spec.items()} for cid, spec in cams.items() if isinstance(spec, dict)}

    def get(self, camera_id: str) -> Dict[str, Any]:
        return self._cams.get(camera_id, self._cams.get("default", {}))

    @staticmethod
    def in_poly(pt: Tuple[float, float], poly: Optional[np.ndarray], margin: float = 12.0) -> bool:
        return poly is not None and float(cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), True)) >= -margin

    @classmethod
    def box_hits(cls, box: Sequence[float], poly: Optional[np.ndarray], margin: float = 12.0) -> bool:
        if poly is None:
            return False
        x1, y1, x2, y2 = (float(v) for v in box[:4])  # มุมทั้งสี่และจุดศูนย์กลางของกรอบ ใช้เช็คว่าส่วนใดแตะโซนหรือไม่
        return any(cls.in_poly(p, poly, margin) for p in ((x1, y1), (x2, y1), (x2, y2), (x1, y2), ((x1 + x2) / 2.0, (y1 + y2) / 2.0)))


class AccidentRuleEvaluator:
    """All 4 Thailand LHT geometric conflict rules + temporal traffic-light smoother."""

    def __init__(self, zm: ZoneManager, decel: float = -120.0, iou: float = 0.05) -> None:
        # zm: ตัวจัดการโซนถนน, decel: เกณฑ์เบรคกะทันหัน (px/s^2), iou: เกณฑ์ซ้อนทับของคู่รถ, _lhist/_lred: ประวัติไฟจราจรและเวลาไฟแดงล่าสุดต่อกล้อง
        self.zm, self.decel, self.iou, self._lhist, self._lred = zm, decel, iou, {}, {}

    def _light(self, cam: str, ts: float, dets: Sequence[Detection]) -> str:
        h = self._lhist.setdefault(cam, [])  # h: ประวัติสีไฟจราจรย้อนหลัง 2 วินาทีของกล้องนี้เพื่อกันสัญญาณไฟแกว่ง
        # rc/gc: ความมั่นใจสูงสุดของไฟแดง (class 3) และไฟเขียว (class 4) ในเฟรมปัจจุบัน
        rc, gc = max((d.confidence for d in dets if d.class_id == 3), default=0.0), max((d.confidence for d in dets if d.class_id == 4), default=0.0)
        if rc > 0 and rc >= gc:
            h.append((ts, "red")); self._lred[cam] = ts
        elif gc > 0:
            h.append((ts, "green"))
        h[:] = [(t, s) for t, s in h if ts - t <= 2.0]
        rv, gv = sum(s == "red" for _, s in h), sum(s == "green" for _, s in h)  # rv/gv: จำนวนโหวตไฟแดงและไฟเขียวในช่วง 2 วินาทีล่าสุด
        return "red" if (rv > 0 and rv >= gv) or (gv == 0 and cam in self._lred and ts - self._lred[cam] <= 1.5) else ("green" if gv > rv else "unknown")

    def evaluate_all(self, tracks: Sequence[TrackedObject], dets: Sequence[Detection], ts: float, cam_id: str) -> List[CandidateEvent]:
        cfg = self.zm.get(cam_id)  # cfg: ข้อมูลโซนของกล้องปัจจุบัน
        # rb: โซนขอบถนน, ltm: โซนเลี้ยวซ้ายแทรก (LHT), ic: โซนกลางสี่แยก, m: ระยะเผื่อขอบโซน (px)
        rb, ltm, ic, m = cfg.get("Road_Boundary_Zone"), cfg.get("Left_Turn_Merge_Zone"), cfg.get("Intersection_Conflict_Zone"), float(cfg.get("boundary_margin_px", 12.0))
        # light: สถานะไฟจราจรหลังกรองสัญญาณ, vehs: รถที่กำลังติดตามอยู่, events: รายการเหตุต้องสงสัยที่ตรวจพบ
        light, vehs, events = self._light(cam_id, ts, dets), [t for t in tracks if t.is_vehicle], []
        # pairs: คู่รถที่กรอบซ้อนทับกันเกิน self.iou พร้อมค่า IoU และกรอบรวม (union box)
        pairs = [(vehs[i], vehs[j], compute_iou_xyxy(vehs[i].bbox_xyxy, vehs[j].bbox_xyxy), _union(vehs[i].bbox_xyxy, vehs[j].bbox_xyxy)) for i in range(len(vehs)) for j in range(i + 1, len(vehs)) if compute_iou_xyxy(vehs[i].bbox_xyxy, vehs[j].bbox_xyxy) > self.iou]

        for a, b, ov, ub in pairs:  # a/b: รถคู่กรณี, ov: ค่า IoU, ub: กรอบรวมรถทั้งสองคัน
            if _ang_diff(a.angle_deg, b.angle_deg) <= 45.0 and (a.accel <= self.decel or b.accel <= self.decel):
                events.append(CandidateEvent("1_rear_end", ub, [a.track_id, b.track_id], {"iou": round(ov, 4)}))
            if ZoneManager.box_hits(ub, ltm, m):
                events.append(CandidateEvent("3_left_turn_merge", ub, [a.track_id, b.track_id], {"iou": round(ov, 4)}))
            # in_int: คู่รถอยู่ในโซนกลางแยก, perp: มุมการวิ่งตัดกันเกือบตั้งฉาก (55-125 องศา)
            in_int, perp = ZoneManager.box_hits(ub, ic, m), 55.0 <= _ang_diff(a.angle_deg, b.angle_deg) <= 125.0
            if (light == "red" and (in_int or ic is None)) or (in_int and perp):
                events.append(CandidateEvent("4_red_light_crash", ub, [a.track_id, b.track_id], {"light": light, "iou": round(ov, 4)}))
        if rb is not None:
            for tr in vehs:
                if not ZoneManager.in_poly(tr.center, rb, m):
                    events.append(CandidateEvent("2_curve_runoff", tr.bbox_xyxy, [tr.track_id], {"outside_road": True}))
        for imp in (d for d in dets if d.class_id == ACCIDENT_IMPACT_CLASS_ID):  # imp: กรอบจุดชนที่ YOLO ตรวจเจอโดยตรง
            # ct: กำหนดประเภทเหตุเบื้องต้นตามตำแหน่งโซนและสัญญาณไฟจราจร
            ct = "4_red_light_crash" if (light == "red" and (ic is None or ZoneManager.box_hits(imp.bbox_xyxy, ic, m))) else ("3_left_turn_merge" if ZoneManager.box_hits(imp.bbox_xyxy, ltm, m) else "generic_impact")
            events.append(CandidateEvent(ct, imp.bbox_xyxy, [], {"stage1_conf": round(imp.confidence, 4)}))
        return events


class Stage1Detector:
    def __init__(self, weights: str | Path = "models/stage1/yolo26m_best.pt", conf: float = 0.25, device: Optional[str] = None) -> None:
        from ultralytics import YOLO
        # model: โมเดล YOLO26m Stage 1, conf: เกณฑ์ความมั่นใจขั้นต่ำ, dev: อุปกรณ์ประมวลผล
        self.model, self.conf, self.dev = YOLO(str(weights)), float(conf), select_device(device)

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        res = self.model.predict(frame_bgr, conf=self.conf, device=self.dev, verbose=False)  # res: ผลลัพธ์การตรวจจับจาก YOLO
        if not res or res[0].boxes is None:
            return []
        b = res[0].boxes  # b: กลุ่มกรอบวัตถุ (พิกัด xyxy, ความมั่นใจ conf, รหัสคลาส cls)
        return [Detection(tuple(float(v) for v in xy), float(c), int(cid)) for xy, c, cid in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy())]


class Stage2Verifier:
    def __init__(self, ckpt_path: Optional[str | Path] = None, device: Optional[str] = None, custom_predictor: Optional[Callable[[np.ndarray], Dict[str, float]]] = None) -> None:
        # custom: ฟังก์ชันทำนายจำลอง (ใช้ตอนเทส), dev: อุปกรณ์, class_names: รายชื่อ 5 คลาส, temp: อุณหภูมิ calibrate, per_class_thresholds: เกณฑ์รายคลาส, model: โมเดล PyTorch
        self.custom, self.dev, self.class_names, self.temp, self.per_class_thresholds, self.model = custom_predictor, select_device(device), list(STAGE2_CLASS_NAMES), 1.0, {}, None
        if custom_predictor is None:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)  # ck: ข้อมูล checkpoint (.pt)
            self.name, self.vram = str(ck["model_name"]), bool(ck.get("vram_saving", True))  # name: ชื่อสถาปัตยกรรม, vram: โหมดภาพขนาดประหยัด VRAM
            t = float(ck.get("temperature", 1.0))  # t: ค่าอุณหภูมิที่บันทึกไว้ใน checkpoint
            self.temp = t if math.isfinite(t) and t > 0 else 1.0
            self.per_class_thresholds = {str(k): float(v) for k, v in (ck.get("per_class_thresholds") or {}).items()}
            self.model = build_stage2_model(self.name, len(self.class_names), False)
            self.model.load_state_dict(ck["state_dict"]); self.model.to(self.dev).eval()

    @torch.no_grad()
    def predict_raw_logits(self, crop_bgr: np.ndarray) -> np.ndarray:
        return self.model(preprocess_crop(crop_bgr, self.name, self.vram).to(self.dev)).float().squeeze(0).cpu().numpy()

    def predict_probs(self, crop_bgr: np.ndarray) -> Dict[str, float]:
        if self.custom:
            return self.custom(crop_bgr)
        z = self.predict_raw_logits(crop_bgr) / max(self.temp, 0.05)  # z: logits หลังหารด้วยอุณหภูมิ calibrate
        e = np.exp(z - float(np.max(z)))  # e: ค่า exp แบบป้องกัน overflow
        p = e / max(1e-9, float(e.sum()))  # p: ความน่าจะเป็นครบทั้ง 5 คลาส
        return {c: float(p[i]) for i, c in enumerate(self.class_names)}


class Stage2EnsembleVerifier:
    """Loads models/stage2/meta_stacker.json across all 3 architectures & folds."""

    def __init__(self, meta_path: str | Path = "models/stage2/meta_stacker.json", device: Optional[str] = None) -> None:
        self.meta, self.dev = json.loads(Path(meta_path).read_text(encoding="utf-8")), select_device(device)  # meta: คอนฟิก ensemble จาก meta_stacker.json, dev: อุปกรณ์
        self.per_class_thresholds = {str(k): float(v) for k, v in (self.meta.get("per_class_thresholds") or {}).items()}  # เกณฑ์ความมั่นใจรายคลาสที่ปรับจูนแล้ว
        self.members = {nm: [Stage2Verifier(p, self.dev) for p in paths] for nm, paths in self.meta["member_checkpoints"].items()}  # โมเดลสมาชิกครบทั้ง 3 สถาปัตยกรรม × 3 folds (9 โมเดล)

    def predict_probs(self, crop_bgr: np.ndarray) -> Dict[str, float]:
        raw = {nm: np.mean([v.predict_raw_logits(crop_bgr) for v in vs], axis=0, keepdims=True) for nm, vs in self.members.items()}  # raw: ค่าเฉลี่ย logits ข้าม 3 fold ของแต่ละสถาปัตยกรรม
        p = apply_meta_stacker(self.meta, raw)[0]  # p: ความน่าจะเป็นสุดท้ายจาก Meta-Stacker Ensemble
        return {c: float(p[i]) for i, c in enumerate(STAGE2_CLASS_NAMES)}


class AccidentInferencePipeline:
    def __init__(self, stage1: Any, stage2: Any, zones_path: str | Path = "configs/zones.json", alert_dispatcher: Optional[AlertDispatcher] = None, conf_thresh: float = 0.55, privacy_blur: bool = True) -> None:
        # s1/s2: โมเดล Stage 1 และ Stage 2, tracker: ตัวติดตามรถ IoU, rules: ตัวประเมินกฎอุบัติเหตุ 4 ข้อ
        self.s1, self.s2, self.tracker, self.rules = stage1, stage2, SimpleIOUTracker(), AccidentRuleEvaluator(ZoneManager(zones_path))
        # alerts: ตัวส่งแจ้งเตือน, conf_thresh: ความมั่นใจขั้นต่ำก่อนแจ้งเตือน, sanitizer: ตัวเบลอหน้า/ป้ายทะเบียนตาม PDPA
        self.alerts, self.conf_thresh, self.sanitizer = alert_dispatcher or AlertDispatcher(), float(conf_thresh), (PrivacySanitizer() if privacy_blur else None)

    def process_frame(self, frame_bgr: np.ndarray, ts: float, camera_id: str = "cam_01") -> Dict[str, Any]:
        dets = self.s1.detect(frame_bgr)  # dets: วัตถุทั้งหมดที่ Stage 1 ตรวจเจอในเฟรมนี้
        tracks = self.tracker.update(dets, ts)  # tracks: สถานะรถที่ติดตามอยู่พร้อมความเร็ว/ความเร่ง/ทิศทาง
        cands = self.rules.evaluate_all(tracks, dets, ts, camera_id)  # cands: เหตุต้องสงสัยที่ผ่านเกณฑ์กฎเรขาคณิตหรือจุดชน
        # vboxes: กรอบรถทั้งหมด (ใช้เบลอป้ายทะเบียน), alerts: รายการแจ้งเตือนที่ส่งออกจริง, taus: เกณฑ์ความมั่นใจรายคลาสของ Stage 2
        vboxes, alerts, taus = [d.bbox_xyxy for d in dets if d.class_id in VEHICLE_CLASS_IDS], [], getattr(self.s2, "per_class_thresholds", {}) or {}
        for cand in cands:  # cand: เหตุต้องสงสัยแต่ละจุดที่จะส่งให้ Stage 2 ตรวจสอบ
            crop, _, _ = crop_with_context(frame_bgr, cand.bbox_xyxy, 0.20)  # crop: ภาพตัดรอบจุดเกิดเหตุพร้อมขอบบริบท 20%
            if crop is None:
                continue
            probs = self.s2.predict_probs(crop)  # probs: ความน่าจะเป็นครบทั้ง 5 คลาสจาก Stage 2
            cls, prob = max(probs.items(), key=lambda kv: kv[1])  # cls/prob: คลาสที่มีโอกาสสูงสุดและค่าความมั่นใจ
            if cls != NORMAL_CLASS_NAME and prob >= max(self.conf_thresh, float(taus.get(cls, self.conf_thresh))):
                snap = self.sanitizer.sanitize_frame(frame_bgr, vehicle_boxes=vboxes, force=True)[0] if self.sanitizer else frame_bgr.copy()  # snap: ภาพหลักฐานที่ผ่านการเบลอ PDPA แล้ว
                x1, y1, x2, y2 = (int(v) for v in cand.bbox_xyxy)
                cv2.rectangle(snap, (x1, y1), (x2, y2), (0, 0, 255), 2)
                sent = self.alerts.dispatch(AlertPayload(camera_id, cls, round(prob, 4), cand.bbox_xyxy, {k: round(v, 4) for k, v in probs.items()}, cand.rule_evidence), snap)  # sent: ผลลัพธ์การส่งแจ้งเตือน (None หากติด cooldown)
                if sent:
                    alerts.append(sent)
        return {"detections": len(dets), "tracks": len(tracks), "candidates": len(cands), "alerts": alerts}

    def run_video(self, source: str | Path, camera_id: str = "cam_01", max_frames: Optional[int] = None) -> Dict[str, Any]:
        cap = cv2.VideoCapture(str(source))  # cap: ตัวอ่านสตรีมหรือไฟล์วิดีโอ
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {source}")
        fps, frames, n_alerts = float(cap.get(cv2.CAP_PROP_FPS) or 25.0), 0, 0  # fps: อัตราเฟรมต่อวินาที, frames: จำนวนเฟรมที่ประมวลผลแล้ว, n_alerts: จำนวนแจ้งเตือนรวม
        try:
            while not (max_frames and frames >= max_frames):
                ok, fr = cap.read()  # ok: สถานะอ่านเฟรม, fr: ภาพเฟรม BGR ปัจจุบัน
                if not ok or fr is None:
                    break
                n_alerts += len(self.process_frame(fr, frames / max(fps, 1.0), camera_id)["alerts"]); frames += 1
        finally:
            cap.release()
        return {"source": str(source), "frames_processed": frames, "alerts_dispatched": n_alerts}


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Run real-time 2-stage CCTV accident pipeline.")  # p: ตัวแยกพารามิเตอร์ CLI
    p.add_argument("--source", required=True); p.add_argument("--camera-id", default="cam_01")
    p.add_argument("--stage1", default="models/stage1/yolo26m_best.pt"); p.add_argument("--stage2-meta", default="models/stage2/meta_stacker.json")
    p.add_argument("--conf", type=float, default=0.55); p.add_argument("--webhook-url"); p.add_argument("--email-to")
    p.add_argument("--smtp-host"); p.add_argument("--smtp-port", type=int, default=587); p.add_argument("--smtp-user"); p.add_argument("--email-from"); p.add_argument("--smtp-ssl", action="store_true"); p.add_argument("--max-frames", type=int)
    a = p.parse_args()  # a: ค่าพารามิเตอร์ที่ผู้ใช้ระบุ
    notifiers = [EmailAlertNotifier(a.smtp_host, a.email_to, a.email_from, a.smtp_port, a.smtp_user, use_ssl=a.smtp_ssl)] if a.email_to else []  # ลิสต์ตัวส่งอีเมลหากกำหนด --email-to
    pipe = AccidentInferencePipeline(Stage1Detector(a.stage1), Stage2EnsembleVerifier(a.stage2_meta), alert_dispatcher=AlertDispatcher(webhook_url=a.webhook_url, notifiers=notifiers), conf_thresh=a.conf)  # pipe: ไปป์ไลน์ตรวจจับและแจ้งเตือนครบวงจร
    print(json.dumps(pipe.run_video(a.source, a.camera_id, a.max_frames), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
