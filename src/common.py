"""Constants, YAML/JSONL I/O, security guards, perceptual hashing, and SHA-256 provenance."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set
from urllib.parse import urlparse

import cv2
import numpy as np
import yaml

logger = logging.getLogger("cctv.common")  # ตัวบันทึก log กลางของโมดูล common

# แผนที่รหัสคลาส -> ชื่อวัตถุของโมเดลตรวจจับ Stage 1 (YOLO26m ทั้งหมด 6 คลาส)
STAGE1_CLASS_NAMES = {0: "car", 1: "motorcycle", 2: "heavy_vehicle", 3: "traffic_light_red", 4: "traffic_light_green", 5: "accident_impact"}
VEHICLE_CLASS_IDS = (0, 1, 2)  # รหัสคลาสที่เป็นยานพาหนะ ใช้กรองกรอบรถสำหรับ tracker และ hard-negative
ACCIDENT_IMPACT_CLASS_ID = 5  # รหัสคลาสกรอบจุดชน/อุบัติเหตุ ใช้แยก ROI อุบัติเหตุจากรถปกติ
# รายชื่อ 5 คลาสของโมเดลจำแนกประเภท Stage 2 (0=ปกติ, 1-4=ประเภทอุบัติเหตุ)
STAGE2_CLASS_NAMES = ["0_normal_traffic", "1_rear_end", "2_curve_runoff", "3_left_turn_merge", "4_red_light_crash"]
NORMAL_CLASS_NAME = "0_normal_traffic"  # ชื่อคลาสจราจรปกติ ใช้เป็นฐานอ้างอิงแยกเหตุปกติกับอุบัติเหตุ
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}  # นามสกุลไฟล์ภาพที่รองรับตอนสแกนโฟลเดอร์

CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")  # regex ตรวจรหัสกล้อง ป้องกันอักขระอันตราย/path traversal
EMAIL_ADDR_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")  # regex ตรวจรูปแบบที่อยู่อีเมล
SMTP_HOST_RE = re.compile(r"^[A-Za-z0-9._-]{1,253}$")  # regex ตรวจชื่อโฮสต์ SMTP ป้องกันอักขระแปลกปลอม
# ชื่อ HTTP Header สำหรับส่งลายเซ็น HMAC, เวลาที่ส่ง (กัน replay) และรหัสแจ้งเตือนไปยัง webhook
SIGNATURE_HEADER, TIMESTAMP_HEADER, ALERT_ID_HEADER = "X-Signature-256", "X-Alert-Timestamp", "X-Alert-Id"
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)  # ตาราง lookup นับจำนวนบิต 1 (0-255) เพื่อคำนวณ Hamming distance แบบเร็ว


# ---------------------------------------------------------------------------
# I/O & Hashing
# ---------------------------------------------------------------------------

def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:  # fh: file handle สำหรับอ่านไฟล์คอนฟิก YAML
        return yaml.safe_load(fh) or {}


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    p = Path(path)  # p: พาธไฟล์ JSONL ที่ต้องการอ่าน
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.exists() else []


def save_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> Path:
    p = Path(path)  # p: พาธไฟล์ JSONL ปลายทาง
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in records:  # r: ข้อมูลแต่ละเรคคอร์ดที่จะเขียนลงทีละบรรทัด
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    return p


def sha256_file(path: str | Path, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()  # h: ตัวสะสมค่าแฮช SHA-256 ของไฟล์
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):  # chunk: ก้อนไบต์ที่ทยอยอ่านทีละ 64KB เพื่อประหยัด RAM
            h.update(chunk)
    return h.hexdigest()


def compute_phash(frame_bgr: np.ndarray) -> int:
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr  # g: ภาพขาวดำ (grayscale)
    # low: ค่าสัมประสิทธิ์ DCT ความถี่ต่ำ 8x8 ใช้แทนโครงสร้างหลักของภาพสำหรับสร้าง pHash 64-bit
    low = cv2.dct(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()
    return int("".join("1" if b else "0" for b in (low > float(np.median(low[1:])))), 2)


def compute_dhash(frame_bgr: np.ndarray) -> int:
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr  # g: ภาพขาวดำ
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)  # s: ภาพย่อ 9x8 ใช้เทียบความต่างพิกเซลแนวนอนสร้าง dHash 64-bit
    return int("".join("1" if b else "0" for b in (s[:, 1:] > s[:, :-1]).ravel()), 2)


def compute_normalized_thumb(frame_bgr: np.ndarray, size: int = 64) -> np.ndarray:
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr  # g: ภาพขาวดำ
    v = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()  # v: เวกเตอร์ภาพย่อขนาด size*size
    v -= float(v.mean())
    n = float(np.linalg.norm(v))  # n: ขนาดความยาวเวกเตอร์ (L2 norm) ใช้หารให้เป็น unit vector สำหรับคำนวณ cosine/correlation
    return v / n if n > 1e-6 else np.zeros_like(v)


def hamming_distance(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def batch_hamming_distance(hashes_u64: np.ndarray, query_u64: int) -> np.ndarray:
    xor = np.bitwise_xor(hashes_u64, np.uint64(query_u64))  # xor: ผลต่างระดับบิตระหว่างแฮชทั้งชุดกับแฮชเป้าหมาย
    return _POPCOUNT_LUT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)


# ---------------------------------------------------------------------------
# Security Guards (Path Traversal, SSRF, HMAC, Header Injection, 0600 JSONL)
# ---------------------------------------------------------------------------

def validate_camera_id(camera_id: Any) -> str:
    if not isinstance(camera_id, str) or not CAMERA_ID_RE.match(camera_id) or ".." in camera_id:
        raise ValueError(f"Invalid camera_id: {camera_id!r}")
    return camera_id


def safe_join(base: str | Path, *parts: str) -> Path:
    root = Path(base).resolve()  # root: โฟลเดอร์ฐานแบบ absolute path
    target = root.joinpath(*parts).resolve()  # target: พาธปลายทางหลังรวมส่วนย่อย ใช้ตรวจไม่ให้ทะลุออกนอก root
    if target != root and root not in target.parents:
        raise ValueError(f"Path escapes base: {target}")
    return target


def sanitize_header_value(value: Any, max_len: int = 200) -> str:
    cleaned = "".join(" " if ord(c) < 32 or ord(c) == 127 else c for c in str(value))  # cleaned: ข้อความที่ตัดอักขระควบคุม (CR/LF) กัน header injection
    return " ".join(cleaned.split())[:max_len]


def validate_email_address(address: Any) -> str:
    if not isinstance(address, str):
        raise ValueError("Email must be a string")
    raw = address.strip()  # raw: อีเมลหลังตัดช่องว่างหัวท้ายเพื่อตรวจรูปแบบและความยาวตาม RFC
    if not raw or len(raw) > 254 or any(ord(c) < 32 or ord(c) == 127 for c in raw) or not EMAIL_ADDR_RE.match(raw) or ".." in raw:
        raise ValueError(f"Invalid email address: {address!r}")
    return raw


def _check_ssrf(host: str, port: int, allow_private: bool, label: str) -> None:
    try:
        addrs = [ipaddress.ip_address(host)]  # addrs: รายการ IP ที่แปลงได้จากโฮสต์หรือการ resolve DNS
    except ValueError:
        try:
            addrs = [ipaddress.ip_address(i[4][0].split("%")[0]) for i in socket.getaddrinfo(host, int(port))]
        except OSError:
            addrs = []
    for ip in addrs:  # ip: แต่ละ IP ที่ตรวจสอบไม่ให้ชี้เข้าเครือข่ายภายใน/loopback (ป้องกัน SSRF)
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
            raise ValueError(f"{label} resolves to forbidden IP {ip}")
        if (ip.is_loopback or ip.is_private) and not allow_private:
            raise ValueError(f"{label} resolves to private/loopback IP {ip}")


def validate_webhook_url(url: str, allow_insecure: bool = False, allow_private: bool = False) -> str:
    p = urlparse(url)  # p: องค์ประกอบของ URL (scheme, hostname, port, credentials)
    if p.scheme not in ("https", "http") or (p.scheme == "http" and not allow_insecure):
        raise ValueError(f"Webhook must use https: {url!r}")
    if not p.hostname or p.username or p.password:
        raise ValueError("Webhook requires hostname and no embedded credentials")
    _check_ssrf(p.hostname, p.port or (443 if p.scheme == "https" else 80), allow_private, "Webhook")
    return url


def validate_smtp_host(host: Any, port: int = 587, allow_private: bool = False) -> str:
    if not isinstance(host, str) or not SMTP_HOST_RE.match(host.strip()) or ".." in host or not (1 <= int(port) <= 65535):
        raise ValueError(f"Invalid SMTP host/port: {host!r}:{port}")
    _check_ssrf(host.strip(), int(port), allow_private, "SMTP")
    return host.strip()


def sign_payload(secret: str, timestamp: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()


def verify_signature(secret: str, timestamp: str, body: bytes, signature: str, tol_sec: float = 300.0, now: Optional[float] = None) -> bool:
    try:
        if abs((time.time() if now is None else now) - float(timestamp)) > tol_sec:
            return False
    except (TypeError, ValueError):
        return False
    return hmac.compare_digest(sign_payload(secret, timestamp, body), signature or "")


def redact_paths(payload: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(payload)  # out: สำเนา payload ที่ตัดพาธเต็มในเครื่องออกเหลือแค่ชื่อไฟล์ ป้องกันข้อมูลโครงสร้างเครื่องรั่วไหล
    for k in ("saved_snapshot_path", "evidence_clip_path"):  # k: คีย์ที่เก็บพาธไฟล์ภาพ/คลิปหลักฐาน
        if out.get(k):
            out[k] = Path(str(out[k])).name
    return out


def harden_path(path: str | Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def append_jsonl_secure(path: str | Path, record: Dict[str, Any], lock: Optional[threading.Lock] = None, mode: int = 0o600) -> None:
    p, line = Path(path), json.dumps(record, default=str) + "\n"  # p: พาธไฟล์ log JSONL, line: บรรทัด JSON ที่จะต่อท้าย

    def _write() -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        is_new = not p.exists()  # is_new: ธงเช็คว่าเพิ่งสร้างไฟล์ใหม่หรือไม่ เพื่อตั้งสิทธิ์ chmod (0600)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(line); fh.flush(); os.fsync(fh.fileno())
        if is_new:
            harden_path(p, mode)

    if lock is not None:
        with lock:
            _write()
    else:
        _write()


# ---------------------------------------------------------------------------
# Cross-Split Visual Leakage Audit & Cryptographic Provenance Registry
# ---------------------------------------------------------------------------

def audit_cross_split_visual_leakage(
    stage1_root: str | Path = "data/stage1_yolo", dhash_thresh: int = 4, corr_thresh: float = 0.85, high_corr: float = 0.92
) -> Dict[str, Any]:
    root = Path(stage1_root) / "images"  # root: โฟลเดอร์เก็บรูปภาพ Stage 1 (แบ่งเป็น train/val/test)
    # p_dh/p_dhf: dHash ภาพปกติและภาพกลับซ้ายขวาของ train+val, p_th/p_thf: thumb ปกติ/กลับซ้ายขวา, p_ids/p_sp: รหัสภาพและ split ต้นทาง
    p_dh, p_dhf, p_th, p_thf, p_ids, p_sp = [], [], [], [], [], []
    shas: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}  # shas: เซต SHA-256 ของแต่ละ split ใช้จับไฟล์ซ้ำเป๊ะ

    for sp in ("train", "val"):  # sp: ชื่อ split ฝั่งฝึกและตรวจสอบ
        d = root / sp  # d: โฟลเดอร์ภาพของ split นั้น
        if not d.exists():
            continue
        for f in sorted(x for x in d.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS):  # f: ไฟล์ภาพแต่ละไฟล์
            shas[sp].add(sha256_file(f))
            img = cv2.imread(str(f))  # img: ภาพ BGR ที่อ่านจากไฟล์
            if img is None:
                continue
            fl = cv2.flip(img, 1)  # fl: ภาพกลับซ้าย-ขวา ใช้ดักจับกรณีมีภาพ mirror รั่วข้าม split
            p_dh.append(compute_dhash(img)); p_dhf.append(compute_dhash(fl))
            p_th.append(compute_normalized_thumb(img)); p_thf.append(compute_normalized_thumb(fl))
            p_ids.append(f.stem); p_sp.append(sp)

    t_dir = root / "test"  # t_dir: โฟลเดอร์ภาพชุดทดสอบ (held-out test)
    t_files = sorted(x for x in t_dir.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTENSIONS) if t_dir.exists() else []  # t_files: ลิสต์ไฟล์ภาพชุด test
    for f in t_files:
        shas["test"].add(sha256_file(f))
    # exact_ov: จำนวนไฟล์ที่ SHA-256 ซ้ำกันเป๊ะข้ามระหว่าง train/val/test
    exact_ov = len(shas["train"] & shas["val"]) + len(shas["train"] & shas["test"]) + len(shas["val"] & shas["test"])

    matches: List[Dict[str, Any]] = []  # matches: รายการคู่ภาพ test ที่คล้ายกับ train/val เกินเกณฑ์รั่วไหล
    if p_dh and t_files:
        # orients: คู่อ้างอิง 2 ทิศทาง (ภาพตรง และภาพกลับซ้าย-ขวา) สำหรับสแกนเทียบกับภาพ test
        orients = ((np.array(p_dh, np.uint64), p_th, False), (np.array(p_dhf, np.uint64), p_thf, True))
        for f in t_files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            # dh/th: dHash และ thumbnail ของภาพ test ปัจจุบัน, best: คู่ที่คล้ายมากที่สุดที่พบ
            dh, th, best = compute_dhash(img), compute_normalized_thumb(img), None
            for r_dh, r_th, is_flip in orients:  # r_dh/r_th: ชุดอ้างอิง dHash/thumb, is_flip: ธงว่าเทียบกับภาพกลับด้านหรือไม่
                dists = batch_hamming_distance(r_dh, dh)  # dists: ระยะ Hamming ของภาพ test นี้กับภาพ train/val ทั้งหมด
                for idx in np.where(dists <= dhash_thresh)[0]:
                    i = int(idx)  # i: ดัชนีของภาพอ้างอิงที่ dHash ใกล้เคียงเกินเกณฑ์
                    c = float(np.dot(th, r_th[i]))  # c: ค่า correlation ของพิกเซล (cosine similarity) ระหว่างสองภาพ
                    if c >= corr_thresh and (best is None or c > best["pixel_corr"]):
                        best = {"test_sample_id": f.stem, "matched_sample_id": p_ids[i], "matched_split": p_sp[i], "hamming_dhash": int(dists[i]), "pixel_corr": round(c, 4), "horizontal_flip": is_flip}
            if best:
                matches.append(best)

    matches.sort(key=lambda m: (-m["pixel_corr"], m["hamming_dhash"]))
    flagged = sorted({m["test_sample_id"] for m in matches})  # flagged: รายชื่อภาพ test ที่ถูกแจ้งเตือนว่ามีข้อมูลรั่ว
    return {
        "audited": True, "dhash_threshold": dhash_thresh, "corr_threshold": corr_thresh,
        "total_train_val_frames": len(p_dh), "total_test_frames": len(t_files),
        "exact_sha256_cross_split_duplicates": exact_ov, "near_dup_test_frames_vs_train_val": len(flagged),
        "near_dup_rate": round(len(flagged) / max(1, len(t_files)), 5),
        "near_identical_corr92_count": sum(1 for m in matches if m["pixel_corr"] >= high_corr),
        "flagged_test_sample_ids": flagged, "top_matches": matches[:20],
    }


def build_provenance_registry(
    manifest_path: str | Path = "data/cleaned/manifest.jsonl",
    stage1_root: str | Path = "data/stage1_yolo",
    stage2_root: str | Path = "data/stage2_crops",
    stage2_prov: str | Path = "data/cleaned/stage2_crops_provenance.jsonl",
    models_root: str | Path = "models",
    configs_dir: str | Path = "configs",
    output_path: str | Path = "logs/data_provenance_registry.json",
) -> Dict[str, Any]:
    # cfg_hashes: พจนานุกรมเก็บค่า SHA-256 ของไฟล์ config ทุกไฟล์ เพื่อล็อกความถูกต้อง
    cfg_hashes = {str(p): sha256_file(p) for p in sorted(Path(configs_dir).glob("*")) if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json"}}
    recs = load_jsonl(manifest_path)  # recs: รายการเมตาดาตาเฟรมทั้งหมดจาก manifest.jsonl
    vids: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}  # vids: เซต video_id แยกตาม split
    for r in recs:
        if r.get("split") in vids:
            vids[r["split"]].add(str(r.get("video_id", r.get("sample_id", ""))))
    vid_ov = len(vids["train"] & vids["val"]) + len(vids["train"] & vids["test"]) + len(vids["val"] & vids["test"])  # vid_ov: จำนวน video_id ที่ซ้ำข้าม split (ต้องเป็น 0)
    # s2_counts: จำนวนภาพ crop ของ Stage 2 แยกตาม split และคลาสทั้ง 5
    s2_counts = {sp: {c: len(list((Path(stage2_root) / sp / c).glob("*.jpg"))) if (Path(stage2_root) / sp / c).exists() else 0 for c in STAGE2_CLASS_NAMES} for sp in ("train", "val", "test")}
    # model_hashes: ค่า SHA-256 ของไฟล์น้ำหนักโมเดลที่เทรนแล้วทั้งหมด (.pt/.json ไม่รวม base)
    model_hashes = {str(p): sha256_file(p) for p in sorted(Path(models_root).rglob("*")) if p.is_file() and p.suffix.lower() in {".pt", ".json"} and "base" not in p.parts} if Path(models_root).exists() else {}
    # reg: ข้อมูลทะเบียน provenance ฉบับสมบูรณ์สำหรับบันทึกลง JSON เพื่อยืนยันความโปร่งใสของงานวิจัย
    reg = {
        "schema_version": "2.0", "generated_at_utc": datetime.now(timezone.utc).isoformat(), "configs_sha256": cfg_hashes,
        "cleaned_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path) if Path(manifest_path).exists() else "", "records": len(recs), "cross_split_video_id_overlap": vid_ov},
        "stage1_visual_leakage_audit": audit_cross_split_visual_leakage(stage1_root),
        "stage2_crops": {"root": str(stage2_root), "provenance_sha256": sha256_file(stage2_prov) if Path(stage2_prov).exists() else "", "counts": s2_counts},
        "models_sha256": model_hashes,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return reg


def verify_provenance_registry(registry_path: str | Path = "logs/data_provenance_registry.json", require_zero_leak: bool = True) -> Dict[str, Any]:
    reg = json.loads(Path(registry_path).read_text(encoding="utf-8"))  # reg: ข้อมูลทะเบียน SHA-256 ที่บันทึกไว้
    violations: List[str] = []  # violations: รายการความผิดปกติที่ตรวจพบ (ว่าง = ผ่านทุกด่าน)

    def _chk(mapping: Dict[str, str], tag: str) -> bool:
        bad = [f"{tag}: {p}" for p, h in mapping.items() if not Path(p).exists() or sha256_file(p) != h]  # bad: รายการไฟล์ที่หายหรือถูกแก้ไขหลังบันทึก
        violations.extend(bad)
        return not bad

    cfg_ok, mod_ok = _chk(reg.get("configs_sha256", {}), "config"), _chk(reg.get("models_sha256", {}), "model")  # cfg_ok/mod_ok: ผลตรวจความสมบูรณ์ไฟล์ config และโมเดล
    cm = reg.get("cleaned_manifest", {})  # cm: ข้อมูลส่วน manifest ใน registry
    # man_ok: ผลตรวจว่า manifest มีแฮชตรงและไม่มี video_id ทับซ้อนข้าม split
    man_ok = bool(cm.get("sha256")) and Path(cm["path"]).exists() and sha256_file(cm["path"]) == cm["sha256"] and int(cm.get("cross_split_video_id_overlap", 0)) == 0
    if not man_ok:
        violations.append("cleaned_manifest invalid or video_id overlap > 0")
    va = reg.get("stage1_visual_leakage_audit", {})  # va: ผลตรวจสอบการรั่วไหลของภาพข้าม split
    # leak_ok: ผลตรวจว่าไม่มีภาพซ้ำเป๊ะและไม่มีภาพใกล้เคียงรั่วจาก train/val เข้า test
    leak_ok = int(va.get("exact_sha256_cross_split_duplicates", 0)) == 0 and (not require_zero_leak or int(va.get("near_dup_test_frames_vs_train_val", 0)) == 0)
    if not leak_ok:
        violations.append("cross-split visual/exact leakage detected")
    return {"valid": not violations, "checks": {"configs_sha256": cfg_ok, "cleaned_manifest": man_ok, "visual_leakage_zero": leak_ok, "models_sha256": mod_ok}, "violations": violations}


def main(argv: Optional[Sequence[str]] = None) -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="Build or verify SHA-256 provenance registry.")  # p: ตัวรับพารามิเตอร์จาก CLI
    p.add_argument("--build", action="store_true"); p.add_argument("--verify", action="store_true")
    p.add_argument("--registry", default="logs/data_provenance_registry.json")
    args = p.parse_args(argv)  # args: ค่าตัวเลือกที่ผู้ใช้ส่งเข้ามา
    res = build_provenance_registry(output_path=args.registry) if args.build else verify_provenance_registry(args.registry)  # res: ผลลัพธ์การสร้างหรือตรวจ registry
    print(json.dumps(res, indent=2))
    if not args.build and not res["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
