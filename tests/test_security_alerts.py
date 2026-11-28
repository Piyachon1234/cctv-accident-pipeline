"""Regression tests for the security hardening, alert delivery and health-monitoring work."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from src.cleaning.download_starter_datasets import _safe_extract_zip
from src.cleaning.frame_extractor import (
    PrivacySanitizer,
    apply_static_roi_mask,
    derive_vehicle_privacy_regions,
)
from src.common.security import (
    redact_paths,
    sanitize_filename,
    sign_payload,
    validate_camera_id,
    validate_webhook_url,
    verify_signature,
)
from src.inference.alert_dispatcher import AlertDispatcher, severity_for
from src.inference.health import HealthMonitor
from src.inference.pipeline import (
    AccidentDetectionPipeline,
    PipelineAbort,
    Stage1Detector,
    Stage2Verifier,
)
from src.inference.roi_rules import TrafficLightStateSmoother, ZoneManager
from src.inference.tracker import Detection, SimpleByteTracker

from tests.test_inference import _create_zones_file

HOOK = "https://8.8.8.8/hook"
FRAME = np.zeros((400, 400, 3), dtype=np.uint8)


def _dispatcher(tmp_path: Path, **kw: Any) -> AlertDispatcher:
    return AlertDispatcher(
        alerts_log_path=tmp_path / "alerts.jsonl",
        snapshots_dir=tmp_path / "snaps",
        dead_letter_path=tmp_path / "dead.jsonl",
        system_events_log_path=tmp_path / "events.jsonl",
        **kw,
    )


class FakeResp:
    def __init__(self, code: int) -> None:
        self.status_code = code


# ------------------------------------------------------------------ security helpers
def test_camera_id_and_filename_validation(tmp_path: Path) -> None:
    for bad in ("../x", "a/b", "/etc/passwd", "", "a..b", " cam", "c\x00", 5):
        with pytest.raises(ValueError):
            validate_camera_id(bad)
    assert validate_camera_id("bma_intersection_01") == "bma_intersection_01"
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..") == "unnamed"

    masked, applied = apply_static_roi_mask(FRAME, "../../evil", roi_masks_dir=tmp_path)
    assert applied is False and masked is FRAME

    with pytest.raises(ValueError):
        _dispatcher(tmp_path).dispatch(FRAME, "../evil", "1_rear_end", 0.9, (1, 1, 20, 20), 0.0)


def test_webhook_url_validation() -> None:
    assert validate_webhook_url(HOOK) == HOOK
    with pytest.raises(ValueError):
        validate_webhook_url("http://8.8.8.8/hook")
    assert validate_webhook_url("http://8.8.8.8/hook", allow_insecure=True)
    with pytest.raises(ValueError):
        validate_webhook_url("https://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError):
        validate_webhook_url("https://user:pw@8.8.8.8/hook")
    with pytest.raises(ValueError):
        validate_webhook_url("https://127.0.0.1/hook")
    with pytest.raises(ValueError):
        validate_webhook_url("https://10.0.0.5/hook")
    assert validate_webhook_url("https://10.0.0.5/hook", allow_private_network=True)
    with pytest.raises(ValueError):
        validate_webhook_url("ftp://8.8.8.8/x")


def test_hmac_signature_roundtrip_and_replay_window() -> None:
    body = b'{"a":1}'
    sig = sign_payload("s3cret", "1000", body)
    assert verify_signature("s3cret", "1000", body, sig, now=1100)
    assert not verify_signature("s3cret", "1000", body + b" ", sig, now=1100)
    assert not verify_signature("wrong", "1000", body, sig, now=1100)
    assert not verify_signature("s3cret", "1000", body, sig, now=5000)  # replay
    assert not verify_signature("s3cret", "abc", body, sig)


def test_zip_extraction_guards(tmp_path: Path) -> None:
    ok_zip = tmp_path / "ok.zip"
    with zipfile.ZipFile(ok_zip, "w") as zf:
        zf.writestr("a/b.txt", "hello")
        zf.writestr("../escape.txt", "nope")
    out = tmp_path / "out"
    out.mkdir()
    _safe_extract_zip(ok_zip, out)
    assert (out / "a" / "b.txt").exists()
    assert not (tmp_path / "escape.txt").exists()

    bomb = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.bin", b"\0" * (50 * 1024 * 1024))
    with pytest.raises(ValueError):
        _safe_extract_zip(bomb, out)


# ------------------------------------------------------------------- alert dispatcher
def test_signed_webhook_redacts_paths_and_disables_redirects(tmp_path: Path, monkeypatch) -> None:
    import requests

    calls: List[Dict[str, Any]] = []

    def fake_post(url, data=None, headers=None, timeout=None, allow_redirects=None, **_):
        calls.append(dict(url=url, data=data, headers=headers, allow_redirects=allow_redirects))
        return FakeResp(200)

    monkeypatch.setattr(requests, "post", fake_post)
    d = _dispatcher(tmp_path, webhook_url=HOOK, webhook_secret="k")
    p = d.dispatch(FRAME, "cam1", "1_rear_end", 0.93, (10, 10, 60, 60), 1.0, async_webhook=False)
    assert p is not None and p["severity"] == "critical" and p["alert_id"]
    assert len(calls) == 1 and calls[0]["allow_redirects"] is False
    h = calls[0]["headers"]
    assert verify_signature("k", h["X-Alert-Timestamp"], calls[0]["data"], h["X-Signature-256"])
    sent = json.loads(calls[0]["data"])
    assert "/" not in sent["saved_snapshot_path"]  # basename only
    assert sent["alert_id"] == p["alert_id"] == h["X-Alert-Id"]
    assert redact_paths(p)["saved_snapshot_path"] == sent["saved_snapshot_path"]
    assert d.stats()["webhook_sent"] == 1


def test_retry_dead_letter_escalation_and_replay(tmp_path: Path, monkeypatch) -> None:
    import requests

    monkeypatch.setattr(time, "sleep", lambda *_: None)
    codes = {"n": 500}
    seen = {"calls": 0}

    def fake_post(*a, **k):
        seen["calls"] += 1
        return FakeResp(codes["n"])

    monkeypatch.setattr(requests, "post", fake_post)
    d = _dispatcher(tmp_path, webhook_url=HOOK, webhook_retries=2, failure_escalation_threshold=1)
    d.dispatch(FRAME, "cam1", "1_rear_end", 0.9, (10, 10, 60, 60), 1.0, async_webhook=False)
    assert seen["calls"] == 3  # 1 + 2 retries
    dead = [json.loads(x) for x in (tmp_path / "dead.jsonl").read_text().splitlines()]
    assert len(dead) == 1 and dead[0]["dead_letter_reason"] == "http_500"
    events = [json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert events[0]["health_event"] == "webhook_delivery_failing"

    codes["n"] = 200  # receiver recovers -> replay delivers and empties the file
    res = d.replay_dead_letter()
    assert res == {"replayed": 1, "remaining": 0}
    assert (tmp_path / "dead.jsonl").read_text() == ""

    # Non-retryable 4xx must not be retried
    codes["n"] = 403
    seen["calls"] = 0
    d.dispatch(FRAME, "cam1", "2_curve_runoff", 0.9, (10, 10, 60, 60), 2.0, async_webhook=False)
    assert seen["calls"] == 1


def test_async_queue_and_notifier_always_runs(tmp_path: Path, monkeypatch) -> None:
    import requests

    monkeypatch.setattr(requests, "post", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("down")))
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    got: List[Dict[str, Any]] = []

    def boom(_: Dict[str, Any]) -> None:
        raise RuntimeError("sms gateway down")

    d = _dispatcher(tmp_path, webhook_url=HOOK, webhook_retries=0, notifiers=[boom, got.append])
    d.dispatch(FRAME, "cam1", "1_rear_end", 0.8, (10, 10, 60, 60), 1.0)
    assert d.flush(5.0)
    d.close()
    assert len(got) == 1  # a failing channel never silences another
    assert d.stats()["webhook_dead_lettered"] == 1 and d.stats()["notifier_errors"] == 1


def test_cooldown_resets_when_stream_clock_restarts(tmp_path: Path) -> None:
    d = _dispatcher(tmp_path)
    assert d.dispatch(FRAME, "cam1", "1_rear_end", 0.9, (10, 10, 60, 60), 50.0)
    # New video on same camera restarts timestamps at 0: must NOT be suppressed (delta = -50)
    assert d.dispatch(FRAME, "cam1", "1_rear_end", 0.9, (10, 10, 60, 60), 2.0) is not None
    assert d.dispatch(FRAME, "cam1", "1_rear_end", 0.9, (10, 10, 60, 60), 5.0) is None  # normal debounce


def test_system_event_rate_limited_and_persisted(tmp_path: Path) -> None:
    d = _dispatcher(tmp_path)
    assert d.dispatch_system_event("stream_stalled", "x", camera_id="c1") is not None
    assert d.dispatch_system_event("stream_stalled", "x", camera_id="c1") is None
    assert d.dispatch_system_event("stream_stalled", "x", camera_id="c2") is not None
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2
    assert severity_for(0.5) == "medium" and severity_for(0.8) == "high"


# ------------------------------------------------------------------------------ health
def test_health_monitor_stall_recovery_and_error_budget(tmp_path: Path) -> None:
    now = {"t": 0.0}
    d = _dispatcher(tmp_path)
    hm = HealthMonitor(d, stall_seconds=30, max_consecutive_errors=3, clock=lambda: now["t"])
    hm.heartbeat("cam1")
    now["t"] = 20
    assert hm.check_stalls() == []
    now["t"] = 45
    assert hm.check_stalls() == ["cam1"]
    assert hm.check_stalls() == []  # reported once
    hm.heartbeat("cam1")  # recovery
    kinds = [json.loads(x)["health_event"] for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert kinds == ["stream_stalled", "stream_recovered"]

    exc = RuntimeError("boom")
    assert hm.record_error("cam1", exc) is False
    assert hm.record_error("cam1", exc) is False
    assert hm.record_error("cam1", exc) is True
    hm.record_success("cam1")
    assert hm.record_error("cam1", exc) is False


# ---------------------------------------------------------------------- pipeline fixes
def _textured_frame() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(30, 200, size=(480, 640, 3), dtype=np.uint8)


def _verifier_left_turn() -> Stage2Verifier:
    return Stage2Verifier(
        custom_predictor=lambda _: {
            "0_normal_traffic": 0.05,
            "1_rear_end": 0.02,
            "2_curve_runoff": 0.02,
            "3_left_turn_merge": 0.89,
            "4_red_light_crash": 0.02,
        }
    )


def test_two_candidates_in_one_frame_do_not_bypass_m_of_n(tmp_path: Path) -> None:
    detector = Stage1Detector(
        custom_detector=lambda f, ts: [
            Detection((40.0, 350.0, 100.0, 410.0), 0.95, 5),
            Detection((100.0, 352.0, 160.0, 412.0), 0.95, 5),
        ]
    )
    pipe = AccidentDetectionPipeline(
        detector=detector,
        verifier=_verifier_left_turn(),
        zones_path=_create_zones_file(tmp_path / "zones.json"),
        alert_dispatcher=_dispatcher(tmp_path),
        confidence_threshold=0.7,
        kfeavi_enabled=False,
        confirm_hits=2,
        confirm_window=3,
    )
    frame = _textured_frame()
    r1 = pipe.process_frame(frame, 0.0, "test_cam")
    assert r1["num_candidates"] >= 2 and r1["alerts"] == []  # one frame must never confirm 2-of-3
    r2 = pipe.process_frame(frame, 0.2, "test_cam")
    assert len(r2["alerts"]) == 1


def test_process_video_aborts_after_error_budget_and_alerts(tmp_path: Path) -> None:
    import cv2

    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(12):
        w.write(np.zeros((48, 64, 3), dtype=np.uint8))
    w.release()

    def broken(frame, ts):
        raise RuntimeError("gpu fell over")

    d = _dispatcher(tmp_path)
    pipe = AccidentDetectionPipeline(
        detector=Stage1Detector(custom_detector=broken),
        verifier=_verifier_left_turn(),
        zones_path=_create_zones_file(tmp_path / "zones.json"),
        alert_dispatcher=d,
        kfeavi_enabled=False,
        health_monitor=HealthMonitor(d, max_consecutive_errors=3),
    )
    with pytest.raises(PipelineAbort):
        pipe.process_video(video, camera_id="test_cam")
    kinds = [json.loads(x)["health_event"] for x in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert "processing_error" in kinds and "processing_errors" in kinds


def test_model_loading_is_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Stage2Verifier(checkpoint_path=tmp_path / "missing.pt")
    with pytest.raises(ValueError):
        Stage2Verifier()  # would silently use random weights
    det = Stage1Detector(custom_detector=lambda f, t: [])
    coco = {i: n for i, n in enumerate(["person", "bicycle", "car", "motorcycle", "airplane", "bus"])}
    with pytest.raises(ValueError):
        det._validate_class_names(coco)
    from src.common.constants import STAGE1_6CLASS_NAMES

    det._validate_class_names(dict(STAGE1_6CLASS_NAMES))
    with pytest.raises(ValueError):
        AccidentDetectionPipeline(
            detector=det,
            verifier=_verifier_left_turn(),
            zones_path=_create_zones_file(tmp_path / "z.json"),
            alert_dispatcher=_dispatcher(tmp_path),
            confidence_threshold=0.0,
        )


def test_traffic_light_same_timestamp_counts_once_and_tracker_clock_reset(tmp_path: Path) -> None:
    sm = TrafficLightStateSmoother(window_size=5)
    red = Detection((10, 10, 20, 20), 0.9, 3)
    green = Detection((10, 10, 20, 20), 0.9, 4)
    sm.update("c", 1.0, [green])
    for _ in range(5):  # re-evaluations inside the same frame must not stuff the window
        sm.update("c", 2.0, [red])
    assert len(sm._history["c"]) == 2

    tr = SimpleByteTracker()
    tr.update([Detection((100, 100, 140, 140), 0.9, 0)], 50.0)
    tracks = tr.update([Detection((300, 300, 340, 340), 0.9, 0)], 0.5)  # clock restarted
    assert len(tracks) == 1 and tracks[0].hits == 1 and tracks[0].speed_px_s == 0.0


def test_zone_manager_rejects_bad_homography_and_json(tmp_path: Path) -> None:
    bad = tmp_path / "z.json"
    bad.write_text(json.dumps({"cameras": {"c": {"homography_matrix": [[1, 2], [3, 4]]}}}))
    with pytest.raises(ValueError):
        ZoneManager(bad)
    bad.write_text("{not json")
    with pytest.raises(ValueError):
        ZoneManager(bad)


# --------------------------------------------------------------- runtime privacy blur
def test_derive_vehicle_privacy_regions_and_sanitizer_guards(tmp_path: Path) -> None:
    # Car (height >= 48 -> plate + cabin = 2), small car (plate only = 1), motorcycle (rider + plate = 2),
    # impact & traffic light ignored (= 0), NaN box ignored (= 0)
    dets = [
        ((100.0, 100.0, 220.0, 200.0), 0),  # car 120x100 -> 2 regions
        ((10.0, 10.0, 40.0, 35.0), 0),      # small car 30x25 -> 1 region (plate only)
        ((300.0, 150.0, 360.0, 240.0), 1),  # motorcycle 60x90 -> 2 regions
        ((400.0, 200.0, 500.0, 300.0), 5),  # accident_impact -> ignored
        ((float("nan"), 0.0, 50.0, 50.0), 0),
    ]
    regions = derive_vehicle_privacy_regions(dets, img_w=640, img_h=480)
    assert len(regions) == 5
    for x, y, w, h in regions:
        assert 0 <= x < 640 and 0 <= y < 480 and w >= 4 and h >= 4

    with pytest.raises(FileNotFoundError):
        PrivacySanitizer(face_model_path=tmp_path / "missing_yunet.onnx")

    ps = PrivacySanitizer()
    tiny = np.zeros((8, 8, 3), dtype=np.uint8)
    out, cnt = ps.sanitize_frame(tiny, source_dataset="cam1", force=True)
    assert cnt == 0 and out.shape == (8, 8, 3)


def test_runtime_alert_snapshot_and_clip_privacy_blur(tmp_path: Path) -> None:
    import cv2

    # High-frequency checkerboard inside sensitive region so Gaussian blur unmistakably lowers std
    frame = np.full((300, 400, 3), 120, dtype=np.uint8)
    checker = ((np.indices((60, 80)).sum(axis=0) % 2) * 255).astype(np.uint8)
    frame[40:100, 50:130, :] = checker[:, :, None]
    frame_orig = frame.copy()

    sanitizer = PrivacySanitizer(extra_detector_fn=lambda img: [(50, 40, 80, 60)])
    d = _dispatcher(tmp_path, privacy_blur=True, privacy_sanitizer=sanitizer)
    d.push_frame("cam1", 0.5, frame)

    p = d.dispatch(
        frame,
        "cam1",
        "1_rear_end",
        0.92,
        (220, 160, 340, 260),
        1.0,
        save_evidence_clip=True,
        async_webhook=False,
    )
    assert p is not None
    assert p["privacy_blurred"] is True and p["privacy_blur_regions"] == 1
    assert np.array_equal(frame, frame_orig)  # caller frame must not be mutated

    snap = cv2.imread(p["saved_snapshot_path"])
    assert snap is not None
    # Sensitive checkerboard region must be heavily smoothed compared to original
    assert float(snap[48:92, 58:122].std()) < float(frame_orig[48:92, 58:122].std()) * 0.4
    # Red bbox border drawn AFTER blurring must remain bright red (BGR: high R, low B/G)
    border_px = snap[160, 260]
    assert int(border_px[2]) > 200 and int(border_px[0]) < 50

    # Evidence clip frames must also be blurred
    assert p["evidence_clip_path"] is not None
    cap = cv2.VideoCapture(p["evidence_clip_path"])
    ok, clip_fr = cap.read()
    cap.release()
    assert ok and clip_fr is not None
    assert float(clip_fr[48:92, 58:122].std()) < float(frame_orig[48:92, 58:122].std()) * 0.4
    assert d.stats()["privacy_regions_blurred"] >= 2  # snapshot + buffered clip frame

    # Opt-out keeps snapshot unblurred
    d_off = _dispatcher(tmp_path / "off", privacy_blur=False, privacy_sanitizer=sanitizer)
    p_off = d_off.dispatch(frame, "cam1", "1_rear_end", 0.92, (220, 160, 340, 260), 1.0, async_webhook=False)
    assert p_off is not None and p_off["privacy_blurred"] is False and p_off["privacy_blur_regions"] == 0


def test_privacy_blur_failure_never_suppresses_alert_and_pipeline_passes_vehicle_regions(
    tmp_path: Path,
) -> None:
    import cv2

    # 1. Faulty custom detector must NOT drop the safety-critical alert
    broken_san = PrivacySanitizer(extra_detector_fn=lambda img: (_ for _ in ()).throw(RuntimeError("detector crash")))
    d = _dispatcher(tmp_path / "err", privacy_blur=True, privacy_sanitizer=broken_san)
    p = d.dispatch(FRAME, "cam1", "1_rear_end", 0.91, (10, 10, 80, 80), 1.0, async_webhook=False)
    assert p is not None and p["privacy_blurred"] is False and p["privacy_blur_regions"] == 0
    assert d.stats()["privacy_blur_errors"] == 1 and d.stats()["alerts_emitted"] == 1

    # 2. End-to-end pipeline derives vehicle plate/rider regions from Stage 1 detections
    #    while still feeding UNBLURRED crops to Stage 2
    frame = _textured_frame()
    checker = ((np.indices((100, 120)).sum(axis=0) % 2) * 255).astype(np.uint8)
    # Put high-contrast texture inside the detected car box (300..420, 100..200)
    frame[100:200, 300:420, :] = checker[:, :, None]

    seen_stds: List[float] = []

    def mock_det(f: np.ndarray, ts: float) -> List[Detection]:
        return [
            Detection((40.0, 350.0, 150.0, 430.0), 0.95, 5),  # accident_impact in Left_Turn_Merge_Zone
            Detection((300.0, 100.0, 420.0, 200.0), 0.92, 0),  # car -> plate + cabin regions derived
        ]

    def mock_ver(crop: np.ndarray) -> Dict[str, float]:
        seen_stds.append(float(crop.std()))
        return {
            "0_normal_traffic": 0.04,
            "1_rear_end": 0.02,
            "2_curve_runoff": 0.02,
            "3_left_turn_merge": 0.90,
            "4_red_light_crash": 0.02,
        }

    d_pipe = _dispatcher(tmp_path / "pipe", privacy_blur=True)
    pipe = AccidentDetectionPipeline(
        detector=Stage1Detector(custom_detector=mock_det),
        verifier=Stage2Verifier(custom_predictor=mock_ver),
        zones_path=_create_zones_file(tmp_path / "zones.json"),
        alert_dispatcher=d_pipe,
        confidence_threshold=0.70,
        kfeavi_enabled=False,
        confirm_hits=2,
        confirm_window=3,
    )
    pipe.process_frame(frame, 0.0, "test_cam")
    r2 = pipe.process_frame(frame, 0.2, "test_cam")
    assert len(seen_stds) == 2 and all(s > 20.0 for s in seen_stds)
    assert len(r2["alerts"]) == 1
    alert = r2["alerts"][0]
    assert alert["privacy_blurred"] is True
    assert alert["privacy_blur_regions"] == 2  # car plate band + cabin face band
    snap = cv2.imread(alert["saved_snapshot_path"])
    assert snap is not None
    # Plate band inside car (x=318..402, y=165..200) must be blurred vs original checkerboard
    assert float(snap[172:194, 326:394].std()) < float(frame[172:194, 326:394].std()) * 0.4

