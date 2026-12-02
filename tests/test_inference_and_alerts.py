"""Tests for tracker, Thailand LHT ROI rules, SSRF/HMAC/SMTP email alerting, and live inference."""

from __future__ import annotations

import json
import smtplib
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pytest

from src.common.security import (
    sanitize_header_value,
    sign_payload,
    validate_camera_id,
    validate_email_address,
    validate_smtp_host,
    validate_webhook_url,
    verify_signature,
)
from src.inference.alerts import AlertDispatcher, AlertPayload, EmailAlertNotifier
from src.inference.pipeline import AccidentInferencePipeline, Stage2Verifier
from src.inference.tracker_roi import AccidentRuleEvaluator, Detection, SimpleIOUTracker, ZoneManager


class _FakeSMTP:
    def __init__(self, log: List[Tuple[str, List[str], Any]], fails: int = 0) -> None:
        self.log = log
        self.fails = fails

    def __enter__(self) -> "_FakeSMTP":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def login(self, user: str, pwd: str) -> None:
        return None

    def send_message(self, msg: Any, from_addr: str = "", to_addrs: Any = None) -> None:
        if self.fails > 0:
            self.fails -= 1
            raise smtplib.SMTPException("transient error")
        self.log.append((from_addr, list(to_addrs or []), msg))


def test_security_guards_block_ssrf_traversal_and_header_injection() -> None:
    with pytest.raises(ValueError):
        validate_camera_id("../etc/passwd")
    with pytest.raises(ValueError):
        validate_webhook_url("http://example.com/hook")
    with pytest.raises(ValueError):
        validate_webhook_url("https://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError):
        validate_smtp_host("127.0.0.1")
    with pytest.raises(ValueError):
        validate_email_address("ops@example.com\r\nBcc: evil@attacker.com")
    assert "\n" not in sanitize_header_value("ok\r\nBcc: x")

    sig = sign_payload("sec", "1700000000", b'{"ok":1}')
    assert verify_signature("sec", "1700000000", b'{"ok":1}', sig, now=1700000010.0)
    assert not verify_signature("sec", "1700000000", b'{"ok":1}', sig, now=1700000999.0)


def test_tracker_roi_rules_and_e2e_pipeline_with_email(tmp_path: Path) -> None:
    zones_p = tmp_path / "zones.json"
    zones_p.write_text(json.dumps({
        "cameras": {
            "cam_bkk": {
                "Road_Boundary_Zone": [[0, 0], [300, 0], [300, 300], [0, 300]],
                "Left_Turn_Merge_Zone": [[50, 50], [200, 50], [200, 200], [50, 200]],
                "Intersection_Conflict_Zone": [[100, 100], [250, 100], [250, 250], [100, 250]],
            }
        }
    }), encoding="utf-8")
    zm = ZoneManager(zones_p)
    tracker = SimpleIOUTracker()
    rules = AccidentRuleEvaluator(zm)

    dets = [
        Detection((80, 80, 160, 160), 0.9, 0),
        Detection((110, 110, 190, 190), 0.9, 0),
        Detection((10, 10, 30, 40), 0.95, 3),  # red light
    ]
    tracks = tracker.update(dets, 0.0)
    cands = rules.evaluate_all(tracks, dets, 0.0, "cam_bkk")
    ctypes = {c.candidate_type for c in cands}
    assert "3_left_turn_merge" in ctypes and "4_red_light_crash" in ctypes

    sent_log: List[Tuple[str, List[str], Any]] = []
    email_notifier = EmailAlertNotifier(
        smtp_host="127.0.0.1",
        to_addrs="ops@example.com",
        from_addr="cctv@example.com",
        allow_private_smtp=True,
        dead_letter_path=tmp_path / "email_dl.jsonl",
        smtp_factory=lambda *a, **kw: _FakeSMTP(sent_log),
    )
    dispatcher = AlertDispatcher(
        log_path=tmp_path / "alerts.jsonl",
        snapshot_dir=tmp_path / "snaps",
        dead_letter_path=tmp_path / "dl.jsonl",
        cooldown_seconds=10.0,
        notifiers=[email_notifier],
    )

    class _StubS1:
        def detect(self, frame: np.ndarray) -> List[Detection]:
            return [Detection((50, 50, 180, 180), 0.92, 5)]

    s2 = Stage2Verifier(custom_predictor=lambda crop: {
        "0_normal_traffic": 0.03, "1_rear_end": 0.02, "2_curve_runoff": 0.02, "3_left_turn_merge": 0.90, "4_red_light_crash": 0.03
    })
    pipe = AccidentInferencePipeline(_StubS1(), s2, zones_path=zones_p, alert_dispatcher=dispatcher, confidence_threshold=0.55)
    frame = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    out1 = pipe.process_frame(frame, 0.0, "cam_bkk")
    out2 = pipe.process_frame(frame, 1.0, "cam_bkk")  # suppressed by cooldown
    assert len(out1["alerts"]) == 1 and len(out2["alerts"]) == 0
    assert len(sent_log) == 1
    assert any(part.get_content_type() == "image/jpeg" for part in sent_log[0][2].iter_attachments())

    # Persistent email failure lands in dead-letter queue
    fail_notifier = EmailAlertNotifier(
        smtp_host="127.0.0.1", to_addrs="ops@example.com", allow_private_smtp=True,
        max_retries=1, dead_letter_path=tmp_path / "fail_dl.jsonl",
        smtp_factory=lambda *a, **kw: _FakeSMTP([], fails=5),
    )
    assert fail_notifier.send(AlertPayload("cam_bkk", "1_rear_end", 0.9, (0, 0, 50, 50)).to_dict()) is False
    assert (tmp_path / "fail_dl.jsonl").exists()
