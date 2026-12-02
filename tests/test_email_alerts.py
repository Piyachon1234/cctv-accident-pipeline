"""Unit and integration tests for hardened SMTP EmailAlertNotifier."""

from __future__ import annotations

import smtplib
from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np
import pytest

from src.common.security import sanitize_header_value, validate_email_address, validate_smtp_host
from src.inference.alert_dispatcher import AlertDispatcher
from src.inference.email_notifier import EmailAlertNotifier, parse_recipients


class _FakeSMTP:
    """In-memory SMTP stub recording logins and sent EmailMessages."""

    def __init__(self, sent_log: List[Tuple[str, List[str], Any]], fail_plan: List[Exception] | None = None) -> None:
        self.sent_log = sent_log
        self.fail_plan = fail_plan if fail_plan is not None else []
        self.logged_in: Tuple[str, str] | None = None

    def __enter__(self) -> "_FakeSMTP":
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def login(self, user: str, password: str) -> None:
        self.logged_in = (user, password)
        if self.fail_plan and isinstance(self.fail_plan[0], smtplib.SMTPAuthenticationError):
            raise self.fail_plan.pop(0)

    def send_message(self, msg: Any, from_addr: str = "", to_addrs: List[str] | None = None) -> None:
        if self.fail_plan:
            raise self.fail_plan.pop(0)
        self.sent_log.append((from_addr, list(to_addrs or []), msg))


def test_email_and_smtp_security_validators() -> None:
    assert validate_email_address("  ops+cctv@ku.ac.th ") == "ops+cctv@ku.ac.th"
    assert parse_recipients("a@example.com, b@ku.ac.th, A@example.com") == [
        "a@example.com",
        "b@ku.ac.th",
    ]
    # Header injection / malformed addresses rejected
    for bad in ("a@b.com\r\nBcc: evil@x.com", "a@b.com\nInjected: 1", "not-an-email", "a..b@c.com", ""):
        with pytest.raises(ValueError):
            validate_email_address(bad)

    assert sanitize_header_value("hello\r\nBcc: bad@x.com") == "hello Bcc: bad@x.com"

    # SSRF guards on SMTP host
    with pytest.raises(ValueError):
        validate_smtp_host("169.254.169.254")
    with pytest.raises(ValueError):
        validate_smtp_host("127.0.0.1", allow_private_network=False)
    assert validate_smtp_host("127.0.0.1", allow_private_network=True) == "127.0.0.1"
    with pytest.raises(ValueError):
        validate_smtp_host("smtp://user:pass@smtp.gmail.com")

    # Plaintext SMTP rejected unless allow_insecure_smtp=True
    with pytest.raises(ValueError):
        EmailAlertNotifier(
            smtp_host="127.0.0.1",
            to_addrs="ops@example.com",
            from_addr="bot@example.com",
            use_ssl=False,
            use_starttls=False,
            allow_private_smtp=True,
        )


def test_email_message_formatting_escaping_pdpa_and_path_traversal_guard(tmp_path: Path) -> None:
    snaps = tmp_path / "snaps"
    snaps.mkdir()
    good_snap = snaps / "cam01_crash.jpg"
    cv2.imwrite(str(good_snap), np.full((64, 64, 3), 120, dtype=np.uint8))

    outside_secret = tmp_path / "outside_secret.jpg"
    cv2.imwrite(str(outside_secret), np.full((32, 32, 3), 50, dtype=np.uint8))

    sent: List[Tuple[str, List[str], Any]] = []
    notifier = EmailAlertNotifier(
        smtp_host="127.0.0.1",
        to_addrs=["ops@ku.ac.th"],
        from_addr="cctv-bot@ku.ac.th",
        smtp_user="cctv-bot@ku.ac.th",
        smtp_password="super-secret-app-password",
        allow_private_smtp=True,
        allowed_snapshot_dir=snaps,
        dead_letter_path=tmp_path / "email_dl.jsonl",
        smtp_factory=lambda *a, **kw: _FakeSMTP(sent),
    )

    # Password MUST never appear in repr
    assert "super-secret-app-password" not in repr(notifier)

    # 1. Valid privacy-blurred snapshot inside snaps/ -> attached, HTML escaped, full path redacted
    payload = {
        "alert_id": "abc123",
        "event_type": "accident",
        "severity": "critical",
        "camera_id": "bma_cam_01",
        "accident_type": "4_red_light_crash",
        "confidence": 0.942,
        "bbox": [10, 20, 100, 120],
        "saved_snapshot_path": str(good_snap),
        "privacy_blurred": True,
        "privacy_blur_regions": 3,
        "model_provenance": {"stage2": {"model_name": "shufflenet_v2_x2_0", "sha256_prefix": "deadbeef"}},
    }
    assert notifier(payload) is True
    assert len(sent) == 1
    msg = sent[0][2]
    assert "[CRITICAL]" in msg["Subject"]
    assert "4_red_light_crash" in msg["Subject"]
    # Internal host path redacted from body text
    body_text = msg.get_body(preferencelist=("plain",)).get_content()
    body_html = msg.get_body(preferencelist=("html",)).get_content()
    assert str(tmp_path) not in body_text
    assert str(tmp_path) not in body_html
    assert "cam01_crash.jpg" in body_text
    assert "ฝ่าไฟแดงชนกลางแยก" in body_text
    attachments = list(msg.iter_attachments())
    assert len(attachments) == 1
    assert attachments[0].get_filename() == "cam01_crash.jpg"

    # 2. Unblurred snapshot blocked by PDPA guard (still sends text/HTML alert without attachment!)
    payload_unblurred = dict(payload, alert_id="unblurred1", privacy_blurred=False)
    assert notifier(payload_unblurred) is True
    assert len(list(sent[1][2].iter_attachments())) == 0

    # 3. Path traversal outside allowed_snapshot_dir blocked
    payload_escape = dict(payload, alert_id="escape1", saved_snapshot_path=str(outside_secret))
    assert notifier(payload_escape) is True
    assert len(list(sent[2][2].iter_attachments())) == 0
    assert notifier.stats()["attachments_included"] == 1
    assert notifier.stats()["attachments_skipped"] == 2

    # 4. System health event + XSS escaping
    health_payload = {
        "alert_id": "sys1",
        "event_type": "system_health",
        "health_event": "stream_stalled",
        "severity": "critical",
        "camera_id": "cam_01",
        "message": "<script>alert(1)</script> stall detected",
    }
    assert notifier(health_payload) is True
    h_html = sent[3][2].get_body(preferencelist=("html",)).get_content()
    assert "<script>" not in h_html
    assert "&lt;script&gt;" in h_html


def test_email_retries_transient_fails_fast_on_auth_and_integrates_with_dispatcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.inference.email_notifier.time.sleep", lambda _: None)
    sent: List[Tuple[str, List[str], Any]] = []

    # 1. Transient 421 error succeeds on retry
    transient_plan: List[Exception] = [smtplib.SMTPResponseException(421, b"try again")]
    n_retry = EmailAlertNotifier(
        smtp_host="127.0.0.1",
        to_addrs="ops@example.com",
        from_addr="bot@example.com",
        allow_private_smtp=True,
        retries=2,
        attach_snapshot=False,
        dead_letter_path=tmp_path / "dl1.jsonl",
        smtp_factory=lambda *a, **kw: _FakeSMTP(sent, fail_plan=transient_plan),
    )
    assert n_retry({"alert_id": "r1", "severity": "high", "camera_id": "c1", "accident_type": "1_rear_end", "confidence": 0.85}) is True
    assert len(sent) == 1
    assert not (tmp_path / "dl1.jsonl").exists()

    # 2. Permanent 535 auth error fails fast (only 1 attempt) and writes dead-letter WITHOUT password
    auth_calls = {"n": 0}

    def _auth_fail_factory(*a: Any, **kw: Any) -> _FakeSMTP:
        auth_calls["n"] += 1
        return _FakeSMTP(sent, fail_plan=[smtplib.SMTPAuthenticationError(535, b"bad creds")])

    dl_path = tmp_path / "dl_auth.jsonl"
    n_auth = EmailAlertNotifier(
        smtp_host="127.0.0.1",
        to_addrs="ops@example.com",
        from_addr="bot@example.com",
        smtp_user="bot@example.com",
        smtp_password="my-secret-password-xyz",
        allow_private_smtp=True,
        retries=3,
        attach_snapshot=False,
        dead_letter_path=dl_path,
        smtp_factory=_auth_fail_factory,
    )
    assert n_auth({"alert_id": "a1", "severity": "critical", "camera_id": "c1", "accident_type": "2_curve_runoff", "confidence": 0.95}) is False
    assert auth_calls["n"] == 1
    dl_text = dl_path.read_text(encoding="utf-8")
    assert "smtp_auth_failed_535" in dl_text
    assert "my-secret-password-xyz" not in dl_text

    # 3. Full async integration with AlertDispatcher + runtime privacy blur + snapshot attachment
    snaps = tmp_path / "disp_snaps"
    e2e_sent: List[Tuple[str, List[str], Any]] = []
    email_bridge = EmailAlertNotifier(
        smtp_host="127.0.0.1",
        to_addrs="ops@example.com",
        from_addr="bot@example.com",
        allow_private_smtp=True,
        allowed_snapshot_dir=snaps,
        min_severity="high",
        dead_letter_path=tmp_path / "dl_e2e.jsonl",
        smtp_factory=lambda *a, **kw: _FakeSMTP(e2e_sent),
    )
    disp = AlertDispatcher(
        alerts_log_path=tmp_path / "alerts.jsonl",
        snapshots_dir=snaps,
        dead_letter_path=tmp_path / "wh_dl.jsonl",
        system_events_log_path=tmp_path / "sys.jsonl",
        notifiers=[email_bridge],
        privacy_blur=True,
    )
    frame = np.full((180, 240, 3), 100, dtype=np.uint8)
    # Low-confidence medium alert (0.65) -> filtered out by min_severity="high"
    disp.dispatch(frame, "cam_01", "1_rear_end", 0.65, (10, 10, 80, 80), 1.0, async_webhook=True)
    # Critical alert (0.93) -> delivered asynchronously with blurred snapshot attached
    disp.dispatch(
        frame,
        "cam_01",
        "4_red_light_crash",
        0.93,
        (20, 20, 120, 120),
        2.0,
        async_webhook=True,
        privacy_regions_xywh=[(30, 30, 40, 20)],
    )
    disp.close(timeout=5.0)

    assert email_bridge.stats()["emails_skipped_severity"] == 1
    assert email_bridge.stats()["emails_sent"] == 1
    assert email_bridge.stats()["attachments_included"] == 1
    assert len(e2e_sent) == 1
    assert len(list(e2e_sent[0][2].iter_attachments())) == 1
