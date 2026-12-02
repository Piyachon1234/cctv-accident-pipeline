"""Security helpers shared by the inference, alerting and data-acquisition code.

Covers:
* identifier / filename validation (blocks path traversal through ``camera_id`` or remote file names)
* webhook URL validation (HTTPS-only by default, SSRF guard against link-local / private targets)
* HMAC-SHA256 payload signing + verification (authenticity and replay protection for alert receivers)
* best-effort file permission hardening for evidence artifacts (snapshots can show faces / plates)
"""

from __future__ import annotations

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
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

logger = logging.getLogger("cctv.security")

CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
EMAIL_ADDR_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
)
SMTP_HOST_RE = re.compile(r"^[A-Za-z0-9._-]{1,253}$")
SIGNATURE_HEADER = "X-Signature-256"
TIMESTAMP_HEADER = "X-Alert-Timestamp"
ALERT_ID_HEADER = "X-Alert-Id"
PATH_FIELDS = ("saved_snapshot_path", "evidence_clip_path")


def validate_camera_id(camera_id: Any) -> str:
    """Return ``camera_id`` if it is a safe identifier, else raise ``ValueError``.

    camera_id is interpolated into snapshot / mask file names, so ``../`` or absolute
    paths must never be accepted.
    """
    if not isinstance(camera_id, str) or not CAMERA_ID_RE.match(camera_id) or ".." in camera_id:
        raise ValueError(
            f"Invalid camera_id {camera_id!r}: must match {CAMERA_ID_RE.pattern} and not contain '..'"
        )
    return camera_id


def sanitize_filename(name: Any, default: str = "unnamed") -> str:
    """Reduce an untrusted (e.g. remote metadata) file name to a safe basename."""
    base = Path(str(name).replace("\\", "/")).name.strip()
    if base in ("", ".", ".."):
        return default
    return base


def safe_join(base: str | Path, *parts: str) -> Path:
    """Join ``parts`` under ``base`` and guarantee the result stays inside ``base``."""
    base_resolved = Path(base).resolve()
    target = base_resolved.joinpath(*parts).resolve()
    if target != base_resolved and base_resolved not in target.parents:
        raise ValueError(f"Path escapes base directory: {target}")
    return target


def _check_host_ssrf(
    host: str,
    port: int,
    allow_private_network: bool,
    label: str,
    private_flag_name: str,
) -> None:
    """Resolve ``host`` and reject link-local/multicast/reserved (and optionally private) IPs."""
    addrs = []
    try:
        addrs = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, int(port))
            addrs = [ipaddress.ip_address(i[4][0].split("%")[0]) for i in infos]
        except (socket.gaierror, ValueError, OSError) as exc:
            logger.warning("Could not resolve %s host %s at start-up: %s", label, host, exc)

    for ip in addrs:
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
            raise ValueError(f"{label} host resolves to forbidden address {ip}")
        if (ip.is_loopback or ip.is_private) and not allow_private_network:
            raise ValueError(
                f"{label} host resolves to private/loopback address {ip}; "
                f"set {private_flag_name}=True if this is intentional"
            )


def validate_webhook_url(
    url: str,
    allow_insecure: bool = False,
    allow_private_network: bool = False,
) -> str:
    """Validate an alert webhook URL and return it unchanged.

    * https only (``allow_insecure`` permits http for lab setups)
    * no embedded credentials (they leak into logs / dead-letter files)
    * link-local, multicast, unspecified (cloud metadata 169.254.169.254) always rejected
    * loopback / private ranges rejected unless ``allow_private_network``
    DNS failures are non-fatal (offline start-up) but literal IPs are always checked.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http"):
        raise ValueError(f"Webhook URL must use https (got scheme {parsed.scheme!r})")
    if parsed.scheme == "http" and not allow_insecure:
        raise ValueError("Plain-http webhook rejected; use https or set allow_insecure_webhook=True")
    if not parsed.hostname:
        raise ValueError("Webhook URL has no hostname")
    if parsed.username or parsed.password:
        raise ValueError("Webhook URL must not embed credentials; use the signing secret instead")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    _check_host_ssrf(parsed.hostname, port, allow_private_network, "Webhook", "allow_private_webhook")
    return url


def sign_payload(secret: str, timestamp: str, body: bytes) -> str:
    """Return ``sha256=<hex>`` HMAC over ``"<timestamp>." + body``."""
    mac = hmac.new(secret.encode("utf-8"), timestamp.encode("utf-8") + b"." + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


def verify_signature(
    secret: str,
    timestamp: str,
    body: bytes,
    signature: str,
    tolerance_seconds: float = 300.0,
    now: Optional[float] = None,
) -> bool:
    """Receiver-side verification: constant-time compare + replay window check."""
    try:
        age = abs((time.time() if now is None else now) - float(timestamp))
    except (TypeError, ValueError):
        return False
    if age > tolerance_seconds:
        return False
    return hmac.compare_digest(sign_payload(secret, timestamp, body), signature or "")


def redact_paths(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of payload where local filesystem paths are reduced to basenames."""
    out = dict(payload)
    for key in PATH_FIELDS:
        if out.get(key):
            out[key] = Path(str(out[key])).name
    return out


def harden_path(path: str | Path, mode: int) -> None:
    """Best-effort chmod (no-op on failure / unsupported filesystems)."""
    try:
        os.chmod(path, mode)
    except OSError as exc:  # pragma: no cover - platform dependent
        logger.debug("chmod %s failed: %s", path, exc)


def sanitize_header_value(value: Any, max_len: int = 200) -> str:
    """Strip CR/LF and control characters from header values to prevent SMTP header injection."""
    text = str(value)
    cleaned = "".join(" " if ord(ch) < 32 or ord(ch) == 127 else ch for ch in text)
    cleaned = " ".join(cleaned.split())
    return cleaned[:max_len]


def validate_email_address(address: Any) -> str:
    """Validate a single email address and reject CR/LF header-injection attempts."""
    if not isinstance(address, str):
        raise ValueError(f"Email address must be a string, got {type(address).__name__}")
    raw = address.strip()
    if not raw or len(raw) > 254:
        raise ValueError(f"Invalid email address length: {address!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError(f"Control characters forbidden in email address: {address!r}")
    if not EMAIL_ADDR_RE.match(raw) or ".." in raw:
        raise ValueError(f"Malformed email address: {address!r}")
    return raw


def sha256_file(path: str | Path, chunk_size: int = 65536) -> str:
    """Compute streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def append_jsonl_secure(
    path: str | Path,
    record: Dict[str, Any],
    lock: Optional[threading.Lock] = None,
    mode: int = 0o600,
) -> None:
    """Append one JSONL record with fsync and owner-only permissions on creation."""
    p = Path(path)
    line = json.dumps(record, default=str) + "\n"

    def _write() -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        new_file = not p.exists()
        with p.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        if new_file:
            harden_path(p, mode)

    if lock is not None:
        with lock:
            _write()
    else:
        _write()


def validate_smtp_host(
    host: Any,
    port: int = 587,
    allow_private_network: bool = False,
) -> str:
    """Validate an SMTP server hostname/IP with SSRF protection against link-local/private targets."""
    if not isinstance(host, str):
        raise ValueError(f"SMTP host must be a string, got {type(host).__name__}")
    cleaned = host.strip()
    if not cleaned or not SMTP_HOST_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid SMTP host {host!r}")
    if not (1 <= int(port) <= 65535):
        raise ValueError(f"Invalid SMTP port: {port}")
    _check_host_ssrf(cleaned, int(port), allow_private_network, "SMTP", "allow_private_smtp")
    return cleaned
