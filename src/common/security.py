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
import logging
import os
import re
import socket
import time
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

logger = logging.getLogger("cctv.security")

CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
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

    host = parsed.hostname
    addrs = []
    try:
        addrs = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
            addrs = [ipaddress.ip_address(i[4][0].split("%")[0]) for i in infos]
        except (socket.gaierror, ValueError, OSError) as exc:
            logger.warning("Could not resolve webhook host %s at start-up: %s", host, exc)

    for ip in addrs:
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
            raise ValueError(f"Webhook host resolves to forbidden address {ip}")
        if (ip.is_loopback or ip.is_private) and not allow_private_network:
            raise ValueError(
                f"Webhook host resolves to private/loopback address {ip}; "
                "set allow_private_webhook=True if this is intentional"
            )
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
