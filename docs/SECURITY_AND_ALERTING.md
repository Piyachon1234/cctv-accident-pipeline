# Security, Bug Audit & Alerting Guide

Audit of the two-stage CCTV accident pipeline (inference, alerting, data acquisition). 42 tests pass
(24 original + 18 new in `tests/test_security_alerts.py`).

## 1. Bugs found and fixed

| # | Severity | Where | Problem | Fix |
|---|----------|-------|---------|-----|
| 1 | **Critical** | `pipeline.py` CLI / `Stage1Detector` | Default `--stage1-weights yolo26m.pt` is the **COCO** model (80 classes, id 5 = `bus`). Every bus became an `accident_impact`. | Weights' class map is validated (6-class exact match / 1-class); COCO is rejected. CLI defaults to the trained `best.pt`. |
| 2 | **Critical** | `Stage2Verifier` | Missing/`None` checkpoint silently built a **randomly initialised** classifier that then raised real alerts. | Missing checkpoint → `FileNotFoundError`; no checkpoint → error unless `allow_untrained=True`. Class-name list and thresholds validated. |
| 3 | High | `pipeline.py` M-of-N | Two overlapping candidates with the same class/cell in **one frame** each recorded a hit → a single frame satisfied "2-of-3". | One hit per (class, cell) per frame; strongest candidate is dispatched. |
| 4 | High | `AlertDispatcher` cooldown | Cooldown used stream time; a new video/stream restart (timestamp goes backwards) gave a negative delta → alerts suppressed until the clock caught up. | Backwards clock = cooldown expired; `reset_camera()` on new video / regression. |
| 5 | High | `TrafficLightStateSmoother` | `evaluate_all` is re-run per candidate in one frame, so one frame cast several votes and skewed the red/green majority. | Same timestamp replaces the last vote. |
| 6 | High | `SimpleByteTracker` | Timestamp regression clamped `dt` to 1 ms → absurd velocities → fake rear-end / run-off candidates. | Tracker resets when the clock goes backwards. |
| 7 | High | `process_video` | Any exception in a frame killed the monitor silently (no alert). | Per-frame error budget, `system_health` alerts, `PipelineAbort` when exhausted. |
| 8 | High | `PrivacySanitizer` | OpenCV 5.1 dropped `CascadeClassifier` and bundled Haar XMLs, so `PrivacySanitizer` silently loaded 0 cascades and blurred nothing. | Guarded for OpenCV 4 & 5, added thread lock, added OpenCV 5 `FaceDetectorYN` (`--face-model`) support, and added `derive_vehicle_privacy_regions()` for Stage 1 vehicle plate & rider/cabin face bands. |
| 9 | Medium | `AlertDispatcher` | Webhook failures swallowed with `except: pass`; one thread per alert (unbounded); unlocked JSONL appends; daemon threads lost alerts at exit; disk-write failure lost the alert. | Bounded queue + single worker, retries with jitter, 4xx not retried, locked fsync'd appends, `flush()/close()`, alert still delivered if the log write fails. |
| 10 | Medium | CLI | No way to configure the webhook; evidence clips never enabled. | `--webhook-url`, `--save-evidence-clips`, `--no-privacy-blur`, `--face-model`, secret via env. |
| 11 | Medium | `ZoneManager` | Unknown `camera_id` silently used another camera's zones; bad homography crashed mid-stream. | Warning once per unknown camera; homography/JSON validated at load. |
| 12 | Medium | `Stage2EnsembleVerifier` | Mismatched/negative/NaN weights silently truncated by `zip`. | Strict validation. |
| 13 | Low | thresholds | 0/NaN per-class thresholds (from a checkpoint) would alert on everything. | Only values in (0, 1] accepted. |

## 2. Security hardening

| Risk | Mitigation (`src/common/security.py`) |
|------|----------------------------------------|
| Path traversal via `camera_id` (snapshot + ROI mask paths) | `validate_camera_id` + `safe_join` on every entry point |
| Path traversal via remote Zenodo file names | `sanitize_filename` |
| Zip bomb / symlink / member flood in dataset archives | member, size and ratio caps; symlink entries skipped |
| Unverified downloads | HTTPS-only; MD5 verified when the record provides one |
| Forged / replayed alerts | HMAC-SHA256 over `timestamp.body` (`X-Signature-256`, `X-Alert-Timestamp`, `X-Alert-Id`) |
| SSRF / plaintext webhook | HTTPS only, no URL credentials, link-local/metadata always blocked, private/loopback blocked unless `allow_private_webhook` |
| Redirect abuse | `allow_redirects=False` |
| Info leak | Local filesystem paths reduced to basenames in webhook payloads |
| World-readable evidence (faces/plates) | Snapshots/clips/logs created `0600`, snapshot dir `0700` |
| Unblurred faces & plates in alert exports | Runtime privacy blur ON by default in `AlertDispatcher` (blurs vehicle plate & rider/cabin bands + optional YuNet ONNX / custom detector BEFORE drawing alert boxes; applies to both snapshots and evidence clips without affecting Stage 1/2 inference) |
| SMTP header injection / SSRF / credential leak / unsafe email attachments | `EmailAlertNotifier` (`src/inference/email_notifier.py`): TLS (STARTTLS 587 / SSL 465) required by default, SMTP host SSRF guard, strict email + header CR/LF validation, HTML XSS escaping, password env-only (`ALERT_SMTP_PASSWORD`, never logged/repr'd), PDPA `privacy_blurred=True` + snapshot directory containment check on attachments |

## 3. Alert system upgrades

* `alert_id`, `severity` (`critical ≥ 0.90`, `high ≥ 0.75`, else `medium`), `schema_version` on every alert.
* Delivery: bounded queue, retry + jittered backoff, dead-letter file, `replay_dead_letter()`.
* `notifiers=[callable, ...]`: extra channels (SMS/LINE/e-mail bridge) always run, isolated from each other.
* **Escalation**: N consecutive delivery failures raise a `webhook_delivery_failing` critical event.
* **System-health alerts** (`logs/system_events.jsonl` + same channels, rate-limited): `stream_stalled`,
  `stream_recovered`, `processing_error(s)`. Start the watchdog for live RTSP: `pipe.health.start()`.
* `dispatcher.stats()` exposes counters for dashboards.

### Operating it

```bash
export ALERT_WEBHOOK_URL=https://alerts.example.org/hook
export ALERT_WEBHOOK_SECRET="$(openssl rand -hex 32)"   # share with the receiver out-of-band
python -m src.inference.pipeline --source cctv.mp4 --camera-id bma_intersection_01 \
    --stage2-ckpt logs/stage2_classifiers/shufflenet_v2_x2_0/shufflenet_v2_x2_0_best.pt --save-evidence-clips
```

Receiver side:

```python
from src.common.security import verify_signature
ok = verify_signature(SECRET, request.headers["X-Alert-Timestamp"], request.body, request.headers["X-Signature-256"])
```

Deduplicate on `X-Alert-Id` at the receiver (delivery is at-least-once).

### SMTP Email Alerting (`src/inference/email_notifier.py`)

Supports Gmail (App Password), Outlook/Office 365, KU Mail, or any TLS-enabled SMTP server:

```bash
export ALERT_SMTP_HOST="smtp.gmail.com"
export ALERT_SMTP_PORT="587"
export ALERT_SMTP_USER="your.email@gmail.com"
export ALERT_SMTP_PASSWORD="your-16-char-app-password"   # env-only, never pass via CLI
export ALERT_EMAIL_TO="operator@example.com"

# 1) Quick verification test email
python -m src.inference.email_notifier --test

# 2) Run CCTV pipeline with live email alerts + privacy-blurred JPEG attachment
python -m src.inference.pipeline \
    --source path/to/cctv.mp4 \
    --camera-id bma_intersection_01 \
    --stage1-weights logs/stage1_yolo26m/yolo26m_6class_640/weights/best.pt \
    --stage2-ckpt logs/stage2_classifiers_v5_cv/shufflenet_v2_x2_0/shufflenet_v2_x2_0_best.pt \
    --email-min-severity high
```

Failed email deliveries are logged (redacted, without credentials) to `logs/email_alerts_dead_letter.jsonl` (`0600`).

## 4. Resolved data hygiene & remaining items (need your decision)

Resolved:
* **1,920 iCloud conflict duplicates** (`* 2.jpg`, `* 2.txt`) in `data/stage2_crops/train/*` and
  `data/stage1_yolo_single_cls/{images,labels}/*` plus empty `.venv 2`, empty `data/stage2_crops_v4 2`, and duplicate
  symlink `data/stage2_crops_v4 3` were verified against their intact local originals and removed. `stage1_yolo` and
  `stage1_yolo_single_cls` now match 1-to-1 (`4496/1077/1436`, 0 orphans, 0 missing). Move the project out of the
  iCloud-synced Desktop (or keep data dirs `.nosync`) to prevent iCloud from recreating conflicts.
* **Runtime alert privacy blurring** is now enabled by default on exported snapshots and evidence clips (opt-out with
  `--no-privacy-blur`; pass `--face-model <yunet.onnx>` for OpenCV 5 face detection in addition to Stage 1 vehicle
  plate/rider-face regions).

Remaining items not changed:
1. `single_cls` mode: `check_rule_satisfaction` accepts `1_rear_end` / `2_curve_runoff` with no spatial evidence, so the
   rule gate adds no protection there (Stage 2 + M-of-N are the only filters).
2. `evaluate_red_light_crash`: with no `Intersection_Conflict_Zone` polygon (or any camera falling back to defaults),
   any two overlapping vehicles during a red light qualify as a candidate (queued cars at the stop line).
3. `_clean_output_dirs` recursively deletes every file under the configured output dirs; a mistyped path in
   `cleaning.yaml` would delete data. Consider a marker-file guard.
4. Spatial cooldown is per grid cell: a crash straddling a cell border can alert twice.
5. `requirements.txt` uses open `>=` ranges (supply-chain risk; `ultralytics` had a malicious release in 2024).
   Pin exact versions with hashes (`pip-compile --generate-hashes`) and run `pip-audit` (needs network).
6. No source control: initialise git; `.gitignore` is included.
