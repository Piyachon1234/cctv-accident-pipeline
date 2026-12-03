"""Unified automated test suite covering data, security, provenance, training, inference, alerts, and evaluation."""

from __future__ import annotations

import json
import smtplib
from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.alerts import AlertDispatcher, AlertPayload, EmailAlertNotifier
from src.common import (
    STAGE2_CLASS_NAMES,
    audit_cross_split_visual_leakage,
    build_provenance_registry,
    sanitize_header_value,
    sign_payload,
    validate_camera_id,
    validate_email_address,
    validate_smtp_host,
    validate_webhook_url,
    verify_provenance_registry,
    verify_signature,
)
from src.data import (
    PrivacySanitizer,
    assess_visual_quality,
    check_video_integrity,
    cluster_visually_similar_video_ids,
    crop_with_context,
    deduplicate_images_with_flip_guard,
    leak_free_group_split,
    mine_hard_negative_boxes,
    tag_lighting_condition,
    validate_yolo_label_file,
)
from src.evaluate import compute_metrics, generate_presentation_suite, save_plots
from src.infer import AccidentInferencePipeline, AccidentRuleEvaluator, Detection, SimpleIOUTracker, Stage2Verifier, ZoneManager
from src.models import (
    DualViewTeacherDataset,
    FocalLoss,
    LogitAdjustedLoss,
    ModelEMA,
    TemperatureScaler,
    build_stage2_model,
    build_stage2_transforms,
    set_frozen_batchnorm_eval,
    train_stage1_yolo,
)
from src.train import apply_meta_stacker, build_stacking_features, compute_dml_kd_loss, fit_nested_cv_meta_stacker


def _img(seed: int = 0, sz: Tuple[int, int] = (128, 128)) -> np.ndarray:
    im = np.random.default_rng(seed).integers(30, 220, (sz[0], sz[1], 3), dtype=np.uint8)
    cv2.rectangle(im, (10, 20), (60, 90), (240, 50, 20), -1)
    cv2.circle(im, (95, 45), 18, (20, 230, 90), -1)
    return im


def test_data_cleaning_blur_dedup_clustering_and_split(tmp_path: Path) -> None:
    dark = np.zeros((100, 100, 3), np.uint8)
    assert not assess_visual_quality(dark)[0] and tag_lighting_condition(dark) == "night"
    im = _img(1)
    assert assess_visual_quality(im)[0] and tag_lighting_condition(im) == "day"

    san = PrivacySanitizer()
    blurred, cnt = san.sanitize_frame(im, "thai_live_cctv", [(10, 10, 110, 110)])
    assert cnt >= 1 and not np.array_equal(blurred, im)

    p1, p2, p3 = tmp_path / "a.jpg", tmp_path / "b.jpg", tmp_path / "c.jpg"
    cv2.imwrite(str(p1), im); cv2.imwrite(str(p2), cv2.flip(im, 1)); cv2.imwrite(str(p3), _img(99))
    recs = [
        {"sample_id": "a", "video_id": "v1", "image_path": str(p1), "accident_class": "1_rear_end", "source_dataset": "s"},
        {"sample_id": "b", "video_id": "v2", "image_path": str(p2), "accident_class": "1_rear_end", "source_dataset": "s"},
        {"sample_id": "c", "video_id": "v3", "image_path": str(p3), "accident_class": "0_normal_traffic", "source_dataset": "s"},
    ]
    assert len(deduplicate_images_with_flip_guard(recs)[0]) == 2
    assert cluster_visually_similar_video_ids(recs)["video_ids_merged"] >= 1
    assert recs[0]["video_id"] == recs[1]["video_id"] != recs[2]["video_id"]

    lbl = tmp_path / "s.txt"
    lbl.write_text("0 0.5 0.5 0.4 0.4\n0 0.5 0.5 0.4 0.4\n9 0.5 0.5 0.2 0.2\nbad\n", encoding="utf-8")
    boxes, st = validate_yolo_label_file(lbl, 640, 360, write_back=True)
    assert len(boxes) == 1 and st["removed_duplicates"] == 1 and st["rejected"] == 2
    assert crop_with_context(_img(3, (200, 200)), (40, 40, 120, 120), 0.20)[0] is not None
    assert len(mine_hard_negative_boxes([(10, 10, 60, 60), (45, 45, 95, 95)], 200, 200, 1)) == 1

    split = leak_free_group_split([{"sample_id": f"s{i}", "video_id": f"v{i // 2}", "accident_class": STAGE2_CLASS_NAMES[i % 5], "is_synthetic": i == 0} for i in range(40)])
    assert all(not r["is_synthetic"] for r in split["val"] + split["test"])
    sets = [{r["video_id"] for r in split[s] if not r["is_synthetic"]} for s in ("train", "val", "test")]
    assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])


def test_provenance_and_leakage_audit(tmp_path: Path) -> None:
    bad = tmp_path / "empty.mp4"; bad.write_bytes(b"")
    assert not check_video_integrity(bad)[0]
    for d in ("images/train", "images/val", "images/test"):
        (tmp_path / "s1" / d).mkdir(parents=True)
    im = _img(5)
    cv2.imwrite(str(tmp_path / "s1/images/train/t1.jpg"), im)
    cv2.imwrite(str(tmp_path / "s1/images/test/e1.jpg"), cv2.flip(im, 1))
    assert audit_cross_split_visual_leakage(tmp_path / "s1")["near_dup_test_frames_vs_train_val"] == 1

    cv2.imwrite(str(tmp_path / "s1/images/test/e1.jpg"), _img(42))
    (tmp_path / "cfg").mkdir(); (tmp_path / "cfg/a.yaml").write_text("k: 1\n", encoding="utf-8")
    man = tmp_path / "m.jsonl"; man.write_text('{"sample_id":"t1","video_id":"v1","split":"train"}\n{"sample_id":"e1","video_id":"v2","split":"test"}\n', encoding="utf-8")
    reg = tmp_path / "reg.json"
    build_provenance_registry(man, tmp_path / "s1", tmp_path / "s2", tmp_path / "p.jsonl", tmp_path / "m", tmp_path / "cfg", reg)
    assert verify_provenance_registry(reg)["valid"]
    (tmp_path / "cfg/a.yaml").write_text("k: 2\n", encoding="utf-8")
    assert not verify_provenance_registry(reg)["valid"]


def test_lht_zero_flip_models_dml_and_stacker(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        train_stage1_yolo(fliplr=0.5)
    for nm in ("shufflenet_v2_x2_0", "efficientnet_b7", "nasnetalarge"):
        assert not any(isinstance(op, (transforms.RandomHorizontalFlip, transforms.RandomVerticalFlip)) for op in build_stage2_transforms(nm, True).transforms)

    m = build_stage2_model("shufflenet_v2_x2_0", 5, pretrained=False)
    m.train(); set_frozen_batchnorm_eval(m)
    z = m(torch.randn(4, 3, 224, 224))
    assert z.shape == (4, 5)
    y = torch.tensor([0, 1, 2, 3])
    for cr in (FocalLoss(2.0, 0.05), LogitAdjustedLoss([0.6, 0.1, 0.1, 0.15, 0.05])):
        assert torch.isfinite(cr(z, y)) and torch.isfinite(cr(z, torch.softmax(torch.randn(4, 5), -1)))
    ModelEMA(m).update(m)
    assert 0.15 <= TemperatureScaler().fit(torch.randn(32, 5) * 3.0, torch.randint(0, 5, (32,))) <= 10.0

    samples = []
    for i in range(4):
        p = tmp_path / f"c{i}.jpg"; Image.new("RGB", (64, 64), (i * 40, 80, 120)).save(p); samples.append((str(p), i % 5))
    xa, xb, _, _ = DualViewTeacherDataset(samples, build_stage2_transforms("shufflenet_v2_x2_0", False), build_stage2_transforms("nasnetalarge", False), np.zeros((4, 5), np.float32))[1]
    assert xa.shape == xb.shape == (3, 224, 224) and float(xb.min()) >= -1.05 and float(xb.max()) <= 1.05

    za, zb, zt = torch.randn(8, 5, requires_grad=True), torch.randn(8, 5, requires_grad=True), torch.randn(8, 5, requires_grad=True)
    compute_dml_kd_loss(za, torch.randint(0, 5, (8,)), FocalLoss(), zb, zt).backward()
    assert za.grad is not None and zb.grad is None and zt.grad is None

    rng = np.random.default_rng(7); n = 240
    yt = rng.choice(5, n, p=[0.55, 0.08, 0.09, 0.23, 0.05]); grps = [f"v{i // 3}" for i in range(n)]
    raw = {k: rng.normal(0, 0.7, (n, 5)) + np.eye(5)[yt] * s for k, s in (("shuf", 1.8), ("nas", 1.6), ("eff", 1.7))}
    assert build_stacking_features([np.full((n, 5), 0.2)] * 3, list(raw.values())).shape == (n, 51)
    pr = apply_meta_stacker(fit_nested_cv_meta_stacker(raw, yt, grps, 0.05, 42), raw)
    assert pr.shape == (n, 5) and np.allclose(pr.sum(1), 1.0, atol=1e-5) and float(np.mean(pr.argmax(1) == yt)) >= 0.85


def test_security_inference_roi_and_email_alerts(tmp_path: Path) -> None:
    for fn, arg in ((validate_camera_id, "../etc"), (validate_webhook_url, "http://x.com"), (validate_webhook_url, "https://169.254.169.254/m"), (validate_smtp_host, "127.0.0.1"), (validate_email_address, "a@b.com\r\nBcc:x@y.com")):
        with pytest.raises(ValueError):
            fn(arg)
    assert "\n" not in sanitize_header_value("ok\r\nBcc:x")
    sig = sign_payload("s", "1700000000", b"{}")
    assert verify_signature("s", "1700000000", b"{}", sig, now=1700000010.0) and not verify_signature("s", "1700000000", b"{}", sig, now=1700000999.0)

    zp = tmp_path / "zones.json"
    zp.write_text(json.dumps({"cameras": {"c1": {"Road_Boundary_Zone": [[0, 0], [300, 0], [300, 300], [0, 300]], "Left_Turn_Merge_Zone": [[50, 50], [200, 50], [200, 200], [50, 200]], "Intersection_Conflict_Zone": [[100, 100], [250, 100], [250, 250], [100, 250]]}}}), encoding="utf-8")
    dets = [Detection((80, 80, 160, 160), 0.9, 0), Detection((110, 110, 190, 190), 0.9, 0), Detection((10, 10, 30, 40), 0.95, 3)]
    ctypes = {c.candidate_type for c in AccidentRuleEvaluator(ZoneManager(zp)).evaluate_all(SimpleIOUTracker().update(dets, 0.0), dets, 0.0, "c1")}
    assert "3_left_turn_merge" in ctypes and "4_red_light_crash" in ctypes

    sent: List[Tuple[str, List[str], Any]] = []

    class _SMTP:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail
        def __enter__(self) -> "_SMTP": return self
        def __exit__(self, *a: Any) -> None: return None
        def send_message(self, msg: Any, from_addr: str = "", to_addrs: Any = None) -> None:
            if self.fail:
                raise smtplib.SMTPException("fail")
            sent.append((from_addr, list(to_addrs or []), msg))

    em = EmailAlertNotifier("127.0.0.1", "ops@example.com", "bot@example.com", allow_private_smtp=True, dead_letter_path=tmp_path / "edl.jsonl", smtp_factory=lambda *a, **kw: _SMTP())
    disp = AlertDispatcher(tmp_path / "a.jsonl", tmp_path / "snaps", tmp_path / "dl.jsonl", cooldown_seconds=10.0, notifiers=[em])
    s1 = type("_S1", (), {"detect": lambda self, f: [Detection((50, 50, 180, 180), 0.92, 5)]})()
    s2 = Stage2Verifier(custom_predictor=lambda c: {"0_normal_traffic": 0.03, "1_rear_end": 0.02, "2_curve_runoff": 0.02, "3_left_turn_merge": 0.90, "4_red_light_crash": 0.03})
    pipe = AccidentInferencePipeline(s1, s2, zp, disp, conf_thresh=0.55)
    fr = _img(0, (240, 320))
    assert len(pipe.process_frame(fr, 0.0, "c1")["alerts"]) == 1 and len(pipe.process_frame(fr, 1.0, "c1")["alerts"]) == 0
    assert len(sent) == 1 and any(p.get_content_type() == "image/jpeg" for p in sent[0][2].iter_attachments())

    fail_em = EmailAlertNotifier("127.0.0.1", "ops@example.com", allow_private_smtp=True, max_retries=1, dead_letter_path=tmp_path / "fail.jsonl", smtp_factory=lambda *a, **kw: _SMTP(True))
    assert not fail_em.send(AlertPayload("c1", "1_rear_end", 0.9, (0, 0, 50, 50)).to_dict()) and (tmp_path / "fail.jsonl").exists()


def test_evaluation_and_presentation_deck(tmp_path: Path) -> None:
    y = np.array([0, 0, 0, 1, 2, 3, 4])
    pr = np.eye(5)[y] * 0.9 + 0.02; pr /= pr.sum(1, keepdims=True)
    m = compute_metrics(y, pr)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0 and m["roc_auc_accident"] == 1.0 and m["false_alarm_rate_normal"] == 0.0
    assert all(Path(p).exists() for p in save_plots(y, pr, m, tmp_path).values())
    ep, npz_p = tmp_path / "eval.json", tmp_path / "preds.npz"
    np.savez_compressed(npz_p, y_true=y, probs_meta_stacker_ensemble=pr)
    ep.write_text(json.dumps({"stage1_test": {"precision": 0.7, "recall": 0.7, "f1": 0.7, "map50": 0.75, "map50_95": 0.55}, "visual_leakage_audit": {"exact_sha256_cross_split_duplicates": 0, "near_dup_test_frames_vs_train_val": 0, "near_identical_corr92_count": 0}, "stage2_test": {"meta_stacker_ensemble": {"full_test": m}}}), encoding="utf-8")
    res = generate_presentation_suite(ep, tmp_path / "none.json", npz_p, tmp_path / "no.csv", tmp_path / "deck")
    assert Path(res["html"]).exists() and len(res["figures"]) == 5
