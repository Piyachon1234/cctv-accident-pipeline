# How Multi-Accident Detection Works

This guide explains how the pipeline detects, classifies, confirms, and alerts **multiple simultaneous accidents** within the same CCTV frame or camera feed—such as a multi-lane highway pile-up or two independent collisions happening at different spots in a junction at the same time.

---

## 1. Why Single-Accident Pipelines Fail on Multi-Accident Scenes

A standard single-accident detector breaks down in four places when two or more crashes occur at once:

| Pipeline Stage | Standard Single-Accident Design | Why It Fails on Multiple Crashes | V4 Multi-Accident Architecture |
| :--- | :--- | :--- | :--- |
| **Stage 1 Detection** | Single-scale `640px` inference + aggressive merging | Distant/small secondary crashes disappear; nearby crashes merge into one box | Multi-scale **`640 + 1280` WBF** with **`IoU < 0.45` & `IoMin < 0.72`** separation |
| **Candidate Proposal** | Pick top overlap pair (`infer_overlap_impact_box`) + low `0.40` dedup IoU | Secondary disjoint vehicle collisions in other lanes are discarded | **Connected-component DFS** (`infer_overlap_impact_boxes`) + `0.60` rule dedup |
| **Stage 2 Classification** | Assign one global accident label per frame; majority class dominates | Two different crash types in one view cannot both be represented; minority types suppressed | **Per-candidate `+20%` crop** classified independently via **5-member Ensemble + Prior Log-Offsets** |
| **Confirmation & Alerts** | Buffer keyed by `(camera_id, type)`; global suppression | Same-type crashes overwrite one window; cross-zone alerts are blocked | Both confirmation buffer & `30s` cooldown keyed by **`(camera_id, type, gx, gy)`** on a `4×4` grid |

---

## 2. End-to-End Multi-Accident Architecture

```mermaid
flowchart TD
    F["CCTV Video Frame or Image"] --> K["KFEAVI Dynamic Motion Filter & Static ROI Mask"]
    K --> S1["Multi-Scale Stage 1 YOLOv26m (640 + 1280, LHT 0-Flip)"]
    S1 --> WBF["Class-Aware WBF (Impact IoU >= 0.45 OR IoMin >= 0.72; Vehicles IoU >= 0.55)"]
    WBF --> BT["ByteTrack Tracker + Light State Smoother"]
    BT --> C1["4 PDF Spatiotemporal Rules (All Matching Tracks & Pairs)"]
    WBF --> C2["Standalone Impact Boxes (Uncovered IoU > 0.60)"]
    WBF --> C3["Connected-Component Overlap Clusters (DFS over Vehicle IoU Graph)"]
    C1 --> CAND["Candidate Impact Regions (List of CandidateEvent)"]
    C2 --> CAND
    C3 --> CAND
    CAND --> CROP["Extract Independent +20% Padded Crop per Candidate (>= 32x32 px)"]
    CROP --> S2["Stage2EnsembleVerifier (5 Calibrated Models + Prior Log-Offsets)"]
    S2 --> DEDUP["Verify Threshold & Dedup Final Impacts (IoU < 0.42 & IoMin < 0.65)"]
    DEDUP --> CONF["TemporalConfirmationBuffer Keyed by (camera_id, type, gx, gy) M-of-N"]
    CONF --> ALERT["AlertDispatcher Cooldown per (camera_id, type, gx, gy) + Annotated JPEG (#1, #2, #3)"]
```

---

## 3. Step-by-Step Breakdown

### Stage 1A — Multi-Scale Detection & Class-Aware WBF with IoMin Deduplication
- **Code**: `weighted_box_fusion_detections` and `Stage1Detector` in [pipeline.py](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/src/inference/pipeline.py#L163-L333)
- **How it works**:
  1. Stage 1 `YOLOv26m` detects 6 classes (`0: car`, `1: motorcycle`, `2: heavy_vehicle`, `3: traffic_light_red`, `4: traffic_light_green`, `5: accident_impact`) at **two resolutions**: `640px` (foreground/large collisions) and `1280px` (distant/small secondary crashes and motorcycles).
  2. Cross-scale boxes of the same class are grouped into clusters and fused using confidence-weighted coordinate averaging:
     $$b_{\text{fused}} = \frac{\sum_{i} c_i \, b_i}{\sum_{i} c_i}, \qquad c_{\text{fused}} = \min\!\left(0.99,\; \max_i(c_i) \cdot \left(1 + 0.05 \cdot (S_{\text{distinct}} - 1)\right)\right)$$
     where \(S_{\text{distinct}}\) is the number of detection scales (`640`, `1280`) that agreed on that crash.
  3. **Dual Merge Criterion for `accident_impact` (`class_id = 5`)**: Two impact detections merge if and only if:
     $$\text{IoU}(A, B) \ge 0.45 \quad \text{OR} \quad \text{IoMin}(A, B) = \frac{\text{Area}(A \cap B)}{\min(\text{Area}(A), \text{Area}(B))} \ge 0.72$$
     - `IoU >= 0.45` merges multi-scale jitter of the same wreck.
     - `IoMin >= 0.72` collapses **nested** sub-boxes (e.g., a tight bumper box inside a full two-car wreck box) without merging two **adjacent** simultaneous crashes in neighboring lanes (`IoU < 0.45` and `IoMin < 0.72`). Regular classes use `iou_thr = 0.55`.

### Stage 1B — Parallel Candidate Proposals & Connected-Component Clustering
- **Code**: `AccidentRuleEvaluator.evaluate_all` in [roi_rules.py](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/src/inference/roi_rules.py#L477-L561); `infer_overlap_impact_boxes` in [auto_labeler.py](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/src/cleaning/auto_labeler.py#L89-L162)
- **How it works**:
  1. **All 4 Spatiotemporal Rules Run Across All Pairs/Tracks**:
     - `1_rear_end`: same-direction vehicle pairs (`angle_diff < 25°`, `IoU > 0.15`, normalized velocity drop `>= 55%`, with pre-impact speed `>= 0.08` congestion guard).
     - `2_curve_runoff`: vehicles exiting `Curve_Boundary_Zone` or undergoing aspect-ratio rollover/fall jumps (`>= 1.60x`, or motorcycle horizontal tip `baseline <= 0.95 -> curr >= 1.35`).
     - `3_left_turn_merge`: `accident_impact` boxes or overlapping pairs (`IoU > 0.10`) intersecting `Left_Turn_Merge_Zone`.
     - `4_red_light_crash`: `accident_impact` or crossing vehicle pairs (`65°–115°`) inside `Intersection_Conflict_Zone` under a smoothed red signal.
  2. **Standalone `accident_impact` Preservation**: `evaluate_all` keeps any Stage 1 impact detection not already covered by a rule box above **`IoU > 0.60`** (raised from `0.40` so adjacent simultaneous pile-up impacts stay separate candidates).
  3. **Connected-Component Vehicle Overlap Graph**: `infer_overlap_impact_boxes` builds an undirected graph connecting detected vehicles with `IoU >= min_iou` (`0.12` in auto-labeling, `0.22` in static-frame V4 rescue), runs **DFS** to isolate disjoint connected components (`len(comp) >= 2`), and emits one union bounding box per disjoint collision cluster (up to `max_clusters`), ranked by peak pairwise IoU.

### Stage 2 — Independent Per-Candidate `+20%` Crop & Multi-Architecture Ensemble
- **Code**: `Stage2EnsembleVerifier` & `AccidentDetectionPipeline.process_frame` in [pipeline.py](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/src/inference/pipeline.py#L112-L161,L480-L515); tuned config in [ensemble_config.json](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/logs/stage2_classifiers_v4/ensemble_config.json)
- **How it works**:
  1. Rather than predicting one class for the whole frame, **every candidate box** receives its own **`+20%` padded context crop** (`compute_padded_bbox`, clamped to frame bounds, `>= 32x32` px) preserving Thailand Left-Hand Traffic orientation (`fliplr=0.0`).
  2. `Stage2EnsembleVerifier` fuses temperature-scaled probabilities from **5 checkpoints spanning all 3 architectures** (`v4_shufflenet`: `0.3252`, `v3_shufflenet`: `0.2409`, `v3_effnet`: `0.2159`, `v4_effnet`: `0.1190`, `v4_nasnet`: `0.0990`, fit by NLL minimization strictly on `val`) and applies validation-tuned class-prior log-offsets \(\delta = [0.0, +0.20, +0.05, -0.25, +0.25]\):
     $$P_{\text{adj}}(c) = \text{softmax}\!\left(\log \left(\sum_{m=1}^{5} w_m \, P_m(c)\right) + \delta_c\right)$$
  3. Each confirmed candidate above `tau` is recorded independently in `accident_instances` (allowing different simultaneous crash types in the same frame), followed by cross-candidate deduplication (`IoU < 0.42` and `IoMin < 0.65`) in [eval_multi_accident_v4.py](file:///Users/petch-m4/.gemini/antigravity/brain/471d78ae-d2e9-40cb-88aa-4e6352fb66e9/scratch/eval_multi_accident_v4.py).

### Stage 3 — Independent Per-Spatial-Cell M-of-N Temporal Confirmation
- **Code**: `TemporalConfirmationBuffer` in [pipeline.py](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/src/inference/pipeline.py#L336-L359,L537-L566)
- **How it works**:
  - Confirmation windows (`confirm_hits=2`, `confirm_window=3` by default) are keyed by the 4-tuple `(camera_id, accident_type, gx, gy)`, where `(gx, gy)` is computed on a `4×4` spatial grid (`spatial_grid_size=4`).
  - Two simultaneous crashes—even of the *same* class `1_rear_end`—in different lanes or quadrants accumulate hits in separate sliding buffers. Previously active keys that did not fire in the current frame advance cleanly with `record_and_check(..., hit=False)` without disturbing other active zones.

### Stage 4 — Spatial-Grid Debounced Alert Dispatch
- **Code**: `AlertDispatcher` in [alert_dispatcher.py](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/src/inference/alert_dispatcher.py#L59-L133)
- **How it works**:
  - `_last_alert_ts` uses the same 4-tuple key `(camera_id, accident_type, gx, gy)` with `cooldown_seconds=30.0`.
  - Repeat detections from Crash `#1`'s grid cell are debounced for `30s`, while Crash `#2` in another grid cell (or different class in the same cell) dispatches its own independent JSONL alert, annotated JPEG snapshot, pre-impact ring-buffer MP4 clip, and webhook payload immediately.

### Stage 5 — Numbered Multi-Accident Visualization & Output Schema
- **Code**: `render_annotated_detection_frame` in [export_detection_jpegs.py](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/src/evaluation/export_detection_jpegs.py#L145-L258); return payload in [pipeline.py](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/src/inference/pipeline.py#L568-L581)
- **How it works**:
  - `process_frame(...)` returns `num_accidents_detected`, `detected_accident_types`, `accident_instances` (list of per-crash dicts with `instance_id`, `accident_type`, `confidence`, `bbox_xyxy`, `probs`), and `alerts`.
  - When `len(confirmed_accidents) >= 2`, `render_annotated_detection_frame(...)` labels each impact box `#1 ACCIDENT: ...`, `#2 ACCIDENT: ...`, `#3 ACCIDENT: ...`, attaches `Involved: ...` vehicle types below each crash box, and summarizes all crashes in the top status banner (e.g., `2 ACCIDENTS DETECTED | #1 ...; #2 ...`).

---

## 4. Worked Example: Two Simultaneous Crashes in One Frame

This exact scenario is regression-tested in [`test_multi_accident_wbf_ensemble_and_simultaneous_instances`](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/tests/test_inference.py#L285-L332):

1. **Frame Input (`640×480`)**: Contains two separate collisions plus a red traffic light (`traffic_light_red` at `(420, 20, 460, 70)`):
   - **Crash `#1`** at `(40, 350, 150, 430)` inside `Left_Turn_Merge_Zone` → mapped to `4×4` spatial cell `(gx=0, gy=3)`.
   - **Crash `#2`** at `(410, 190, 520, 290)` inside `Intersection_Conflict_Zone` → mapped to `4×4` spatial cell `(gx=2, gy=2)`.
2. **Stage 1 + WBF + Rules**: Both boxes have `0.0` overlap (`IoU=0.0`, `IoMin=0.0`), so WBF and `evaluate_all` preserve both as independent `CandidateEvent` objects.
3. **Stage 2 Independent Crops**:
   - Left `+20%` crop verifies as `3_left_turn_merge` (`0.90`).
   - Right `+20%` crop verifies under the red light as `4_red_light_crash` (`0.90`).
4. **Temporal Confirmation (`confirm_hits=2`, `confirm_window=3`)**:
   - **Frame 1 (`t=0.0s`)**: Both cells record hit `1/2` → `num_accidents_detected == 2`, `alerts == 0`.
   - **Frame 2 (`t=0.2s`)**: Both cells reach hit `2/2` → `num_accidents_detected == 2`, `detected_accident_types == ["3_left_turn_merge", "4_red_light_crash"]`, **`alerts == 2`** emitted in the same step.

---

## 5. Verified Before-vs-After Impact & Visual Proof

| Evaluation Suite | V3 Baseline | V4 Multi-Accident Pipeline | Gain |
| :--- | :---: | :---: | :---: |
| **49 Held-Out Multi-Accident Frames (`109` GT)** — Verified Recall (`IoU >= 0.30`) | `46.79%` (`51/109`) | **`65.14%`** (`71/109`) | **`+18.35 pp`** |
| **49 Held-Out Multi-Accident Frames** — Verified F1 (`IoU >= 0.30`) | `0.6182` | **`0.6762`** | **`+0.0580`** |
| **49 Held-Out Multi-Accident Frames** — Frames with `>=2` True-Positive Crashes | `22.45%` (`11/49`) | **`57.14%`** (`28/49`) | **`2.55x`** |
| **2,162 Stage 2 Held-Out Crops** — Accuracy / Macro-F1 / Normal FAR | `0.8867` / `0.5918` / `0.0262` | **`0.9010` / `0.6012` / `0.0062`** | **`FAR 4.2x lower`** |
| **1,436 Full E2E Test Frames** — AUROC / F1@0.50 / Peak F1 | `0.9407` / `0.8930` / `0.9320` | **`0.9805` / `0.9576` / `0.9611`** | **`+0.0646 F1@0.5`** |
| **Official PDF `ACCIDENT Benchmark (2026)` (`20` Real Clips)** | `7/20` (`35%`) | **`13/20` (`65%`, `7` multi-crash)** | **`+30 pp`** |
| **Official PDF `TUMTraf-A (2025)` Overhead Highway** | — | **`36.38` veh/frame, `0` false alerts** | **`0.0%` FAR** |

- Side-by-side comparison JPEG: [compare_v3_vs_v4_hf_cctv_accidents_00071.jpg](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/logs/multi_accident_jpegs/heldout_multi_accident_samples/compare_v3_vs_v4_hf_cctv_accidents_00071.jpg)
- Multi-accident held-out grid: [summary_multi_accident_grid.jpg](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/logs/multi_accident_jpegs/summary_multi_accident_grid.jpg)
- Official PDF benchmark grid: [summary_pdf_datasets_grid.jpg](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/logs/multi_accident_jpegs/summary_pdf_datasets_grid.jpg)
- 4-panel improvement dashboard: [multi_accident_improvement_dashboard.jpg](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/logs/multi_accident_jpegs/multi_accident_improvement_dashboard.jpg)
- Full benchmark JSON: [multi_accident_eval.json](file:///Users/petch-m4/Desktop/Master%20IS/cctv-accident-pipeline/logs/multi_accident_eval.json)
