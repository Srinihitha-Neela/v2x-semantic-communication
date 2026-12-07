# Semantic V2X Communication with Safety-Priority Allocation
## Phase 2 — Object Detection & Risk Scoring

Pipeline:

`Traffic Video -> YOLO -> ByteTrack -> Trajectory Features -> Interaction Features -> SSM Risk -> Labels -> ML Risk Prediction`

This implementation intentionally uses **camera/image-space safety proxies only**. No LiDAR, radar, metric depth, or fused Phase-1 features are used in Phase 2.

## 1. VS Code setup (Windows)

Open this folder in VS Code, then Terminal -> New Terminal:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For NVIDIA CUDA, install the PyTorch wheel matching your CUDA driver from the official PyTorch selector before installing the rest if needed.

## 2. Configure Nexar data

Edit `config.py`:

```python
DATA_DIR = Path(r"D:\datasets\nexar")
```

Expected:

```text
D:\datasets\nexar\
  train.csv
  train\
    00000.mp4
    00001.mp4
    ...
```

`train.csv`: `id,time_of_event,time_of_alert,target`.

The pipeline selects seed-42 samples and writes `outputs/selected_videos.csv`. Full mode uses up to 250 positives and 250 negatives. `--quick_test` uses 10 + 10.

## 3. Commands

Smoke test:

```bash
python main.py --quick_test --stage all
```

Full run:

```bash
python main.py --stage all
```

Individual stages:

```bash
python main.py --stage detect
python main.py --stage track
python main.py --stage features
python main.py --stage ssm
python main.py --stage labels
python main.py --stage train
python main.py --stage evaluate
python main.py --stage visualize
```

Use `--force` to overwrite cached stage files.

## 4. Windows and timestamps

Positive windows are `[max(0,event-6s), event+1s]` by default. Negative videos use a deterministic random window of equal nominal duration. Frames are sampled at 10 FPS while preserving each sampled frame's **video-relative timestamp**.

## 5. SSM formulas

All primary SSMs are image-space proxies and must not be interpreted as calibrated physical safety measurements.

### Image-space TTC proxy

Under the approximation that apparent object height `h` is inversely proportional to depth:

`TTC_h = h / (dh/dt) = 1 / (d ln(h)/dt)`

It is finite only when `dh/dt > 0` (object is expanding/approaching). Otherwise it is infinity. Finite values are clipped for feature stability.

### Optional ground-plane approximation

When a camera is calibrated and the road is approximately planar:

`Z = f * H_cam / (y_bottom - y_horizon)`

where `f` is focal length in pixels, `H_cam` camera height, and `y_horizon` horizon row. Then:

`closing_speed = -dZ/dt`

`TTC_Z = Z / closing_speed`, for positive closing speed.

`DRAC_like = closing_speed^2 / (2 Z)`

This option is **disabled by default** because uncalibrated Nexar clips should not be assigned fabricated metric depth.

### Headway proxy

`headway_proxy = normalized_proxy_distance / max(relative_closing_rate, epsilon)`.

### PET-like crossing proxy

For converging object pairs, the implementation uses normalized nearest separation divided by normalized relative speed as a camera-space time-to-crossing proxy. Non-converging pairs are infinity. This is PET-like, not a calibrated traffic-engineering PET.

### Priority score

Each term is normalized to `[0,1]`, then:

`Priority = 100 * clip(w_ttc*TTCrisk + w_dist*DistanceRisk + w_lane*LaneRisk + w_exp*ExpansionRisk + w_vru*VRU, 0, 1)`

Default risk levels from image TTC:
- CRITICAL: `< 1.5 s`
- HIGH: `< 3 s`
- MEDIUM: `< 5 s`
- LOW: otherwise / not approaching

Thresholds and weights are in `config.py`.

## 6. Future-risk label and leakage control

For object track `i` at frame `t`, `future_risk=1` if that same track reaches HIGH or CRITICAL in `(t, t+H]`, default H=2 s.

The object classifier excludes SSM-derived fields used to define risk, including TTC, risk level, priority score, threshold flags, ground TTC, headway/PET proxies, and DRAC. It learns from trajectory, geometry, ego-motion and interaction features available at/past the current frame.

Cross-validation uses `StratifiedGroupKFold` grouped by `video_id`; a held-out set also contains entire videos only.

## 7. `risk_objects.parquet` schema — Phase 3 interface

One row = one tracked object in one sampled frame.

Identity/time: `video_id, frame_idx, timestamp, track_id, class_name, confidence`

Box: `x1,y1,x2,y2`, smoothed centroid/bottom/size fields.

Trajectory: `vx,vy,speed,acceleration,heading,scale_rate_h,scale_rate_area,lateral_offset_norm,in_ego_lane,track_age_sec,motion_consistency,jerk,cam_vx,cam_vy,ego_vx,ego_vy,ego_speed`

Interaction: `proxy_distance,relative_closing_rate,ego_lane_overlap,nearest_neighbor_dist,neighbors_radius,crowding_density,nearest_iou,nearest_relative_velocity,nearest_closing_rate,converging_trajectory,scene_object_count,scene_vru_count,scene_max_expansion,scene_min_proxy_distance`

SSM/risk: `ttc_image,ground_Z_m,ttc_ground,drac_like,time_headway_proxy,pet_like_proxy,priority_score,risk_level,high_risk,future_risk`

Phase 3 should normally select/transmit compact object semantics such as identity/class, box/position cue, motion cue, priority score and risk level—not raw frames.

## 8. Outputs

`selected_videos.csv`, cached detection/track parquet files, `features.csv`, `video_features.csv`, `risk_labels.csv`, `risk_objects.parquet`, `video_ssm_summary.csv`, `metrics.json`, `metrics.csv`, trained `.joblib` models, ROC/PR curves, confusion matrices, feature-importance plot, TTC/priority histograms, and annotated demo MP4s.

## 9. Important limitations

Bounding-box expansion can be caused by ego motion, camera pitch, detector jitter, truncation and object pose—not only collision approach. Sparse optical flow provides a global camera-motion cue but does not turn image coordinates into metric motion. Track IDs can switch under occlusion. The optional ground-plane equations require calibration. Treat the SSM outputs as **surrogate ranking signals** for semantic prioritization, not as production collision-avoidance measurements.

## 10. Common errors and fixes

**`cv2.VideoWriter` produces an empty file / codec error**  
Install FFmpeg and use an OpenCV build with FFmpeg support. The code tries `mp4v` then `avc1`. On Windows, `mp4v` is usually the easiest. You can also write AVI/MJPG temporarily and transcode with FFmpeg.

**CUDA out of memory**  
Use `YOLO_MODEL="yolov8n.pt"`, reduce `YOLO_IMGSZ` to 512/416, close other GPU programs, or set `DEVICE="cpu"`. This pipeline processes one sampled frame at a time, so it is intentionally memory-conservative.

**ByteTrack / supervision API error**  
This project pins `supervision==0.22.0`. Recreate the venv and reinstall requirements. Do not mix an old globally installed `supervision` with the venv.

**`ModuleNotFoundError: pyarrow`**  
Run `pip install pyarrow`; parquet caching depends on it.

**YOLO weights cannot download**  
The first Ultralytics run downloads `yolov8n.pt`. On an offline machine, download the weight once elsewhere and set `YOLO_MODEL` to its local path.

**No detections / very few tracks**  
Check that the selected video window contains road objects. Lower `YOLO_CONF` cautiously (for example 0.15), use `yolov8s.pt`, and inspect the annotated videos.

**Optical flow unstable**  
Dashcam blur, night scenes and textureless roads can reduce LK features. Increase `OPTICAL_FLOW_MAX_CORNERS`, lower `OPTICAL_FLOW_QUALITY`, or use a stronger global-motion estimator later.

**XGBoost install fails**  
The pipeline still runs Logistic Regression and Random Forest if `xgboost` cannot import. On supported Python versions, upgrade pip and install a current xgboost wheel.

**CSV IDs lose leading zeros**  
The loader always converts IDs to five-digit strings for filenames and outputs.

**Quick test reused the 500-video selection**  
`--quick_test` takes the first 10 positives and 10 negatives from the deterministic selected list if it already exists. Delete `outputs/selected_videos.csv` or use `--force` only if you intentionally want to regenerate selection.
