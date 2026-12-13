# Evaluation protocol (frozen in `configs/evaluation.yaml`)

All metrics are **custom subset metrics on nuScenes v1.0-mini CAM_FRONT keyframes**. They are not
official nuScenes detection/tracking benchmark numbers (those need 3D boxes, all cameras and the
official devkit protocol).

**Split.** Held-out = official `mini_val` (scene-0103, scene-0916). Dev = `mini_train` (8 scenes).
Parameters were set on the synthetic fixture and the dev split, not on held-out.

**Classes.** car ← vehicle.car; truck ← vehicle.truck; bus ← vehicle.bus.{rigid,bendy};
pedestrian ← human.pedestrian.{adult, child, construction_worker, police_officer}. COCO→dataset:
person→pedestrian, car→car, truck→truck, bus→bus. Bicycles, motorcycles, trailers, construction and
emergency vehicles, strollers and wheelchairs form an **ignore** set (predictions on them are neither TP nor FP).

**GT eligibility.** Projected 2D box exists in CAM_FRONT, BEV range ≤ 50 m, visibility bin ≥ 2
(≥ 40 % visible), ≥ 1 LiDAR point. Non-eligible annotated objects join the ignore set.

**2D GT boxes.** The rectangle around the projected 3D box corners, clipped to the image. It is
larger than a tight box, especially for close or rotated objects, so IoU-based numbers are pessimistic.

**Detection.** Class-aware greedy matching by confidence at IoU ≥ 0.5; AP@0.5 with all-point
interpolation over detections with score ≥ 0.10; precision/recall at the 0.35 operating point.

**Fusion.** Detections (score ≥ 0.35) matched to eligible GT at IoU ≥ 0.5. Error = distance from the
estimate to the GT 3D box **center** in the LiDAR-time ego frame (BEV and 3D), and signed range error.
Coverage = matched detections with a valid 3D estimate / matched detections. Naive and robust are
compared on the same detections; "common subset" restricts to detections where both produced an estimate.
`robust_surface` (no center prior) is reported as an ablation.

**Tracking.** CLEAR-MOT (MOTA, IDSW, FP, FN, fragmentation, MT/ML) and IDF1, implemented in
`evaluation.py` and unit-tested on hand-computed examples. Predictions: confirmed tracks updated
this frame. Two spaces:
- **2D** (IoU ≥ 0.5, same class): both trackers, using the box associated in that frame → fair comparison.
- **BEV** (center distance ≤ 2 m, same class): fused tracker only (the camera-only tracker has no 3D).
- **Velocity**: world-frame BEV speed error of matched confirmed tracks with ≥ 3 updates, against
  the GT finite-difference velocity; a zero-velocity baseline is reported alongside.

**Robustness.** Same frames, seeded software perturbations: 50 % point dropout, 0.10 m Gaussian
point noise, LiDAR missing in 30 % of frames, 30 % detections dropped, 1° camera yaw
miscalibration, 0.10 m camera translation error, 50 ms camera timestamp error (pose interpolated).
These are not real weather or hardware failures.

**Latency.** Preloaded frames (disk I/O excluded), one-time model load excluded, warm-up then
repeated runs, `time.perf_counter`, MPS synchronized; p50/p95 per stage; peak RSS from `getrusage`.
