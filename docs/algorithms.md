# Algorithms

## Coordinate frames and transforms
`T_a_from_b` maps points in frame b into frame a (`p_a = T_a_from_b · p_b`), composed right-to-left.
nuScenes quaternions are `(w, x, y, z)`. Frames: LiDAR sensor, ego (x forward, y left, z up, origin
on the ground under the rear axle), world/global, camera optical (x right, y down, z forward).

Camera and LiDAR keyframes are captured at different times (the offset is measured per frame and
written to the manifest; frames with |offset| > 0.1 s are excluded). LiDAR points are moved into the
camera through the world frame so ego motion between the two timestamps is compensated:

```
T_cam←ego(t_lidar) = inv(T_ego←cam) · inv(T_world←ego(t_cam)) · T_world←ego(t_lidar)
```
No intra-scan deskewing is done (the 20 Hz sweep is treated as instantaneous).

## Point-cloud filtering (ego frame)
1. ROI crop (x −5…80 m, y ±40 m, z −1…4 m). 2. Optional voxel downsampling (off by default).
3. RANSAC ground plane among points below 1 m, normal within 10° of +z, 0.2 m inlier band,
least-squares refinement. Low obstacles > 0.2 m above the plane survive (tested).

## Camera-LiDAR late fusion
For each detection with score ≥ 0.35:
1. **Frustum**: points that project inside the box shrunk by 10 % (reduces background bleeding at edges).
2. **Occlusion order**: detections are handled near→far by 2D box bottom edge. A processed detection
   claims all points inside its full box whose depth falls in its foreground depth span ±0.5 m, so
   occluder points cannot leak into the box of an object behind it and no point is used twice.
3. **Foreground cluster**: sort depths, split at gaps > max(1 m, 5 % of depth); take the nearest
   cluster with ≥ 3 points and ≥ 30 % of the largest cluster (skips thin poles, prefers the object over background).
4. **Outliers**: MAD filter on depth (k = 3, σ floor 0.067 m).
5. **Estimate**: median xyz = visible-surface centroid. The object center is approximated by pushing it
   along the horizontal camera ray by a class-size prior (car 1.0 m, truck/bus 1.5 m, pedestrian 0.15 m).
   This is a prior, not a box regression: there is no 3D box size or yaw estimate.
6. **Uncertainty**: diagonal covariance from MAD spread + 0.3 m floor + 2 % of range, rotated to world.
7. **Failure states**: `no_lidar`, `too_few_points`, `ambiguous_depth` — no 3D position is invented.

**Naive baseline** (same detections, same filtered cloud): median of every point in the shrunk box.

## Tracking
- State `[x y z vx vy vz]` in the world frame; constant velocity; white-noise acceleration
  (σ_xy = 3 m/s², σ_z = 0.3 m/s²); `dt` from LiDAR timestamps; Joseph-form update.
- New tracks: position covariance from the measurement, velocity σ = 6 m/s.
- Gating: same class group (vehicle = car/truck/bus; pedestrian), BEV distance ≤ 5 m and Mahalanobis
  d² ≤ 13.8 (≈ χ²₃ 99.7 %). Hungarian (SciPy `linear_sum_assignment`) on d².
- Lifecycle: tentative → confirmed after 2 hits; tentative dies on first miss; confirmed → lost
  (coasting, reported with `source=predicted`, no box) → deleted after 1.6 s without update; a lost
  track that is re-associated keeps its ID. Tracks and IDs reset at scene boundaries.
- **Camera-only baseline**: Hungarian on 1−IoU (IoU ≥ 0.3), same lifecycle, no motion model.
