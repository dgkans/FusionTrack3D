# Dataset

**nuScenes v1.0-mini** (10 scenes × ~20 s, keyframes at 2 Hz). Used: `CAM_FRONT` (1600×900) and
`LIDAR_TOP` (32-beam, `.pcd.bin` float32 ×5: x, y, z, intensity, ring) keyframes, `calibrated_sensor`,
`ego_pose`, `sample_annotation` (3D boxes, instance IDs, visibility, LiDAR point counts).

## Get the data (manual: needs your own account)
1. Create a free account at https://www.nuscenes.org/ and accept the nuScenes Terms of Use (non-commercial, CC BY-NC-SA 4.0).
2. Download → *Full dataset (v1.0)* → **Mini** → save `v1.0-mini.tgz` (~4 GB) as `data/v1.0-mini.tgz`.
3. `python scripts/prepare_data.py --tgz data/v1.0-mini.tgz --out data/nuscenes`
   Streams the archive once and keeps only the tables, CAM_FRONT and LIDAR_TOP keyframes.
4. Delete `data/v1.0-mini.tgz` to reclaim the space (nothing else needs it).

Resulting layout:
```
data/nuscenes/
  v1.0-mini/*.json
  samples/CAM_FRONT/*.jpg
  samples/LIDAR_TOP/*.pcd.bin
```

## Split and manifest
- dev = official `mini_train`: scene-0061, -0553, -0655, -0757, -0796, -1077, -1094, -1100
- held-out = official `mini_val`: scene-0103, -0916
- `python -m fusiontrack3d inspect-data --config configs/default.yaml --split all --out results/manifest_summary.json`
  writes the manifest: per-scene keyframes, timestamps, file paths, camera–LiDAR offsets, class counts, excluded frames.

## Restrictions
Raw data, annotations and rendered nuScenes frames (overlays, videos) are not committed or
redistributed. Reproduce visuals locally with the commands in the README.
