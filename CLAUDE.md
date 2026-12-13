# FusionTrack3D — working rules

- Offline camera-LiDAR late fusion + 3D MOT on nuScenes v1.0-mini. Python 3.13 venv at `.venv` (symlink to `.venv.nosync`).
- Never commit `data/`, `models/`, `artifacts/`, weights, or derived nuScenes images. Keep disk usage small.
- Ground truth is read only in `src/fusiontrack3d/evaluation.py`. Never feed it to detection/fusion/tracking.
- Held-out = `mini_val` (scene-0103, scene-0916). Tune only on `--split dev`. Never write metrics that did not come from a run.
- Synthetic fixture = tests/smoke demo only; never report its numbers as real performance.

## Commands
```
.venv/bin/python -m pytest -q
.venv/bin/python -m fusiontrack3d run --config configs/synthetic.yaml --evaluate
.venv/bin/python -m fusiontrack3d inspect-data --config configs/default.yaml --overlay artifacts/overlays
.venv/bin/python -m fusiontrack3d run --config configs/default.yaml --evaluate
.venv/bin/python -m fusiontrack3d benchmark --config configs/default.yaml
.venv/bin/python -m fusiontrack3d robustness --config configs/evaluation.yaml
.venv/bin/python -m fusiontrack3d report --metrics <run>/metrics.json --robustness <dir>/robustness.json --benchmark <dir>/benchmark.json
```
If `import fusiontrack3d` fails: `chflags nohidden .venv/lib/python3.13/site-packages/*.pth` (macOS hidden-flag pitfall).

## Resuming
Read `PROGRESS.md` (milestone status, last commands, next task) and `DECISIONS.md` first.
