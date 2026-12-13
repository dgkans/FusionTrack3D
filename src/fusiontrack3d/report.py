"""Turn measured metrics into small shareable charts and a markdown results table."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _fmt(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def fusion_chart(metrics: dict, path: Path) -> None:
    names = [n for n in ("naive_center", "robust_surface", "robust_center") if n in metrics["fusion"]]
    bins = ["0-20m", "20-35m", "35-50m"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [metrics["fusion"][n]["bev_error_by_range_m"].get(b, {}).get("median") for b in bins]
        ax.bar([j + i * w for j in range(len(bins))], [v or 0 for v in vals], w, label=n)
    ax.set_xticks([j + w * (len(names) - 1) / 2 for j in range(len(bins))], bins)
    ax.set_ylabel("median BEV center error [m]")
    ax.set_title("Fusion error vs GT box center by range")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def robustness_chart(rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    names = [r["scenario"] for r in rows]
    axes[0].barh(names, [r["fusion_coverage"] or 0 for r in rows], color="#4C78A8")
    axes[0].set_xlabel("3D coverage of matched detections")
    axes[1].barh(names, [r["mota_bev"] or 0 for r in rows], color="#F58518")
    axes[1].set_xlabel("BEV MOTA (custom)")
    for ax in axes:
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def latency_chart(bench: dict, path: Path) -> None:
    av = {b: r for b, r in bench["backends"].items() if r.get("available")}
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    names = list(av)
    ax.barh(names, [av[b]["inference"]["p50_ms"] for b in names], label="inference p50", color="#4C78A8")
    ax.barh(names, [av[b]["preprocess"]["p50_ms"] + av[b]["postprocess"]["p50_ms"] for b in names],
            left=[av[b]["inference"]["p50_ms"] for b in names], label="pre+post p50", color="#9ECAE9")
    ax.set_xlabel("ms per frame (detector only)")
    ax.legend(frameon=False, fontsize=8)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_results(out: Path, metrics: dict | None, robustness: list[dict] | None, bench: dict | None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Measured results", ""]
    if metrics:
        md += [f"**{metrics['label']}** — sequences {', '.join(metrics['sequences'])}, {metrics['num_frames']} keyframes, "
               f"detector backend `{metrics['backend']}`.", "", "## Detection (CAM_FRONT, projected-3D-box GT, IoU 0.5)", "",
               "| class | GT | detections | AP@0.5 | precision@op | recall@op |", "|---|---|---|---|---|---|"]
        for c, v in metrics["detection"]["per_class"].items():
            p = next(k for k in v if k.startswith("precision@"))
            r = next(k for k in v if k.startswith("recall@"))
            md.append(f"| {c} | {v['num_gt']} | {v['num_det']} | {_fmt(v['ap50'])} | {_fmt(v[p])} | {_fmt(v[r])} |")
        md += [f"| **mean** | | | **{_fmt(metrics['detection']['mean_ap50'])}** | | |", "",
               "## Camera-LiDAR fusion (detections matched to GT; error vs GT 3D box center, ego frame)", "",
               "| estimate | coverage | n | BEV MAE [m] | BEV median [m] | BEV RMSE [m] | >2 m | MAE on common subset [m] |",
               "|---|---|---|---|---|---|---|---|"]
        for n, f in metrics["fusion"].items():
            b = f["bev_error_m"]
            md.append(f"| {n} | {_fmt(f['coverage'])} | {b['n']} | {_fmt(b.get('mae'))} | {_fmt(b.get('median'))} | "
                      f"{_fmt(b.get('rmse'))} | {_fmt(b.get('gross_gt_2m'))} | {_fmt(f['bev_error_common_subset_m'].get('mae'))} |")
        md += ["", "## Tracking (custom CLEAR-MOT/IDF1 implementation)", "",
               "| tracker | space | MOTA | IDF1 | IDSW | FP | FN | Frag | MT/ML (of GT tracks) |", "|---|---|---|---|---|---|---|---|---|"]
        for name, space, t in (("camera-only IoU", "2D IoU>=0.5", metrics["tracking_2d"]["camera_only_iou"]),
                               ("fused Kalman 3D", "2D IoU>=0.5", metrics["tracking_2d"]["fused_kalman_3d"]),
                               ("fused Kalman 3D", f"BEV <= {metrics['protocol']['center_distance_m']} m", metrics["tracking_bev"]["fused_kalman_3d"])):
            md.append(f"| {name} | {space} | {_fmt(t['mota'])} | {_fmt(t['idf1'])} | {t['idsw']} | {t['fp']} | {t['fn']} | "
                      f"{t['frag']} | {t['mostly_tracked']}/{t['mostly_lost']} of {t['num_gt_tracks']} |")
        v = metrics["velocity"]
        md += ["", f"Velocity (world frame, tracks with >= 3 updates): MAE {_fmt(v['mae_mps'])} m/s over {v['n']} matches; "
               f"zero-velocity baseline {_fmt(v['zero_velocity_baseline_mae_mps'])} m/s.", ""]
        fusion_chart(metrics, out / "fusion_error_by_range.png")
        md += ["![fusion error](fusion_error_by_range.png)", ""]
    if robustness:
        md += ["## Robustness (seeded software perturbations, same frames)", "",
               "| scenario | params | det. mAP@0.5 | 3D coverage | BEV MAE [m] | BEV MOTA | BEV IDF1 | IDSW |", "|---|---|---|---|---|---|---|---|"]
        for r in robustness:
            md.append(f"| {r['scenario']} | {r['params']} | {_fmt(r['mean_ap50'])} | {_fmt(r['fusion_coverage'])} | {_fmt(r['bev_mae'])} | "
                      f"{_fmt(r['mota_bev'])} | {_fmt(r['idf1_bev'])} | {r['idsw_bev']} |")
        robustness_chart(robustness, out / "robustness.png")
        md += ["", "![robustness](robustness.png)", ""]
    if bench:
        env = bench["environment"]
        md += ["## Latency (preloaded frames, disk I/O and model load excluded)", "",
               f"{env.get('cpu', env['machine'])}, {env.get('memory_gb', '?')} GB, {env['platform']}, Python {env['python']}; "
               f"{bench['num_frames']} frames x {bench['repeats']} repeats, input {bench['image_size']} -> {bench['imgsz']}x{bench['imgsz']}.", "",
               "| backend | providers | preprocess p50 | inference p50 / p95 | postprocess p50 | detector FPS (p50) |", "|---|---|---|---|---|---|"]
        for b, r in bench["backends"].items():
            if not r.get("available"):
                md.append(f"| {b} | unavailable | | | | |")
                continue
            md.append(f"| {b} | {', '.join(r['providers'])} | {r['preprocess']['p50_ms']} ms | {r['inference']['p50_ms']} / "
                      f"{r['inference']['p95_ms']} ms | {r['postprocess']['p50_ms']} ms | {r['detector_fps_p50']} |")
        nd = bench.get("non_detector_stages") or {}
        if nd:
            md += ["", f"Other stages (with `{nd['detector_backend']}`): point-cloud filter p50 {nd['pointcloud']['p50_ms']} ms, "
                   f"fusion p50 {nd['fusion']['p50_ms']} ms, tracking p50 {nd['tracking']['p50_ms']} ms; end-to-end p50 "
                   f"{nd['end_to_end']['p50_ms']} ms / p95 {nd['end_to_end']['p95_ms']} ms ({nd['end_to_end_fps_p50']} FPS). "
                   f"Peak RSS {bench['peak_rss_mb']} MB.", ""]
        if bench["parity"]:
            md += ["### Native vs ONNX parity", "", "| reference | candidate | raw max abs diff | match rate | min IoU | max score diff | pass |",
                   "|---|---|---|---|---|---|---|"]
            for p in bench["parity"]:
                md.append(f"| {p['reference']} | {p['candidate']} | {p['raw_output_max_abs_diff']} | {p['match_rate']} | "
                          f"{p['min_iou_matched']} | {p['max_score_abs_diff']} | {'n/a' if p['pass'] is None else ('yes' if p['pass'] else 'NO')} |")
            md += ["", f"Tolerance: {bench['parity'][0]['tolerance']}.", ""]
        latency_chart(bench, out / "latency.png")
        md += ["![latency](latency.png)", ""]
    path = out / "RESULTS.md"
    path.write_text("\n".join(md))
    return path
