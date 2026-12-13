"""Offline evaluator. The only module that reads ground truth.

Protocol summary (see docs/evaluation.md):
- Eligible GT: evaluated class, projected 2D box exists in CAM_FRONT, BEV range <= max_range_m,
  visibility bin >= min_visibility, num_lidar_pts >= min_lidar_points. Other annotated objects
  (and "ignore"-mapped categories) form an ignore set: predictions matching them are neither TP nor FP.
- 2D boxes for GT are the image rectangle around projected 3D box corners (an over-approximation).
- Detection: per-class AP@0.5 IoU (all-point interpolation), class-aware greedy matching by score.
- Fusion: detections matched to eligible GT (IoU >= 0.5); position errors vs the GT 3D box center
  in the LiDAR-time ego frame; coverage = share of matched detections with a 3D estimate.
- Tracking: CLEAR-MOT style MOTA / IDSW / FP / FN / Frag and IDF1, implemented here (custom subset
  metrics, not the official nuScenes tracking benchmark), in 2D image space (IoU >= 0.5) and in
  BEV (center distance <= center_distance_m).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from .datasets import build_dataset
from .geometry import iou_2d
from .types import GroundTruthObject

CLASSES = ("car", "truck", "bus", "pedestrian")


# ------------------------------------------------------------------------------ detection AP
def average_precision(scores: np.ndarray, is_tp: np.ndarray, num_gt: int) -> tuple[float, np.ndarray, np.ndarray]:
    """All-point interpolated AP from confidence-ranked TP/FP flags (ignored detections removed)."""
    if num_gt == 0:
        return float("nan"), np.zeros(0), np.zeros(0)
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    recall = tp / num_gt
    precision = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.r_[0.0, recall, 1.0]
    mpre = np.r_[1.0, precision, 0.0]
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]  # precision envelope
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), precision, recall


def match_detections(boxes: np.ndarray, labels: list[str], scores: np.ndarray, gt_boxes: np.ndarray,
                     gt_labels: list[str], ignore_boxes: np.ndarray, iou_thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy, confidence-ordered, class-aware matching.

    Returns (match index into GT or -1, ignored flag) per detection.
    """
    match = np.full(len(boxes), -1)
    ignored = np.zeros(len(boxes), bool)
    iou = iou_2d(boxes, gt_boxes)
    iou_ign = iou_2d(boxes, ignore_boxes)
    taken = np.zeros(len(gt_boxes), bool)
    for i in np.argsort(-scores, kind="stable"):
        best, best_j = iou_thr, -1
        for j in range(len(gt_boxes)):
            if not taken[j] and gt_labels[j] == labels[i] and iou[i, j] >= best:
                best, best_j = iou[i, j], j
        if best_j >= 0:
            match[i] = best_j
            taken[best_j] = True
        elif iou_ign.shape[1] and iou_ign[i].max() >= iou_thr:
            ignored[i] = True
    return match, ignored


# ------------------------------------------------------------------------------ CLEAR MOT / IDF1
@dataclass
class MotFrame:
    gt_ids: list[str]
    pred_ids: list[int]
    similarity: np.ndarray  # (G, P), higher is better; -inf where not a valid match


def clear_mot(frames: list[MotFrame]) -> dict:
    """CLEAR MOT (MOTA, IDSW, FP, FN, Frag, MT/ML) and IDF1 for one sequence."""
    num_gt = sum(len(f.gt_ids) for f in frames)
    num_pred = sum(len(f.pred_ids) for f in frames)
    tp = fp = fn = idsw = 0
    last_match: dict[str, int] = {}  # gt id -> last matched pred id
    prev_tracked: dict[str, bool] = {}
    frag = 0
    gt_len, gt_tracked = defaultdict(int), defaultdict(int)
    pair_counts: dict[tuple[str, int], int] = defaultdict(int)
    for f in frames:
        G, P = len(f.gt_ids), len(f.pred_ids)
        sim = f.similarity.reshape(G, P)
        valid = np.isfinite(sim)
        for g in range(G):
            for p in range(P):
                if valid[g, p]:
                    pair_counts[(f.gt_ids[g], f.pred_ids[p])] += 1
        # Continuity: keep last frame's correspondences when still valid (CLEAR MOT rule)
        matched_g, matched_p = set(), set()
        pairs = []
        for g, gid in enumerate(f.gt_ids):
            pid = last_match.get(gid)
            if pid is not None and pid in f.pred_ids:
                p = f.pred_ids.index(pid)
                if valid[g, p] and p not in matched_p:
                    pairs.append((g, p))
                    matched_g.add(g)
                    matched_p.add(p)
        rg = [g for g in range(G) if g not in matched_g]
        rp = [p for p in range(P) if p not in matched_p]
        if rg and rp:
            cost = np.where(valid[np.ix_(rg, rp)], -sim[np.ix_(rg, rp)], 1e9)
            for a, b in zip(*linear_sum_assignment(cost)):
                if cost[a, b] < 1e9:
                    pairs.append((rg[a], rp[b]))
        matched_now = {f.gt_ids[g]: f.pred_ids[p] for g, p in pairs}
        for gid in f.gt_ids:
            gt_len[gid] += 1
            if gid in matched_now:
                gt_tracked[gid] += 1
                if gid in last_match and last_match[gid] != matched_now[gid]:
                    idsw += 1
                if gid in prev_tracked and not prev_tracked[gid]:
                    frag += 1
                last_match[gid] = matched_now[gid]
                prev_tracked[gid] = True
            elif gid in prev_tracked:
                prev_tracked[gid] = False
        tp += len(pairs)
        fn += G - len(pairs)
        fp += P - len(pairs)
    # IDF1: one-to-one GT-id <-> pred-id assignment maximizing co-occurring valid matches
    gids = sorted({g for g, _ in pair_counts})
    pids = sorted({p for _, p in pair_counts})
    idtp = 0
    if gids and pids:
        M = np.zeros((len(gids), len(pids)))
        for (g, p), c in pair_counts.items():
            M[gids.index(g), pids.index(p)] = c
        r, c = linear_sum_assignment(-M)
        idtp = int(M[r, c].sum())
    ratios = [gt_tracked[g] / gt_len[g] for g in gt_len]
    return {
        "num_gt": num_gt, "num_pred": num_pred, "tp": tp, "fp": fp, "fn": fn, "idsw": idsw, "frag": frag,
        "mota": 1 - (fn + fp + idsw) / num_gt if num_gt else float("nan"),
        "idf1": 2 * idtp / (num_gt + num_pred) if (num_gt + num_pred) else float("nan"),
        "num_gt_tracks": len(gt_len), "mostly_tracked": sum(r >= 0.8 for r in ratios),
        "mostly_lost": sum(r < 0.2 for r in ratios),
    }


def _sum_mot(parts: list[dict]) -> dict:
    keys = ("num_gt", "num_pred", "tp", "fp", "fn", "idsw", "frag", "num_gt_tracks", "mostly_tracked", "mostly_lost")
    tot = {k: sum(p[k] for p in parts) for k in keys}
    tot["mota"] = 1 - (tot["fn"] + tot["fp"] + tot["idsw"]) / tot["num_gt"] if tot["num_gt"] else float("nan")
    idtp_sum = sum(p["idf1"] * (p["num_gt"] + p["num_pred"]) / 2 for p in parts if p["num_gt"] + p["num_pred"])
    tot["idf1"] = 2 * idtp_sum / (tot["num_gt"] + tot["num_pred"]) if (tot["num_gt"] + tot["num_pred"]) else float("nan")
    return tot


# ------------------------------------------------------------------------------ helpers
def _read_jsonl(path: Path) -> dict[str, dict]:
    with open(path) as f:
        return {r["frame_id"]: r for r in map(json.loads, f)}


def split_gt(gts: list[GroundTruthObject], ev: dict) -> tuple[list[GroundTruthObject], list[GroundTruthObject]]:
    eligible, ignore = [], []
    for g in gts:
        if g.box_2d is None:
            continue
        ok = (g.label in CLASSES and np.linalg.norm(g.center_ego[:2]) <= ev["max_range_m"]
              and g.visibility >= ev["min_visibility"] and g.num_lidar_points >= ev["min_lidar_points"])
        (eligible if ok else ignore).append(g)
    return eligible, ignore


def _err_stats(e: list[float]) -> dict:
    if not e:
        return {"n": 0}
    a = np.abs(np.array(e))
    return {"n": int(len(a)), "mae": round(float(a.mean()), 3), "rmse": round(float(np.sqrt((a**2).mean())), 3),
            "median": round(float(np.median(a)), 3), "p90": round(float(np.percentile(a, 90)), 3),
            "gross_gt_2m": round(float((a > 2.0).mean()), 3)}


def _mot_frame_2d(gts, ign, tracks, iou_thr) -> MotFrame:
    preds = [t for t in tracks if t["status"] == "confirmed" and t["source"] == "measured" and t["box"]]
    pb = np.array([t["box"] for t in preds]).reshape(-1, 4)
    gb = np.array([g.box_2d for g in gts]).reshape(-1, 4)
    iou = iou_2d(gb, pb)
    # Drop predictions that only overlap ignored objects
    ib = np.array([g.box_2d for g in ign]).reshape(-1, 4)
    keep = [p for p in range(len(preds)) if not ((iou[:, p] < iou_thr).all() and ib.size and iou_2d(pb[p:p + 1], ib).max() >= iou_thr)]
    preds, iou = [preds[p] for p in keep], iou[:, keep]
    sim = np.where(iou >= iou_thr, iou, -np.inf)
    for g, gt in enumerate(gts):
        for p, t in enumerate(preds):
            if gt.label != t["label"]:
                sim[g, p] = -np.inf
    return MotFrame([g.instance_id for g in gts], [t["track_id"] for t in preds], sim)


def _mot_frame_bev(gts, ign, tracks, dist_thr, include_predicted) -> MotFrame:
    preds = [t for t in tracks if t["status"] in (("confirmed", "lost") if include_predicted else ("confirmed",))
             and (include_predicted or t["source"] == "measured") and t["position_ego"]]
    pp = np.array([t["position_ego"][:2] for t in preds]).reshape(-1, 2)
    gp = np.array([g.center_ego[:2] for g in gts]).reshape(-1, 2)
    d = np.linalg.norm(gp[:, None] - pp[None], axis=2) if len(gp) and len(pp) else np.zeros((len(gp), len(pp)))
    ip = np.array([g.center_ego[:2] for g in ign]).reshape(-1, 2)
    keep = []
    for p in range(len(preds)):
        near_gt = (d[:, p] <= dist_thr).any() if len(gp) else False
        near_ign = len(ip) and (np.linalg.norm(ip - pp[p], axis=1) <= dist_thr).any()
        if near_gt or not near_ign:
            keep.append(p)
    preds, d = [preds[p] for p in keep], d[:, keep]
    sim = np.where(d <= dist_thr, -d, -np.inf)
    for g, gt in enumerate(gts):
        for p, t in enumerate(preds):
            if gt.label != t["label"]:
                sim[g, p] = -np.inf
    return MotFrame([g.instance_id for g in gts], [t["track_id"] for t in preds], sim)


# ------------------------------------------------------------------------------ main entry
def evaluate_run(run_dir: str | Path, eval_overrides: dict | None = None, log=print) -> dict:
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    if eval_overrides:
        cfg["evaluation"].update(eval_overrides)
    ev = cfg["evaluation"]
    info = json.loads((run_dir / "run_info.json").read_text())
    dataset = build_dataset(cfg)  # fresh, unperturbed: GT always uses the true calibration
    dets_by_frame = _read_jsonl(run_dir / "detections.jsonl")
    fused_by_frame = _read_jsonl(run_dir / "fused.jsonl")
    trk3 = _read_jsonl(run_dir / "tracks3d.jsonl")
    trk2 = _read_jsonl(run_dir / "tracks2d.jsonl")
    min_score = cfg["fusion"]["min_score"]

    det_records = {c: ([], []) for c in CLASSES}  # scores, is_tp
    num_gt = defaultdict(int)
    op = defaultdict(lambda: {"tp": 0, "fp": 0})  # operating point at fusion.min_score
    fusion_err = defaultdict(lambda: defaultdict(list))
    coverage = defaultdict(lambda: {"matched": 0, "ok": 0})
    status_counts = defaultdict(int)
    by_range = defaultdict(lambda: defaultdict(list))
    mot2d_parts, mot2d_iou_parts, mot3d_parts = [], [], []
    vel_err, vel_zero_err = [], []
    n_frames = 0
    method = None

    for seq in info["sequences"]:
        f2d, f2d_iou, f3d = [], [], []
        load = dataset.is_synthetic
        for frame in dataset.frames(seq, cfg["dataset"]["max_frames"], load_sensors=load):
            if frame.frame_id not in dets_by_frame:
                continue
            n_frames += 1
            gts, ign = split_gt(dataset.load_annotations(frame), ev)
            gt_boxes = np.array([g.box_2d for g in gts]).reshape(-1, 4)
            gt_labels = [g.label for g in gts]
            ign_boxes = np.array([g.box_2d for g in ign]).reshape(-1, 4)
            for g in gts:
                num_gt[g.label] += 1
            # --- detection
            dets = dets_by_frame[frame.frame_id]["detections"]
            boxes = np.array([d["box"] for d in dets]).reshape(-1, 4)
            scores = np.array([d["score"] for d in dets])
            labels = [d["label"] for d in dets]
            match, ignored = match_detections(boxes, labels, scores, gt_boxes, gt_labels, ign_boxes, ev["iou_threshold"])
            for i, d in enumerate(dets):
                if ignored[i] or d["label"] not in det_records:
                    continue
                det_records[d["label"]][0].append(d["score"])
                det_records[d["label"]][1].append(match[i] >= 0)
                if d["score"] >= min_score:
                    op[d["label"]]["tp" if match[i] >= 0 else "fp"] += 1
            # --- fusion (same detections, two methods)
            fr = fused_by_frame[frame.frame_id]
            method = fr["method"]
            meas, alt = fr["measurements"], fr["alt_measurements"]
            mb = np.array([m["box"] for m in meas]).reshape(-1, 4)
            fmatch, _ = match_detections(mb, [m["label"] for m in meas], np.array([m["score"] for m in meas]),
                                         gt_boxes, gt_labels, ign_boxes, ev["iou_threshold"])
            for i, m in enumerate(meas):
                status_counts[m["status"]] += 1
                if fmatch[i] < 0:
                    continue
                gt = gts[fmatch[i]]
                gr = float(np.linalg.norm(gt.center_ego[:2]))
                rbin = "0-20m" if gr < 20 else ("20-35m" if gr < 35 else "35-50m")
                alt_name = "naive" if method == "robust" else "robust"
                variants = {f"{method}_center": (m, "position_ego"), f"{method}_surface": (m, "surface_ego"),
                            f"{alt_name}_center": (alt[i], "position_ego")}
                both_ok = m["status"] == "ok" and alt[i]["status"] == "ok"
                for name, (mm, key) in variants.items():
                    coverage[name]["matched"] += 1
                    if mm["status"] != "ok":
                        continue
                    coverage[name]["ok"] += 1
                    p = np.array(mm[key])
                    e3 = float(np.linalg.norm(p - gt.center_ego))
                    ebev = float(np.linalg.norm(p[:2] - gt.center_ego[:2]))
                    erange = float(np.linalg.norm(p[:2]) - gr)
                    fusion_err[name]["err3d"].append(e3)
                    fusion_err[name]["err_bev"].append(ebev)
                    fusion_err[name]["err_range"].append(erange)
                    if both_ok:
                        fusion_err[name]["err_bev_common"].append(ebev)
                    by_range[name][rbin].append(ebev)
            # --- tracking
            tr3 = trk3[frame.frame_id]["tracks"]
            f2d.append(_mot_frame_2d(gts, ign, tr3, ev["iou_threshold"]))
            f2d_iou.append(_mot_frame_2d(gts, ign, trk2[frame.frame_id]["tracks"], ev["iou_threshold"]))
            mf = _mot_frame_bev(gts, ign, tr3, ev["center_distance_m"], ev["include_predicted"])
            f3d.append(mf)
            # velocity of matched confirmed tracks (>= 3 updates) vs GT finite-difference velocity
            for g, gt in enumerate(gts):
                if gt.velocity_world is None:
                    continue
                valid = np.flatnonzero(np.isfinite(mf.similarity[g])) if mf.similarity.size else []
                if len(valid) != 1:
                    continue
                tid = mf.pred_ids[valid[0]]
                t = next(t for t in tr3 if t["track_id"] == tid)
                if t["hits"] >= 3 and t["velocity_world"]:
                    vel_err.append(float(np.linalg.norm(np.array(t["velocity_world"][:2]) - gt.velocity_world[:2])))
                    vel_zero_err.append(float(np.linalg.norm(gt.velocity_world[:2])))
        mot3d_parts.append(clear_mot(f3d))
        mot2d_parts.append(clear_mot(f2d))
        mot2d_iou_parts.append(clear_mot(f2d_iou))

    det_metrics = {}
    for c in CLASSES:
        s, tp = np.array(det_records[c][0]), np.array(det_records[c][1], bool)
        ap, _, _ = average_precision(s, tp, num_gt[c])
        o = op[c]
        det_metrics[c] = {"num_gt": num_gt[c], "num_det": int(len(s)), "ap50": None if np.isnan(ap) else round(ap, 4),
                          f"precision@{min_score}": round(o["tp"] / max(o["tp"] + o["fp"], 1), 4),
                          f"recall@{min_score}": round(o["tp"] / max(num_gt[c], 1), 4), "tp": o["tp"], "fp": o["fp"]}
    aps = [m["ap50"] for m in det_metrics.values() if m["ap50"] is not None]
    metrics = {
        "run_dir": str(run_dir), "dataset": info["dataset"], "is_synthetic": info["is_synthetic"],
        "sequences": info["sequences"], "num_frames": n_frames, "backend": info["detector"]["backend"],
        "perturbation": info.get("perturbation"), "protocol": {k: ev[k] for k in ev},
        "label": "SYNTHETIC fixture - not real-dataset performance" if info["is_synthetic"]
        else "nuScenes v1.0-mini custom subset metrics (not official nuScenes benchmark numbers)",
        "detection": {"per_class": det_metrics, "mean_ap50": round(float(np.mean(aps)), 4) if aps else None},
        "fusion": {name: {"coverage": round(cv["ok"] / cv["matched"], 4) if cv["matched"] else None,
                          "matched_detections": cv["matched"], "with_3d": cv["ok"],
                          "bev_error_m": _err_stats(fusion_err[name]["err_bev"]),
                          "bev_error_common_subset_m": _err_stats(fusion_err[name]["err_bev_common"]),
                          "error_3d_m": _err_stats(fusion_err[name]["err3d"]),
                          "range_error_m": _err_stats(fusion_err[name]["err_range"]),
                          "bev_error_by_range_m": {k: _err_stats(v) for k, v in sorted(by_range[name].items())}}
                   for name, cv in coverage.items()},
        "fusion_status_counts": dict(status_counts),
        "tracking_2d": {"fused_kalman_3d": _sum_mot(mot2d_parts), "camera_only_iou": _sum_mot(mot2d_iou_parts),
                        "per_sequence": {s: {"fused": a, "camera_only": b} for s, a, b in zip(info["sequences"], mot2d_parts, mot2d_iou_parts)}},
        "tracking_bev": {"fused_kalman_3d": _sum_mot(mot3d_parts),
                         "per_sequence": dict(zip(info["sequences"], mot3d_parts))},
        "velocity": {"n": len(vel_err), "mae_mps": round(float(np.mean(vel_err)), 3) if vel_err else None,
                     "zero_velocity_baseline_mae_mps": round(float(np.mean(vel_zero_err)), 3) if vel_zero_err else None,
                     "frame": "world (ego-motion compensated)"},
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    log(summarize(metrics))
    return metrics


def _f(v, nd=3) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def summarize(m: dict) -> str:
    lines = [f"== Evaluation: {m['label']}", f"   frames={m['num_frames']} sequences={m['sequences']} backend={m['backend']}"]
    d = m["detection"]
    lines.append(f"   Detection mean AP@0.5 = {_f(d['mean_ap50'])}  " + "  ".join(
        f"{c}: AP={_f(v['ap50'])} (gt={v['num_gt']})" for c, v in d["per_class"].items()))
    for name, f in m["fusion"].items():
        b = f["bev_error_m"]
        lines.append(f"   Fusion {name:16s} coverage={_f(f['coverage'])} BEV MAE={_f(b.get('mae'))} m "
                     f"median={_f(b.get('median'))} RMSE={_f(b.get('rmse'))} n={b['n']} "
                     f"common-subset MAE={_f(f['bev_error_common_subset_m'].get('mae'))}")
    for name, t in list(m["tracking_2d"].items())[:2]:
        lines.append(f"   Track2D {name:16s} MOTA={_f(t['mota'])} IDF1={_f(t['idf1'])} IDSW={t['idsw']} FP={t['fp']} FN={t['fn']} Frag={t['frag']}")
    t = m["tracking_bev"]["fused_kalman_3d"]
    lines.append(f"   TrackBEV fused             MOTA={_f(t['mota'])} IDF1={_f(t['idf1'])} IDSW={t['idsw']} FP={t['fp']} FN={t['fn']}")
    v = m["velocity"]
    lines.append(f"   Velocity MAE={_f(v['mae_mps'])} m/s (zero-velocity baseline {_f(v['zero_velocity_baseline_mae_mps'])}) n={v['n']}")
    return "\n".join(lines)
