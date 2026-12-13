"""Headless OpenCV rendering: camera overlay, bird's-eye view, calibration overlay, video writer."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .geometry import invert_transform, project_points, transform_points
from .types import Frame, FusedMeasurement, TrackState


def id_color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7919)
    c = rng.integers(60, 255, 3)
    return int(c[0]), int(c[1]), int(c[2])


def calibration_overlay(frame: Frame, points_ego: np.ndarray, max_depth: float = 60.0) -> np.ndarray:
    """Project LiDAR points onto the image, colored by depth (near = red, far = blue)."""
    img = frame.image.copy() if frame.image is not None else np.zeros((frame.image_size[1], frame.image_size[0], 3), np.uint8)
    uv, depth, valid = project_points(frame.K, frame.T_cam_from_ego, points_ego, frame.image_size)
    d = np.clip(depth[valid] / max_depth, 0, 1)
    colors = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
    for (u, v), c in zip(uv[valid].astype(int), colors):
        cv2.circle(img, (int(u), int(v)), 2, tuple(int(x) for x in c), -1)
    cv2.putText(img, f"{frame.sequence_id} {valid.sum()} pts projected  cam-lidar dt={frame.sensor_offset_s * 1e3:+.1f} ms",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


class Renderer:
    def __init__(self, bev_range_x=(-10.0, 70.0), bev_range_y=(-30.0, 30.0), px_per_m: float = 8.0) -> None:
        self.rx, self.ry, self.s = bev_range_x, bev_range_y, px_per_m
        self.trails: dict[int, list[np.ndarray]] = defaultdict(list)
        self.sequence_id: str | None = None
        self.t0 = 0.0

    def _bev_px(self, xy: np.ndarray) -> np.ndarray:
        """Ego x (forward) maps to image up; ego y (left) maps to image left."""
        u = (self.ry[1] - xy[:, 1]) * self.s
        v = (self.rx[1] - xy[:, 0]) * self.s
        return np.stack([u, v], 1)

    def render(self, frame: Frame, points_ego: np.ndarray | None, fused: list[FusedMeasurement],
               tracks: list[TrackState], timings_ms: dict[str, float]) -> np.ndarray:
        if frame.sequence_id != self.sequence_id:
            self.trails.clear()
            self.sequence_id = frame.sequence_id
            self.t0 = frame.timestamp
        cam = self._camera(frame, fused, tracks)
        bev = self._bev(frame, points_ego, tracks)
        h = bev.shape[0]
        cam = cv2.resize(cam, (int(cam.shape[1] * h / cam.shape[0]), h))
        out = np.hstack([cam, bev])
        label = "SYNTHETIC" if frame.is_synthetic else "nuScenes"
        txt = (f"{label} {frame.sequence_id} frame {frame.frame_index}  t={frame.timestamp - self.t0:.2f}s since scene start  "
               f"processing {timings_ms.get('total', 0):.0f} ms/frame (replay at fixed FPS)")
        cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(out, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def _camera(self, frame: Frame, fused: list[FusedMeasurement], tracks: list[TrackState]) -> np.ndarray:
        w, h = frame.image_size
        if frame.image is None:
            img = np.zeros((h, w, 3), np.uint8)
            cv2.putText(img, "CAMERA MISSING", (w // 3, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            return img
        img = frame.image.copy()
        for m in fused:  # detections without a valid 3D estimate: thin gray box + reason
            if m.status != "ok":
                x1, y1, x2, y2 = m.detection.box.astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), (150, 150, 150), 1)
                cv2.putText(img, f"{m.detection.label} {m.status}", (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (150, 150, 150), 1, cv2.LINE_AA)
        for t in tracks:
            if t.source != "measured" or t.box is None or t.status == "tentative":
                continue
            x1, y1, x2, y2 = t.box.astype(int)
            c = id_color(t.track_id)
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            rng = f" {np.linalg.norm(t.position_ego[:2]):.1f}m" if t.position_ego is not None else ""
            cv2.putText(img, f"#{t.track_id} {t.label} {t.score:.2f}{rng}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, c, 2, cv2.LINE_AA)
        if "lidar_missing" in frame.flags:
            cv2.putText(img, "LIDAR MISSING - no 3D", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return img

    def _bev(self, frame: Frame, points_ego: np.ndarray | None, tracks: list[TrackState]) -> np.ndarray:
        W = int((self.ry[1] - self.ry[0]) * self.s)
        H = int((self.rx[1] - self.rx[0]) * self.s)
        img = np.full((H, W, 3), 25, np.uint8)
        for m in range(int(self.rx[0]), int(self.rx[1]) + 1, 10):  # range grid every 10 m
            v = int((self.rx[1] - m) * self.s)
            cv2.line(img, (0, v), (W, v), (55, 55, 55), 1)
            cv2.putText(img, f"{m}m", (2, v - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
        if points_ego is not None and len(points_ego):
            px = self._bev_px(points_ego[:, :2]).astype(int)
            ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
            img[px[ok, 1], px[ok, 0]] = (170, 170, 170)
        else:
            cv2.putText(img, "NO LIDAR", (W // 3, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        # Camera field of view wedge
        cam_pos = invert_transform(frame.T_cam_from_ego)[:3, 3]
        fx, cx = frame.K[0, 0], frame.K[0, 2]
        for u in (0, frame.image_size[0]):
            ray_cam = np.array([(u - cx) / fx * 60, 0, 60])
            end = transform_points(invert_transform(frame.T_cam_from_ego), ray_cam[None])[0]
            a, b = self._bev_px(np.array([cam_pos[:2], end[:2]])).astype(int)
            cv2.line(img, tuple(a), tuple(b), (90, 90, 40), 1)
        T_ego_from_world = invert_transform(frame.T_world_from_ego)
        for t in tracks:
            if t.status == "tentative" or t.position_world is None:
                continue
            self.trails[t.track_id].append(t.position_world.copy())
            hist = transform_points(T_ego_from_world, np.array(self.trails[t.track_id][-15:]))
            pts = self._bev_px(hist[:, :2]).astype(int)
            c = id_color(t.track_id)
            if len(pts) > 1:
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, c, 1, cv2.LINE_AA)
            p = tuple(pts[-1])
            if t.source == "measured":
                cv2.circle(img, p, 5, c, -1)
            else:  # coasting prediction, no measurement this frame
                cv2.circle(img, p, 6, c, 1)
            if t.velocity_world is not None:
                v_ego = T_ego_from_world[:3, :3] @ t.velocity_world
                tip = self._bev_px((hist[-1, :2] + v_ego[:2])[None])[0].astype(int)
                cv2.arrowedLine(img, p, tuple(tip), c, 1, tipLength=0.3)
            cv2.putText(img, f"#{t.track_id}", (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, c, 1)
        e = self._bev_px(np.zeros((1, 2)))[0].astype(int)
        cv2.rectangle(img, (e[0] - 7, e[1] - 18), (e[0] + 7, e[1] + 4), (0, 200, 255), 2)  # ego vehicle
        cv2.putText(img, "BEV ego frame: x fwd (up), y left; filled=measured, ring=predicted", (4, H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
        return img


class VideoSink:
    """MP4 writer. Tries H.264 ('avc1', plays in QuickTime/browsers/VS Code), then MPEG-4 Part 2
    ('mp4v', widely encodable but not playable in QuickTime), then a JPEG image-sequence fallback."""

    CODECS = ("avc1", "mp4v")

    def __init__(self, path: Path, fps: float) -> None:
        self.path, self.fps = Path(path), fps
        self.writer = None
        self.codec: str | None = None
        self.fallback_dir: Path | None = None
        self.count = 0
        self.size: tuple[int, int] | None = None

    def _open(self, w: int, h: int) -> None:
        for codec in self.CODECS:
            writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec), self.fps, (w, h))
            if writer.isOpened():
                self.writer, self.codec = writer, codec
                return
            writer.release()
        self.fallback_dir = self.path.with_suffix("")
        self.fallback_dir.mkdir(parents=True, exist_ok=True)
        self.codec = "jpeg-sequence"

    def write(self, img: np.ndarray) -> None:
        # H.264 (4:2:0) needs even dimensions: pad by one pixel where needed
        h, w = img.shape[:2]
        if h % 2 or w % 2:
            img = cv2.copyMakeBorder(img, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        if self.size is None:
            self.size = (img.shape[1], img.shape[0])
            self._open(*self.size)
        if self.writer is not None:
            self.writer.write(img)
        else:
            cv2.imwrite(str(self.fallback_dir / f"{self.count:05d}.jpg"), img)
        self.count += 1

    def close(self) -> str:
        if self.writer is not None:
            self.writer.release()
            return f"{self.path} ({self.codec})"
        return str(self.fallback_dir) if self.fallback_dir else ""
