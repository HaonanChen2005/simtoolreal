"""Reproject camera-frame poses. SAM 2 masks are comparisons, never pose inputs here."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from dextoolbench.mesh_geometry import project
from dextoolbench.reconstruct_mesh import FULL_MESH, read_mask, read_rgbd


class CameraView:
    """Use first intersections, as in the Issue 04 visible surface check."""

    def __init__(self, mesh_path: Path, K: np.ndarray, shape: tuple[int, int]):
        import open3d as o3d

        mesh = trimesh.load_mesh(mesh_path, process=False)
        self.bounds = trimesh.bounds.corners(mesh.bounds)
        self.diagonal_mm = float(np.linalg.norm(mesh.extents) * 1000)
        self.scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        self.scene.add_triangles(
            np.array(mesh.vertices, np.float32), np.array(mesh.faces, np.uint32)
        )
        self.K = K
        v, u = np.indices(shape)
        # Unit optical z makes ray distance equal to depth along the optical axis.
        self.directions = (
            np.stack((u, v, np.ones_like(v)), axis=-1) @ np.linalg.inv(K).T
        )

    def _depth(self, pose: list[float]) -> np.ndarray:
        R = Rotation.from_quat(pose[3:]).as_matrix()
        t = np.asarray(pose[:3])
        z = np.full(self.directions.shape[:2], np.inf, np.float32)
        corners = self.bounds @ R.T + t
        if np.min(corners[:, 2]) <= 0:
            return z
        # Only cast rays in the projected bounding rectangle of the full tool.
        pixels = project(corners, self.K)
        x, y = np.maximum(0, np.floor(pixels.min(axis=0)).astype(int))
        right, bottom = np.ceil(pixels.max(axis=0)).astype(int) + 1
        if right <= x or bottom <= y:
            return z
        window = np.s_[y:bottom, x:right]
        crop = z[window]
        if crop.size:
            rays = np.empty((*crop.shape, 6), np.float32)
            rays[..., :3] = -R.T @ t
            rays[..., 3:] = self.directions[window] @ R
            crop[:] = self.scene.cast_rays(rays, nthreads=4)["t_hit"].numpy()
        return z

    def compare(self, pose: list[float], depth: np.ndarray, mask: np.ndarray):
        """Return rendered optical depth and error on mutually visible pixels."""
        z = self._depth(pose)
        hit = np.isfinite(z) & (z > 0)
        common = mask & hit
        valid = common & (depth > 0)
        error = np.abs(z[valid] - depth[valid]) * 1000
        # This conservative screen detects missing evidence or gross separation.
        # It cannot establish pose accuracy under partial occlusion.
        loss = None
        if not common.any():
            loss = "no_mask_overlap"
        elif len(error) < 4:
            loss = "insufficient_depth"
        elif np.count_nonzero(error <= self.diagonal_mm) < 4:
            loss = "inconsistent_depth"
        return z, {
            "loss": loss,
            "iou": float(common.sum() / max(1, (mask | hit).sum())),
            "overlap_pixels": int(valid.sum()),
            "median_abs_z_mm": float(np.median(error)) if len(error) else None,
            "p95_abs_z_mm": float(np.percentile(error, 95)) if len(error) else None,
        }


def _overlay(rgb, mask, hit, i, time_s, measurements):
    """Draw visible SAM and complete mesh outlines in the original image."""
    for region, color in [(mask, (48, 239, 195)), (hit, (255, 172, 33))]:
        lines, _ = cv2.findContours(
            region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgb, lines, -1, color, 1, cv2.LINE_AA)
    status = (
        measurements["loss"]
        or f"IoU {measurements['iou']:.3f}    |dz| {measurements['median_abs_z_mm']:.1f} mm"
    )
    cv2.rectangle(rgb, (0, 0), (476, 57), (16, 26, 34), -1)
    for text, x, y, color in (
        (f"#{i:04d}   ~{time_s:.2f} s    {status}", 10, 21, (255, 255, 255)),
        ("SAM 2 mask", 10, 45, (48, 239, 195)),
        ("FoundationPose mesh", 153, 45, (255, 172, 33)),
    ):
        cv2.putText(
            rgb, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.53, color, 1, cv2.LINE_AA
        )


def _capture_filter(timestamps: list[float], path: Path) -> list[str]:
    """Give each frame an absolute presentation time without duplicating frames."""
    ticks = np.rint(np.asarray(timestamps) * 1_000_000).astype(np.int64)
    if not len(ticks) or np.any(np.diff(ticks) <= 0):
        raise ValueError("Expected distinct timestamps at microsecond resolution")

    # FFmpeg 4.4's concat reader quantizes PNG durations to 1/25 s.
    # Use a balanced lookup table instead of a long chain of nested conditions.
    def lookup(start, stop):
        if stop == start + 1:
            return str(ticks[start])
        mid = (start + stop) // 2
        return f"if(lt(N,{mid}),{lookup(start, mid)},{lookup(mid, stop)})"

    with path.open("x") as script:
        script.write(f"settb=1/1000000,setpts='{lookup(0, len(ticks))}'")
    return [
        "-filter_script:v",
        str(path),
        "-vsync",
        "vfr",
        "-enc_time_base",
        "1:1000000",
        "-video_track_timescale",
        "1000000",
        "-bf",
        "0",
    ]


def replay(
    work: Path,
    result: dict,
    out: Path,
    *,
    lift_frame: int,
    mesh_path: Path | None = None,
) -> dict:
    """Record all projections. Keep time slots and never interpolate failed poses."""
    demo = work / "demo"
    K = np.loadtxt(demo / "cam_K.txt")
    with Image.open(demo / "rgb/frame_0000.png") as image:
        w, h = image.size
    camera = CameraView(mesh_path or work / FULL_MESH, K, (h, w))
    poses = result["poses_cam"].copy()
    losses = {row["frame"]: row["reason"] for row in result["lost_frames"]}
    measurements = []
    timing = []
    if result["timebase"]["source"] == "camera_capture":
        fps = (len(poses) - 1) / result["timestamps_s"][-1]
        timing = _capture_filter(result["timestamps_s"], out / "presentation.ffmpeg")
    else:
        fps = result["timebase"]["fps"]
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        *timing,
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p" if not (w % 2 or h % 2) else "yuv444p",
        "-movflags",
        "+faststart",
        str(out / "reprojection.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for i, pose in enumerate(poses):
            name = f"frame_{i:04d}.png"
            rgb, depth = read_rgbd(demo, name)
            mask = read_mask(demo, name)
            if pose is None:
                hit = np.zeros_like(mask)
                row = {"loss": losses[i]}
            else:
                z, row = camera.compare(pose, depth, mask)
                hit = np.isfinite(z)
                if row["loss"]:
                    losses[i] = row["loss"]
                    poses[i] = None
            t = result["timestamps_s"][i]
            measurements.append({"frame": i, "timestamp_s": t, **row})
            _overlay(rgb, mask, hit, i, t, row)
            encoder.stdin.write(rgb.tobytes())
            if i in (0, lift_frame, len(poses) - 1):
                Image.fromarray(rgb).save(out / name)
    if encoder.returncode:
        raise RuntimeError(f"Could not encode {out / 'reprojection.mp4'}")
    if timing:
        (out / "presentation.ffmpeg").unlink()
    (out / "reprojection.json").write_text(
        json.dumps(measurements, indent=2, allow_nan=False) + "\n"
    )
    return {
        **result,
        "poses_cam": poses,
        "lost_frames": [{"frame": i, "reason": losses[i]} for i in sorted(losses)],
    }
