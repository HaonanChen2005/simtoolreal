"""Export a 3 Hz world-frame trajectory from an Issue 05 tracking run."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import check_output
from dextoolbench.prepare_sources import sha256
from dextoolbench.reconstruct_mesh import FULL_MESH

SAMPLING_HZ = 3
LIFT_M = 0.10


def rigid_transform(value, field: str) -> np.ndarray:
    transform = np.asarray(value, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError(f"{field}: expected a finite 4x4 transform")
    axes = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6, rtol=0)
        or np.linalg.det(axes) <= 0
    ):
        raise ValueError(f"{field}: expected a proper rigid transform")
    return transform


def transform_poses(poses: np.ndarray, transform: np.ndarray) -> np.ndarray:
    rotation = Rotation.from_matrix(transform[:3, :3])
    positions = rotation.apply(poses[:, :3]) + transform[:3, 3]
    orientations = rotation * Rotation.from_quat(poses[:, 3:])
    return np.column_stack((positions, orientations.as_quat()))


def export_trajectory(tracking: Path, calibration_path: Path, name: str) -> Path:
    """Publish goals and the full transformed stream alongside the tracking run."""
    tracking = tracking.resolve()
    work = tracking.parents[1]
    if tracking.parent.name != "tracking":
        raise ValueError("Expected a tracking/<run> directory")
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Use a single trajectory run name")
    output = work / "trajectories" / f"{name}.json"
    check_output(output, tracking)
    if output.parent.is_symlink():
        raise ValueError(f"Linked trajectory directory: {output.parent}")

    poses_path = tracking / "poses.json"
    run = json.loads((tracking / "run.json").read_text())
    poses_sha256 = sha256(poses_path)
    if run.get("poses_sha256") != poses_sha256:
        raise ValueError(f"Changed tracking poses: {poses_path}")
    camera = json.loads(poses_path.read_text())
    sources_path = work / "sources.json"
    sources = json.loads(sources_path.read_text())
    identity = {
        "task": "/".join(work.parts[-4:-1]),
        "version": work.name,
        "sources_sha256": sha256(sources_path),
        "mesh_sha256": sha256(work / FULL_MESH),
        "tool_frame": "H",
    }
    for key, expected in identity.items():
        if camera["inputs"].get(key) != expected:
            raise ValueError(f"{poses_path}: expected {key}={expected}")
    if any(sources.get(key) != identity[key] for key in ("task", "version")):
        raise ValueError(f"Task or version differs from {sources_path}")
    for field, expected in {
        "transform": "T_C_H",
        "position_unit": "m",
        "quaternion_order": "xyzw",
    }.items():
        if camera.get(field) != expected:
            raise ValueError(f"{poses_path}: expected {field}={expected}")

    calibration = json.loads(calibration_path.read_text())
    for field, expected in {
        "task": identity["task"],
        "sources_sha256": identity["sources_sha256"],
        "position_unit": "m",
    }.items():
        if calibration.get(field) != expected:
            raise ValueError(f"{calibration_path}: expected {field}={expected}")
    if calibration.get("extrinsic_status") not in (
        "official_comparison",
        "independent",
    ):
        raise ValueError("Camera extrinsic is unverified")
    if not calibration.get("extrinsic_source") or not calibration.get("table_source"):
        raise ValueError("Document the extrinsic and table height sources")
    robot_from_camera = rigid_transform(calibration["T_R_C"], "T_R_C")
    world_from_robot = rigid_transform(calibration["T_W_R"], "T_W_R")
    offset = np.asarray(calibration["historical_robot_offset_m"], dtype=float)
    table_z = float(calibration["table_z_world_m"])
    if (
        offset.shape != (3,)
        or not np.isfinite(offset).all()
        or not np.isfinite(table_z)
    ):
        raise ValueError("Expected finite offset and table height")

    timestamps = np.asarray(camera["timestamps_s"], dtype=float)
    if (
        timestamps.shape != (camera["inputs"]["frame_count"],)
        or not timestamps.size
        or not np.isfinite(timestamps).all()
        or timestamps[0] != 0
        or np.any(np.diff(timestamps) <= 0)
    ):
        raise ValueError(
            "Expected strictly increasing relative timestamps for all frames"
        )
    if camera["lost_frames"] or any(pose is None for pose in camera["poses_cam"]):
        raise ValueError("Tracking was lost. A full camera pose sequence is required")
    poses = np.asarray(camera["poses_cam"], dtype=float)
    if (
        poses.shape != (len(timestamps), 7)
        or not np.isfinite(poses).all()
        or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, rtol=0, atol=1e-5)
    ):
        raise ValueError("Expected finite camera poses with unit xyzw quaternions")

    # H already matches the exported mesh. Only transform the reference frame.
    robot_poses = transform_poses(poses, robot_from_camera)
    world_poses = transform_poses(robot_poses, world_from_robot)
    above_table = world_poses[:, 2] - table_z
    crossings = np.flatnonzero(above_table > LIFT_M)
    if not crossings.size:
        raise ValueError("Tool origin never exceeds 10 cm above the table")
    first_goal = int(crossings[0])

    # The paper's time grid starts at lift-off. Choose the nearest frame at each
    # instant, with an earlier frame winning a tie. Keep the full unsampled stream.
    duration = timestamps[-1] - timestamps[first_goal]
    count = int(np.floor(duration * SAMPLING_HZ + 1e-9)) + 1
    grid = timestamps[first_goal] + np.arange(count) / SAMPLING_HZ
    tail = timestamps[first_goal:]
    right = np.minimum(np.searchsorted(tail, grid), len(tail) - 1)
    left = np.maximum(right - 1, 0)
    frames = first_goal + np.where(grid - tail[left] <= tail[right] - grid, left, right)
    if np.any(np.diff(frames) <= 0):
        raise ValueError("Source timestamps are too sparse for distinct 3 Hz samples")

    # Apply the historical correction to output positions only. It does not
    # change the measured distance between the tool and the physical table.
    robot_poses[:, :3] += offset
    world_poses[:, :3] += world_from_robot[:3, :3] @ offset
    result = {
        **identity,
        "frame": "world",
        "position_unit": "m",
        "quaternion_order": "xyzw",
        "start_pose": world_poses[0].tolist(),
        "goals": world_poses[frames].tolist(),
        "sampling_hz": SAMPLING_HZ,
        "lift_threshold_m": LIFT_M,
        "height_above_table_m": above_table.tolist(),
        "goal_frames": frames.tolist(),
        "goal_grid_s": grid.tolist(),
        "goal_timestamps_s": timestamps[frames].tolist(),
        "timebase": camera["timebase"],
        "timestamps_s": timestamps.tolist(),
        "poses_robot": robot_poses.tolist(),
        "poses_world": world_poses.tolist(),
        "tracking_run": tracking.name,
        "tracking_poses_sha256": poses_sha256,
        "calibration_sha256": sha256(calibration_path),
        "calibration": calibration,
    }
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "trajectory.json"
        staged.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        os.link(staged, output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    print(export_trajectory(args.tracking_dir, args.calibration, args.run))


if __name__ == "__main__":
    main()
