"""Export a 3 Hz world-frame trajectory from an Issue 05 tracking run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import check_output
from dextoolbench.mesh_geometry import is_rigid_transform
from dextoolbench.prepare_sources import sha256
from dextoolbench.reconstruct_mesh import FULL_MESH
from dextoolbench.track_poses import reconstruction_source

SAMPLING_HZ = 3
LIFT_M = 0.10


def _calibration_transform(value, field: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if not is_rigid_transform(matrix):
        raise ValueError(f"{field}: expected a proper rigid transform")
    return matrix


def _transform_poses(poses: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    rotation = Rotation.from_matrix(matrix[:3, :3])
    positions = rotation.apply(poses[:, :3]) + matrix[:3, 3]
    orientations = rotation * Rotation.from_quat(poses[:, 3:])
    return np.column_stack((positions, orientations.as_quat()))


def trajectory_record(tracking: Path, calibration_path: Path | None) -> dict:
    """Build a trajectory without publishing it. C uses the sealed capture calibration."""
    tracking = tracking.resolve()
    if tracking.parent.name != "tracking":
        raise ValueError("Expected a tracking/<run> directory")
    work = tracking.parents[1]
    poses_path = tracking / "poses.json"
    run = json.loads((tracking / "run.json").read_text())
    pose_bytes = poses_path.read_bytes()
    poses_sha256 = hashlib.sha256(pose_bytes).hexdigest()
    if run.get("poses_sha256") != poses_sha256:
        raise ValueError(f"Changed tracking poses: {poses_path}")
    camera = json.loads(pose_bytes)
    sources_path = work / "sources.json"
    source_bytes = sources_path.read_bytes()
    sources = json.loads(source_bytes)
    identity = {
        "task": "/".join(work.parts[-4:-1]),
        "version": work.name,
        "sources_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "mesh_sha256": sha256(reconstruction_source(work) / FULL_MESH),
        "tool_frame": "H",
    }
    if (work / "mesh_source.json").is_file():
        identity["mesh_source_sha256"] = sha256(work / "mesh_source.json")
    for key, expected in identity.items():
        if camera["inputs"].get(key) != expected:
            raise ValueError(f"{poses_path}: expected {key}={expected}")
    if any(sources.get(key) != identity[key] for key in ("task", "version")):
        raise ValueError(f"Task or version differs from {sources_path}")
    if camera["inputs"].get("frame_count") != sources["frame_count"]:
        raise ValueError(f"Frame count differs from {sources_path}")
    for field, expected in {
        "transform": "T_C_H",
        "position_unit": "m",
        "quaternion_order": "xyzw",
    }.items():
        if camera.get(field) != expected:
            raise ValueError(f"{poses_path}: expected {field}={expected}")

    if work.parts[-6:-4] == ("C", "derived"):
        from dextoolbench.reprocess_local import prepare_local

        if (
            prepare_local(Path(sources["source"]), work.name, require_existing=True)
            != work
        ):
            raise ValueError("Different source for local trajectory export")
        if calibration_path is not None:
            raise ValueError("C requires the sealed recording calibration")
        for key in ("timestamps_s", "timebase"):
            if camera.get(key) != sources[key]:
                raise ValueError(f"Tracking {key} differs from the sealed recording")
        identity.update(
            {
                key: sources[key]
                for key in (
                    "stage",
                    "recording_id",
                    "batch_id",
                    "recording_manifest_sha256",
                    "diagnostic_only",
                )
            }
        )
        calibration = {
            **sources["calibration"],
            "task": identity["task"],
            "sources_sha256": identity["sources_sha256"],
            "historical_robot_offset_m": [0.0, 0.0, 0.0],
        }
        calibration_bytes = (
            json.dumps(calibration, indent=2, allow_nan=False) + "\n"
        ).encode()
    else:
        if calibration_path is None or sources.get("stage") == "C":
            raise ValueError("Expected B calibration and a B working directory")
        calibration_bytes = calibration_path.read_bytes()
        calibration = json.loads(calibration_bytes)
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
    robot_from_camera = _calibration_transform(calibration["T_R_C"], "T_R_C")
    world_from_robot = _calibration_transform(calibration["T_W_R"], "T_W_R")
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
    robot_poses = _transform_poses(poses, robot_from_camera)
    world_poses = _transform_poses(robot_poses, world_from_robot)
    above_table = world_poses[:, 2] - table_z
    crossings = np.flatnonzero(world_poses[:, 2] > table_z + LIFT_M)
    if not crossings.size:
        raise ValueError("Tool origin never exceeds 10 cm above the table")
    first_goal = int(crossings[0])
    if identity.get("stage") == "C" and first_goal == 0:
        raise ValueError("Missing the initial pose before the recorded lift")

    # The paper's time grid starts at lift-off. Choose the nearest frame at each
    # instant, with an earlier frame winning a tie. Keep the full unsampled stream.
    tail = timestamps[first_goal:]
    duration = tail[-1] - tail[0]
    if duration >= len(tail) / SAMPLING_HZ:
        raise ValueError("Source timestamps are too sparse for distinct 3 Hz samples")
    count = int(np.floor(duration * SAMPLING_HZ + 1e-9)) + 1
    grid = tail[0] + np.arange(count) / SAMPLING_HZ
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
        "calibration_sha256": hashlib.sha256(calibration_bytes).hexdigest(),
        "calibration": calibration,
    }
    return result


def export_trajectory(tracking: Path, calibration_path: Path, name: str) -> Path:
    """Publish goals and the full transformed stream alongside the tracking run."""
    tracking = tracking.resolve()
    if tracking.parent.name != "tracking":
        raise ValueError("Expected a tracking/<run> directory")
    work = tracking.parents[1]
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Use a single trajectory run name")
    output = work / "trajectories" / f"{name}.json"
    check_output(output, tracking)
    if output.parent.is_symlink():
        raise ValueError(f"Linked trajectory directory: {output.parent}")

    result = trajectory_record(tracking, calibration_path)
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
