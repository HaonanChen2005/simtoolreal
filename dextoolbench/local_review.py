"""Validate a C track, then publish a versioned trajectory and visual review."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from dextoolbench.mesh_geometry import OBJECT_BASE_SIZE_M, grasp_corners, project
from dextoolbench.official_b_release import check_world_frame as audit_world_frame
from dextoolbench.prepare_sources import run_metadata, sha256
from dextoolbench.reconstruct_mesh import (
    FULL_MESH,
    REVISIONS,
    SAM3D,
    check_masks,
    check_orbit,
)
from dextoolbench.reprocess_official import TRACKING_RUN, TRAJECTORY_RUN, read_json
from dextoolbench.target_trajectory import trajectory_record
from dextoolbench.track_poses import REVISION, WEIGHTS, replay_digests, tracking_inputs


def check_world_frame(trajectory: dict, camera: dict) -> None:
    """Audit the rotations actually applied, preserving the sealed decimal matrices."""
    calibration = dict(trajectory["calibration"])
    for field in ("T_R_C", "T_W_R"):
        matrix = np.array(calibration[field], dtype=float, copy=True)
        # The trajectory exporter converts the checked rotations with SciPy.
        # A rounded calibration matrix need not be orthonormal to 1e-9.
        matrix[:3, :3] = Rotation.from_matrix(matrix[:3, :3]).as_matrix()
        calibration[field] = matrix
    try:
        audit_world_frame({**trajectory, "calibration": calibration}, camera)
    except AssertionError as error:
        raise ValueError(f"Local trajectory audit failed: {error}") from error


def _checked_track(work: Path, track: Path) -> tuple[dict, dict, list]:
    camera = read_json(track / "poses.json")
    run = read_json(track / "run.json")
    if camera["inputs"] != tracking_inputs(work):
        raise ValueError("Camera track references different inputs")
    tracker = camera["foundationpose"]
    if tracker["commit"] != REVISION or tracker["weights_sha256"] != WEIGHTS:
        raise ValueError("Different FoundationPose revision or weights")
    if run["replay_sha256"] != replay_digests(track, camera):
        raise ValueError("Replay files changed after tracking")

    box = read_json(work / "mesh/grasp_box.json")
    size = np.asarray(box["size_m"], dtype=float)
    if (
        "reference_urdf" in box
        or size.shape != (3,)
        or not np.isfinite(size).all()
        or np.any(size <= 0)
        or not np.allclose(size / OBJECT_BASE_SIZE_M, box["policy_scale"])
    ):
        raise ValueError("Invalid local grasp box")
    reconstruction = read_json(work / "reconstruction/reconstruction.json")
    orbit = work / "orbit"
    views, _, _ = check_orbit(orbit)
    orbit_record = read_json(orbit / "orbit.json")
    if (
        reconstruction["commit"] != REVISIONS[SAM3D]
        or orbit_record["mesh_sha256"] != reconstruction["mesh_sha256"]
        or orbit_record["frames"] != len(views)
        or box["orbit_record_sha256"] != sha256(orbit / "orbit.json")
        or box["orbit_inputs_sha256"] != orbit_record["inputs_sha256"]
    ):
        raise ValueError("Different reconstruction, orbit or part inputs")
    for part in ("handle", "head"):
        masks = work / "mesh" / f"{part}_masks"
        if read_json(masks / "segment.json")["sha256"] != check_masks(orbit, masks):
            raise ValueError(f"Changed {part} masks")

    rows = json.loads((track / "reprojection.json").read_text())
    if len(rows) != len(camera["timestamps_s"]) or any(
        row["frame"] != i
        or row["timestamp_s"] != camera["timestamps_s"][i]
        or row["loss"]
        for i, row in enumerate(rows)
    ):
        raise ValueError("Incomplete or mismatched reprojection measurements")
    movie = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(track / "reprojection.mp4"),
        ]
    )
    pts = [
        float(frame["best_effort_timestamp_time"])
        for frame in json.loads(movie)["frames"]
    ]
    if len(pts) != len(rows) or not np.allclose(
        pts, camera["timestamps_s"], rtol=0, atol=1e-6
    ):
        raise ValueError("Reprojection timestamps differ from the camera track")
    return camera, box, rows


def _review_frames(track, destination, camera, trajectory, box, rows, *, render):
    """Show H axes and the grasp volume on the original projection overlays."""
    frames = (0, camera["lift_frame"], len(rows) - 1)
    if not 0 < frames[1] < frames[2]:
        raise ValueError("Expected distinct first, lifted and last frames")
    K = np.asarray(camera["inputs"]["K"])
    corners = grasp_corners(box)
    axes = np.vstack([np.zeros(3), np.eye(3) * OBJECT_BASE_SIZE_M])
    summary = []
    for i in frames:
        pose = camera["poses_cam"][i]
        rotation = Rotation.from_quat(pose[3:]).as_matrix()
        points = np.vstack([axes, corners]) @ rotation.T + pose[:3]
        if np.any(points[:, 2] <= 0):
            raise ValueError(f"Review geometry is behind the camera in frame {i}")
        pixels = [tuple(xy) for xy in project(points, K)]
        image_name = f"review_{i:04d}.png"
        if render:
            with Image.open(track / f"frame_{i:04d}.png") as image:
                canvas = image.convert("RGB")
            draw = ImageDraw.Draw(canvas)
            for index, start in enumerate(pixels[4:]):
                for bit in (1, 2, 4):
                    if not index & bit:
                        draw.line(
                            [start, pixels[4 + (index | bit)]], fill="white", width=1
                        )
            draw.rectangle((0, canvas.height - 25, 290, canvas.height), fill="#101a22")
            for number, (axis, color) in enumerate(
                zip("xyz", ("#ff5353", "#77ff66", "#5daaff")), 1
            ):
                draw.line([pixels[0], pixels[number]], fill=color, width=3)
                x, y = pixels[number]
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
                draw.text(
                    (10 + 45 * (number - 1), canvas.height - 19),
                    f"H +{axis}",
                    fill=color,
                )
            draw.text((148, canvas.height - 19), "grasp box (white)", fill="white")
            canvas.save(destination / image_name)
        summary.append(
            {
                **rows[i],
                "overlay": image_name,
                "height_above_table_m": trajectory["height_above_table_m"][i],
                "x_direction_camera": rotation[:, 0].tolist(),
                "R_C_H": rotation.tolist(),
                "R_W_H": Rotation.from_quat(trajectory["poses_world"][i][3:])
                .as_matrix()
                .tolist(),
            }
        )
    return summary


def _release(work, directory, track, camera, trajectory, box, rows, *, render):
    source = read_json(work / "sources.json")
    review = _review_frames(
        track, directory, camera, trajectory, box, rows, render=render
    )
    files = [
        work / "sources.json",
        work / "demo/masks/segment.json",
        work / "reconstruction/reconstruction.json",
        work / "orbit/orbit.json",
        work / "mesh/grasp_box.json",
        *sorted((work / "mesh").glob("*_masks/segment.json")),
        *sorted((work / FULL_MESH.parent).rglob("*")),
        *sorted(track.iterdir()),
    ]
    digests = {
        str(path.relative_to(work)): sha256(path) for path in files if path.is_file()
    }
    for path in sorted(directory.iterdir()):
        if path.name != "manifest.json":
            digests[f"trajectories/{path.name}"] = sha256(path)
    return {
        **{
            key: source[key]
            for key in (
                "task",
                "version",
                "recording_id",
                "batch_id",
                "recording_manifest_sha256",
                "stage",
                "diagnostic_only",
                "task_direction",
                "tool",
                "frame_count",
                "timebase",
            )
        },
        "review_status": "diagnostic_only"
        if source["diagnostic_only"]
        else "pending_human_review",
        "review": review,
        "grasp_size_m": box["size_m"],
        "goal_frames": trajectory["goal_frames"],
        "goal_timestamps_s": trajectory["goal_timestamps_s"],
        "sha256": digests,
    }


def verify_local(work: Path) -> Path:
    """Recheck the sealed input, projection evidence and exported values without writing."""
    track = work / "tracking" / TRACKING_RUN
    directory = work / "trajectories"
    manifest = directory / "manifest.json"
    record = read_json(manifest)
    camera, box, rows = _checked_track(work, track)
    trajectory = trajectory_record(track, None)
    if (
        read_json(directory / f"{TRAJECTORY_RUN}.json") != trajectory
        or sha256(directory / "calibration.json") != trajectory["calibration_sha256"]
    ):
        raise ValueError("Changed local calibration or trajectory")
    check_world_frame(trajectory, camera)
    if record != _release(
        work, directory, track, camera, trajectory, box, rows, render=False
    ):
        raise ValueError(f"Recorded review or artifacts changed: {manifest}")
    return manifest


def export_local(work: Path) -> Path:
    """Publish the complete review with a trajectory, or leave the version alone."""
    output = work / "trajectories"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Existing trajectory output: {output}")
    track = work / "tracking" / TRACKING_RUN
    camera, box, rows = _checked_track(work, track)
    trajectory = trajectory_record(track, None)
    check_world_frame(trajectory, camera)
    with TemporaryDirectory(dir=work) as tmp:
        draft = Path(tmp) / "trajectories"
        draft.mkdir()
        for name, data in {
            TRAJECTORY_RUN: trajectory,
            "processing": run_metadata(
                output,
                [
                    "dextoolbench/local_recordings.py",
                    "dextoolbench/reprocess_local.py",
                    "dextoolbench/target_trajectory.py",
                    "dextoolbench/local_review.py",
                    "dextoolbench/official_b_release.py",
                ],
            ),
            "calibration": trajectory["calibration"],
        }.items():
            (draft / f"{name}.json").write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
        report = _release(
            work, draft, track, camera, trajectory, box, rows, render=True
        )
        (draft / "manifest.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        draft.rename(output)
    return output / f"{TRAJECTORY_RUN}.json"
