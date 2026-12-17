"""Audit the 24 B-phase demonstrations and publish a fixed dataset manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import (
    OFFICIAL_ARCHIVES,
    OFFICIAL_DATA,
    OFFICIAL_TRAJECTORIES,
    REPO,
    WORK_ROOT,
    check_output,
)
from dextoolbench.eval_inputs import resolve_inputs
from dextoolbench.official_archive import ARCHIVE_ERRORS, official_members
from dextoolbench.prepare_sources import TASKS, sha256
from dextoolbench.reconstruct_mesh import check_orbit, orbit_input_digests
from dextoolbench.reprocess_official import (
    DEFAULT_VERSION,
    HAMMER,
    HAMMER_CALIBRATION,
    TRACKING_RUN,
    TRAJECTORY_RUN,
    read_json,
    write_new_json,
)
from dextoolbench.track_poses import (
    reconstruction_source,
    replay_digests,
    tracking_inputs,
)

RECORDED_REJECTIONS = (
    REPO / ".scratch/simtoolreal-reproduction/evidence/09-visual-rejections.json"
)


def check_world_frame(trajectory: dict, camera: dict) -> None:
    poses = np.asarray(camera["poses_cam"])
    robot = np.asarray(trajectory["poses_robot"])
    world = np.asarray(trajectory["poses_world"])
    calibration = trajectory["calibration"]
    camera_to_robot = np.asarray(calibration["T_R_C"])
    robot_to_world = np.asarray(calibration["T_W_R"])
    offset = np.asarray(calibration["historical_robot_offset_m"])
    np.testing.assert_allclose(
        (robot[:, :3] - camera_to_robot[:3, 3] - offset) @ camera_to_robot[:3, :3],
        poses[:, :3],
        atol=1e-9,
        rtol=0,
        err_msg="Robot positions do not map back to the tracked camera poses",
    )
    np.testing.assert_allclose(
        (world[:, :3] - robot_to_world[:3, 3]) @ robot_to_world[:3, :3],
        robot[:, :3],
        atol=1e-9,
        rtol=0,
        err_msg="World positions do not map back to the robot poses",
    )
    rotations = [
        Rotation.from_quat(values[:, 3:]).as_matrix()
        for values in (poses, robot, world)
    ]
    np.testing.assert_allclose(
        camera_to_robot[:3, :3].T @ rotations[1], rotations[0], atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(
        robot_to_world[:3, :3].T @ rotations[2], rotations[1], atol=1e-9, rtol=0
    )
    frames = np.asarray(trajectory["goal_frames"])
    if (
        frames.ndim != 1
        or frames.size == 0
        or not np.issubdtype(frames.dtype, np.integer)
        or frames[0] < 0
        or frames[-1] >= len(world)
        or np.any(np.diff(frames) <= 0)
    ):
        raise ValueError("Invalid goal frame indices")
    np.testing.assert_array_equal(trajectory["start_pose"], world[0])
    np.testing.assert_array_equal(trajectory["goals"], world[frames])
    timestamps = np.asarray(camera["timestamps_s"])
    if (
        timestamps.shape != (len(world),)
        or not np.isfinite(timestamps).all()
        or np.any(np.diff(timestamps) <= 0)
    ):
        raise ValueError("Expected increasing timestamps for every source frame")
    np.testing.assert_array_equal(trajectory["goal_timestamps_s"], timestamps[frames])
    first_time = timestamps[frames[0]]
    count = int(np.floor((timestamps[-1] - first_time) * 3 + 1e-9)) + 1
    grid = first_time + np.arange(count) / 3
    nearest = np.abs(timestamps[None, :] - grid[:, None]).argmin(axis=1)
    np.testing.assert_array_equal(
        frames, nearest, err_msg="Incorrect 3 Hz source frames"
    )
    np.testing.assert_allclose(
        trajectory["goal_grid_s"],
        grid,
        atol=1e-9,
        rtol=0,
    )
    heights = (world[:, :3] - robot_to_world[:3, :3] @ offset)[:, 2]
    heights -= calibration["table_z_world_m"]
    recorded = np.asarray(trajectory["height_above_table_m"])
    np.testing.assert_allclose(heights, recorded, atol=1e-9, rtol=0)
    crossing = frames[0]
    if recorded[crossing] < 0.1 - 1e-9 or np.any(recorded[:crossing] > 0.1 + 1e-9):
        raise ValueError("First goal differs from the first 10 cm crossing")


def video_frames(path: Path) -> int:
    progress = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-nostats",
            "-progress",
            "pipe:1",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        text=True,
    )
    counts = [
        int(line.split("=", 1)[1])
        for line in progress.splitlines()
        if line.startswith("frame=")
    ]
    return counts[-1] if counts else 0


def tool_mass_kg(urdf: Path) -> float:
    mass = ET.parse(urdf).find("link/inertial/mass")
    value = float(mass.attrib["value"]) if mass is not None else 0.0
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"Expected positive tool mass in {urdf}")
    return value


def file_record(root: Path, path: Path) -> dict:
    if path.is_relative_to(root):
        return {"work_path": str(path.relative_to(root)), "sha256": sha256(path)}
    return {"path": str(path), "sha256": sha256(path)}


def present_artifacts(root: Path, work: Path, track: Path, trajectory: Path) -> dict:
    paths = {
        "source_manifest": work / "sources.json",
        "tracking_run": track / "run.json",
        "tracking": track / "poses.json",
        "replay": track / "reprojection.mp4",
        "trajectory": trajectory,
    }
    records = {}
    for name, path in paths.items():
        if path.is_file():
            try:
                records[name] = file_record(root, path)
            except OSError as error:
                records[name] = {"path": str(path), "read_error": str(error)}
    return records


def verify_official_raw(task: str, source: dict) -> tuple[Path, bytes]:
    official_data = OFFICIAL_DATA / task
    official_poses = official_data / "poses.json"
    archive = OFFICIAL_ARCHIVES / "dextoolbench/data" / f"{task}.zip"
    with ZipFile(archive) as zipped:
        members = official_members(zipped, official_data.name)
        for name, digest in source["sha256"].items():
            archived = hashlib.sha256(zipped.read(members[name])).hexdigest()
            if archived != digest or sha256(official_data / name) != digest:
                raise ValueError(
                    f"Official archive or extracted source changed: {task}/{name}"
                )
        reference_bytes = zipped.read(members["poses.json"])
        if official_poses.read_bytes() != reference_bytes:
            raise ValueError(
                f"Official reference poses differ from archive: {official_poses}"
            )
    return archive, reference_bytes


def compare_in_official_tool_frame(
    mesh: Path, official_mesh: Path, robot: np.ndarray, reference: np.ndarray
) -> dict:
    """Compare poses after a diagnostic rigid fit of the two independent meshes."""
    import trimesh
    from scipy.spatial import cKDTree

    from dextoolbench.mesh_frame import sample_surface
    from dextoolbench.mesh_geometry import align_asset

    source = sample_surface(trimesh.load_mesh(mesh, skip_materials=True))
    target = sample_surface(trimesh.load_mesh(official_mesh, skip_materials=True))
    official_from_b = align_asset(source, target)
    b_from_official = np.linalg.inv(official_from_b)
    rotation = Rotation.from_quat(robot[:, 3:])
    compared_position = robot[:, :3] + rotation.apply(b_from_official[:3, 3])
    compared_rotation = rotation * Rotation.from_matrix(b_from_official[:3, :3])
    position_mm = np.linalg.norm(compared_position - reference[:, :3], axis=1) * 1000
    angle_deg = np.rad2deg(
        (Rotation.from_quat(reference[:, 3:]).inv() * compared_rotation).magnitude()
    )
    aligned = source @ official_from_b[:3, :3].T + official_from_b[:3, 3]
    residual = cKDTree(target).query(aligned)[0] * 1000
    return {
        "T_official_from_b": official_from_b.tolist(),
        "surface_fit_mm_median": float(np.median(residual)),
        "position_mm_median": float(np.median(position_mm)),
        "angle_deg_median": float(np.median(angle_deg)),
    }


def verify_task(root: Path, work: Path, task: str, track: Path, path: Path) -> dict:
    source_path = work / "sources.json"
    source = read_json(source_path)
    source_sha = sha256(source_path)
    official_poses = OFFICIAL_DATA / task / "poses.json"
    archive, reference_bytes = verify_official_raw(task, source)

    poses_path = track / "poses.json"
    run_path = track / "run.json"
    run = read_json(run_path)
    camera = read_json(poses_path)
    trajectory = read_json(path)
    asset = reconstruction_source(work)
    asset_task = "/".join(asset.parts[-4:-1])
    inputs = tracking_inputs(work)
    if (
        source["task"] != task
        or source["version"] != work.name
        or camera["inputs"] != inputs
        or trajectory["sources_sha256"] != source_sha
        or run["poses_sha256"] != trajectory["tracking_poses_sha256"]
        or sha256(poses_path) != run["poses_sha256"]
        or trajectory["tracking_run"] != track.name
        or camera["lost_frames"]
        or len(camera["poses_cam"]) != source["frame_count"]
        or camera["inputs"]["mesh_sha256"] != trajectory["mesh_sha256"]
        or trajectory["sampling_hz"] != 3
    ):
        raise ValueError("Source, track or trajectory mismatch")
    if trajectory.get("mesh_source_sha256") != inputs.get("mesh_source_sha256"):
        raise ValueError("Trajectory references another shared asset source")
    registration_frame = camera.get("registration_frame", 0)
    if (
        not isinstance(registration_frame, int)
        or not 0 <= registration_frame < source["frame_count"]
    ):
        raise ValueError(f"Invalid registration frame in {poses_path}")
    if registration_frame and sha256(
        work / "demo/masks" / f"frame_{registration_frame:04d}.png"
    ) != camera.get("registration_mask_sha256"):
        raise ValueError(f"Registration mask changed for {poses_path}")
    asset_archive = archive
    if asset != work:
        asset_archive, _ = verify_official_raw(
            asset_task, read_json(asset / "sources.json")
        )
    calibration = (
        HAMMER_CALIBRATION
        if task == HAMMER and work.name == "v1"
        else work / "calibration/offline.json"
    )
    if (
        sha256(calibration) != trajectory["calibration_sha256"]
        or read_json(calibration) != trajectory["calibration"]
    ):
        raise ValueError("Calibration changed after trajectory export")
    check_world_frame(trajectory, camera)

    replay_check = None
    replay_hashes = run.get("replay_sha256")
    if replay_hashes is None:
        replay_check = work / "tracking_checks" / f"{track.name}.json"
        proof = read_json(replay_check)
        renderer_digest = proof["renderer_sha256"]
        if (
            proof["method"] != "re-rendered_and_compared"
            or proof["poses_sha256"] != run["poses_sha256"]
            or len(renderer_digest) != 64
            or any(char not in "0123456789abcdef" for char in renderer_digest)
        ):
            raise ValueError(f"Inconsistent replay attestation: {replay_check}")
        replay_hashes = proof["replay_sha256"]
    if replay_digests(track, camera) != replay_hashes:
        raise ValueError(f"Replay differs from its recorded hashes: {track}")

    movie = track / "reprojection.mp4"
    if video_frames(movie) != source["frame_count"]:
        raise ValueError(f"Missing replay frames: {movie}")
    rows = json.loads((track / "reprojection.json").read_text())
    if len(rows) != source["frame_count"] or any(
        row["frame"] != i or row["loss"] for i, row in enumerate(rows)
    ):
        raise ValueError("Incomplete reprojection checks")
    replay_keyframes = [
        track / f"frame_{i:04d}.png"
        for i in (0, camera["lift_frame"], source["frame_count"] - 1)
    ]
    tool = asset / "mesh/mesh_handle_frame/mesh_handle_frame_decomposed.urdf"
    grasp = asset / "mesh/grasp_box.json"
    evaluation = resolve_inputs(
        task, object_urdf=tool, grasp_box=grasp, trajectory_path=path, z_offset=0
    )
    box = read_json(grasp)
    orbit = asset / "orbit"
    orbit_record = orbit / "orbit.json"
    if "orbit_inputs_sha256" in box:
        names, _, _ = check_orbit(orbit)
        if (
            sha256(orbit_record) != box["orbit_record_sha256"]
            or orbit_input_digests(orbit, names) != box["orbit_inputs_sha256"]
        ):
            raise ValueError(
                f"Part geometry references different orbit inputs: {grasp}"
            )
    reconstruction = asset / "reconstruction/reconstruction.json"
    official = resolve_inputs(task, z_offset=0)
    reference = np.asarray(json.loads(reference_bytes))
    robot = np.asarray(trajectory["poses_robot"])
    if reference.shape != robot.shape:
        raise ValueError(f"Official pose count or format differs: {official_poses}")
    position_mm = np.linalg.norm(robot[:, :3] - reference[:, :3], axis=1) * 1000
    relative = Rotation.from_quat(reference[:, 3:]).inv() * Rotation.from_quat(
        robot[:, 3:]
    )
    angle_deg = np.rad2deg(relative.magnitude())
    tool_x_deg = np.rad2deg(np.arccos(np.clip(relative.as_matrix()[:, 0, 0], -1, 1)))
    mesh = Path(evaluation.visual_mesh.path)
    reference_mesh = Path(official.visual_mesh.path)
    comparison_fit = (
        compare_in_official_tool_frame(mesh, reference_mesh, robot, reference)
        if "reference_urdf" not in box
        else None
    )

    record = partial(file_record, root)
    return {
        "status": "verified",
        "version": work.name,
        "asset_task": asset_task,
        "asset_version": asset.name,
        "official_mesh_used_as_asset_frame_reference": "reference_urdf" in box,
        "comparison_only_frame_fit": comparison_fit,
        "frame_count": source["frame_count"],
        "goal_count": len(evaluation.goals),
        "first_goal_frame": trajectory["goal_frames"][0],
        "official_goal_count": len(official.goals),
        "position_mm_start_median_last": [
            float(position_mm[0]),
            float(np.median(position_mm)),
            float(position_mm[-1]),
        ],
        "angle_deg_start_median_last": [
            float(angle_deg[0]),
            float(np.median(angle_deg)),
            float(angle_deg[-1]),
        ],
        "tool_x_deg_start_median_last": [
            float(tool_x_deg[0]),
            float(np.median(tool_x_deg)),
            float(tool_x_deg[-1]),
        ],
        "reprojection_iou_median": float(np.median([row["iou"] for row in rows])),
        "reprojection_depth_mm_median": float(
            np.median([row["median_abs_z_mm"] for row in rows])
        ),
        "table_z_world_m": trajectory["calibration"]["table_z_world_m"],
        "table_normal_tilt_deg": trajectory["calibration"].get("table_normal_tilt_deg"),
        "box_size_m": box["size_m"],
        "box_center_H_m": box["center_m"],
        "box_axes_H": box.get("R_H_box", np.eye(3).tolist()),
        "official_box_size_m": [scale * 0.04 for scale in official.policy_scale],
        "collision_parts": len(evaluation.collision_meshes),
        "official_collision_parts": len(official.collision_meshes),
        "mesh_mass_kg": tool_mass_kg(tool),
        "official_mesh_mass_kg": tool_mass_kg(Path(official.object_urdf.path)),
        "extrinsic_status": trajectory["calibration"]["extrinsic_status"],
        "bake_view_size_px": read_json(reconstruction).get("bake_view_size_px", 1024),
        "render_batch_size": camera["foundationpose"].get("render_batch_size"),
        "registration_frame": registration_frame,
        "files": {
            "raw_archive": record(archive),
            "source_manifest": record(source_path),
            "segmentation": record(work / "demo/masks/segment.json"),
            "reconstruction": record(reconstruction),
            **(
                {
                    "mesh_source": record(work / "mesh_source.json"),
                    "asset_source_manifest": record(asset / "sources.json"),
                    "asset_raw_archive": record(asset_archive),
                }
                if asset != work
                else {}
            ),
            "tool": record(tool),
            "mesh": record(mesh),
            "texture": [
                record(mesh.with_name(name))
                for name in ("material.mtl", "material_0.png")
            ],
            "collision": [
                record(Path(part.path)) for part in evaluation.collision_meshes
            ],
            "grasp_box": record(grasp),
            "orbit": record(orbit_record),
            "tracking_run": record(run_path),
            "tracking": record(poses_path),
            **({"replay_attestation": record(replay_check)} if replay_check else {}),
            "reprojection": record(track / "reprojection.json"),
            "replay": record(movie),
            "replay_keyframes": [record(frame) for frame in replay_keyframes],
            "calibration": record(calibration),
            "trajectory": record(path),
            "official_poses": record(official_poses),
            "official_trajectory": record(OFFICIAL_TRAJECTORIES / f"{task}.json"),
            "official_tool": record(Path(official.object_urdf.path)),
            "official_visual_mesh": record(reference_mesh),
            "official_grasp_scales": record(Path(official.grasp_box.path)),
            "simulation_table": record(Path(evaluation.table_urdf.path)),
        },
    }


def audit(root: Path, tasks: list[str], version: str, versions: dict) -> dict:
    results = {}
    for task in tasks:
        work = (
            root
            / "B/derived"
            / task
            / versions.get(task, "v1" if task == HAMMER else version)
        )
        track = (
            work
            / "tracking"
            / ("fp-03" if task == HAMMER and work.name == "v1" else TRACKING_RUN)
        )
        path = work / "trajectories" / f"{TRAJECTORY_RUN}.json"
        if not work.exists():
            results[task] = {"status": "not_started"}
            continue
        try:
            if not path.is_file():
                poses = track / "poses.json"
                result = {
                    "status": "incomplete",
                    "version": work.name,
                    "files": present_artifacts(root, work, track, path),
                    "published_stages": [
                        name
                        for name in (
                            "demo",
                            "demo/masks",
                            "reconstruction",
                            "orbit",
                            "mesh",
                            "mesh_source.json",
                            "tracking",
                        )
                        if (work / name).exists()
                    ],
                }
                if poses.is_file():
                    losses = read_json(poses)["lost_frames"]
                    result["tracking_lost_frames"] = len(losses)
                    if losses:
                        result["first_tracking_loss"] = losses[0]
                        result["status"] = "failed"
                results[task] = result
                continue
            results[task] = verify_task(root, work, task, track, path)
        except (
            AssertionError,
            *ARCHIVE_ERRORS,
            OSError,
            KeyError,
            TypeError,
            IndexError,
            subprocess.CalledProcessError,
        ) as error:
            results[task] = {
                "status": "failed",
                "version": work.name,
                "reason": str(error),
                "files": present_artifacts(root, work, track, path),
            }
    return {
        "phase": "B",
        "complete": set(results) == set(TASKS)
        and all(
            row["status"] == "verified"
            and (
                not row["official_mesh_used_as_asset_frame_reference"]
                or (row["asset_task"], row["asset_version"]) == (HAMMER, "v1")
            )
            for row in results.values()
        ),
        "tasks": results,
    }


def visual_rejections(extra: Path | None) -> dict:
    sources = [RECORDED_REJECTIONS]
    if extra is not None and extra.resolve() != RECORDED_REJECTIONS:
        sources.append(extra)
    result = {}
    for path in sources:
        for task, versions in read_json(path).items():
            if task not in TASKS or not isinstance(versions, dict):
                raise ValueError(
                    f"{path}: expected known tasks with versioned visual rejections"
                )
            for version, reason in versions.items():
                if (
                    version in ("", ".", "..")
                    or Path(version).name != version
                    or not isinstance(reason, str)
                    or not reason.strip()
                ):
                    raise ValueError(
                        f"{path}: expected a version name and reason for {task}"
                    )
                result.setdefault(task, {}).setdefault(version, reason)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=WORK_ROOT)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument(
        "--version-map", type=Path, help="JSON task-to-version overrides."
    )
    parser.add_argument(
        "--visual-rejections",
        type=Path,
        help="Additional task-to-version-to-reason exclusions from visual review.",
    )
    parser.add_argument("--task", action="append", choices=TASKS)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--publish", metavar="DATASET_VERSION")
    output.add_argument("--snapshot", metavar="AUDIT_VERSION")
    args = parser.parse_args()
    try:
        versions = read_json(args.version_map) if args.version_map else {}
        rejections = visual_rejections(args.visual_rejections)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if versions.keys() - set(TASKS):
        parser.error("Version map must be an object keyed by known DexToolBench tasks")
    names = [args.version, *versions.values()]
    label = args.publish if args.publish is not None else args.snapshot
    if label is not None:
        names.append(label)
    for name in names:
        if (
            not isinstance(name, str)
            or name in ("", ".", "..")
            or Path(name).name != name
        ):
            parser.error("Expected a single version directory name")
    root = args.root.absolute()
    folder = "datasets" if args.publish is not None else "audits"
    path = root / "B" / folder / f"{label}.json" if label is not None else None
    if path is not None and (path.exists() or path.is_symlink()):
        parser.error(f"Dataset version already exists: {path}")
    report = audit(root, args.task or TASKS, args.version, versions)
    for task, row in report["tasks"].items():
        if row["status"] != "verified":
            continue
        reason = rejections.get(task, {}).get(row["version"])
        asset_reason = rejections.get(row["asset_task"], {}).get(row["asset_version"])
        if reason or asset_reason:
            row.update(
                status="failed_visual_review",
                structural_checks="verified",
                reason=reason or f"Referenced asset: {asset_reason}",
            )
            report["complete"] = False
    if path is None:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if args.publish is not None and not report["complete"]:
        parser.error(
            "B dataset is incomplete. Run without --publish to inspect the audit."
        )
    try:
        check_output(path, root / "B/derived")
        version_field = (
            "dataset_version" if args.publish is not None else "audit_version"
        )
        write_new_json(path, {version_field: label, **report})
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(path)


if __name__ == "__main__":
    main()
