"""Audit the released DexToolBench data used as Issue 09's official comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

import numpy as np
from PIL import Image

from dextoolbench.data_paths import (
    OFFICIAL_ARCHIVES,
    OFFICIAL_DATA,
    OFFICIAL_TRAJECTORIES,
    REPO,
)
from dextoolbench.eval_inputs import InputFile, _pose, _tool_meshes, _vector
from dextoolbench.mesh_geometry import OBJECT_BASE_SIZE_M
from dextoolbench.prepare_sources import TASKS, inspect_demo, sha256

ASSETS = REPO / "assets/urdf/dextoolbench"
DOWNLOADS = Path(__file__).with_name("09-sources.tsv")


def archive_digest(archive: Path, source: Path, expected_size: int) -> dict:
    if archive.stat().st_size != expected_size:
        raise ValueError(f"Unexpected ZIP size: {archive}")
    digests = {}
    with ZipFile(archive) as zipped:
        for info in zipped.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            if (
                len(parts) < 2
                or parts[0] != source.name
                or any(part in ("", ".", "..") for part in parts)
                or "\\" in info.filename
            ):
                raise ValueError(f"Unexpected archive member: {info.filename}")
            name = "/".join(parts[1:])
            if name in digests:
                raise ValueError(f"Duplicate archive member: {info.filename}")
            target = source / name
            if (
                not target.is_file()
                or target.resolve() != target
                or target.stat().st_size != info.file_size
            ):
                raise ValueError(f"Missing, linked, or truncated raw file: {target}")
            with zipped.open(info) as member:
                hasher = hashlib.sha256()
                for chunk in iter(lambda: member.read(1024 * 1024), b""):
                    hasher.update(chunk)
                digest = hasher.hexdigest()
            if sha256(target) != digest:
                raise ValueError(f"Official raw file differs from ZIP: {target}")
            digests[name] = digest
    unpacked = {
        p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()
    }
    if unpacked != digests.keys():
        raise ValueError(
            f"Extra files in {source}: {sorted(unpacked - digests.keys())}"
        )
    tree = "\n".join(f"{digests[name]}  {name}" for name in sorted(digests)) + "\n"
    return {
        "sha256": sha256(archive),
        "files": len(digests),
        "raw_tree_sha256": hashlib.sha256(tree.encode()).hexdigest(),
    }


def compare_trajectory(source: Path, task: str, frame_count: int) -> dict:
    poses = json.loads((source / "poses.json").read_text())
    robot = np.asarray(poses, dtype=float)
    if robot.shape != (frame_count, 7) or not np.isfinite(robot).all():
        raise ValueError(f"Expected one finite pose per raw frame: {source}")
    if not np.allclose(np.linalg.norm(robot[:, 3:], axis=1), 1.0, atol=1e-5):
        raise ValueError(f"Non-unit official quaternion: {source}")
    trajectory = json.loads((OFFICIAL_TRAJECTORIES / f"{task}.json").read_text())
    world = robot.copy()
    world[:, 1] += 0.8
    selected = np.asarray(trajectory["goals"])
    matches = np.all(world[:, None, :] == selected[None, :, :], axis=2)
    source_frames = [
        np.flatnonzero(matches[:, index]).tolist() for index in range(len(selected))
    ]
    indices = [frames[0] for frames in source_frames] if all(source_frames) else []
    deltas = np.diff(indices)
    hits = np.flatnonzero(robot[:, 2] >= 0.65)
    default_frames = list(range(int(hits[0]), frame_count, 10)) if len(hits) else []
    start = np.asarray(trajectory["start_pose"])
    first_matches = bool(np.array_equal(world[0], start))
    default_goals = world[default_frames]
    start_translation = start[:3] - world[0, :3]
    translated_goals = default_goals.copy()
    translated_goals[:, :3] += start_translation
    uniform_shift = (
        bool(np.any(np.abs(start_translation) > 1e-12))
        and np.array_equal(start[3:], world[0, 3:])
        and translated_goals.shape == selected.shape
        and bool(
            np.allclose(translated_goals[:, :3], selected[:, :3], rtol=0, atol=1e-12)
        )
        and np.array_equal(translated_goals[:, 3:], selected[:, 3:])
    )
    return {
        "pose_count": len(robot),
        "poses_sha256": sha256(source / "poses.json"),
        "expected_first_goal_frame": default_frames[0] if default_frames else None,
        "expected_goal_count": len(default_frames),
        "shipped_start_equals_raw_frame_0_plus_world_offset": first_matches,
        "shipped_equals_default_processing": first_matches
        and bool(np.array_equal(default_goals, selected)),
        "shipped_matches_default_with_uniform_start_translation": bool(uniform_shift),
        "shipped_start_translation_from_raw_world_m": start_translation.tolist(),
        "shipped_first_goal_frame": indices[0] if indices else None,
        "shipped_last_goal_frame": indices[-1] if indices else None,
        "shipped_frame_steps": sorted(set(deltas.tolist())),
        "shipped_goals_without_exact_source_pose": [
            i + 1 for i, frames in enumerate(source_frames) if not frames
        ],
        "shipped_goals_with_ambiguous_source_frames": [
            i + 1 for i, frames in enumerate(source_frames) if len(frames) > 1
        ],
    }


def inspect_mask_sequence(
    source: Path, frame_count: int, shape: list[int]
) -> list[int]:
    masks = sorted((source / "masks").glob("*.png"))
    if [p.stem for p in masks] != [f"frame_{i:04d}" for i in range(frame_count)]:
        raise ValueError(f"Mask frame IDs disagree with RGB-D: {source}")
    empty = []
    for frame, mask in enumerate(masks):
        with Image.open(mask) as image:
            if image.format != "PNG" or image.size != tuple(shape):
                raise ValueError(
                    f"Mask dimensions or format disagree with the demo: {mask}"
                )
            if image.convert("L").getbbox() is None:
                empty.append(frame)
    return empty


def audit_task(task: str, origin: dict[str, str]) -> dict:
    from dextoolbench import objects

    category, instance, _ = task.split("/")
    archive = OFFICIAL_ARCHIVES / "dextoolbench/data" / f"{task}.zip"
    source = OFFICIAL_DATA / task
    obj = objects.NAME_TO_OBJECT[instance]
    collision_urdf = InputFile.read(obj.decomposed_urdf_path)
    visual_mesh, collision_meshes = _tool_meshes(obj.decomposed_urdf_path, instance)
    box_path = Path(objects.__file__)
    policy_scale = _vector(list(obj.scale), 3, f"{box_path}: {instance} scale")
    if any(value <= 0 for value in policy_scale):
        raise ValueError(
            f"{box_path}: expected positive grasp box scales for {instance}"
        )

    sequence = InputFile.read(OFFICIAL_TRAJECTORIES / f"{task}.json")
    data = sequence.json_object()
    _pose(data.get("start_pose"), f"{sequence.path}: start_pose")
    goals = data.get("goals")
    if not isinstance(goals, list) or not goals:
        raise ValueError(f"{sequence.path}: expected nonempty goals")
    for i, goal in enumerate(goals):
        _pose(goal, f"{sequence.path}: goals[{i}]")

    canonical = ASSETS / category / instance / f"{instance}.urdf"
    task_scene = ASSETS / "environments" / f"{task}.urdf"
    if ET.parse(canonical).getroot().get("name") != instance:
        raise ValueError(
            f"Canonical URDF name disagrees with object instance: {canonical}"
        )
    scene_xml = ET.parse(task_scene).getroot()
    if scene_xml.tag != "robot" or scene_xml.find("./link") is None:
        raise ValueError(f"Invalid scene URDF: {task_scene}")
    official_archive = {
        "url": origin["url"],
        "bytes": int(origin["bytes"]),
        "release_etag": origin["etag"],
    }
    official_trajectory = {
        "goal_count": len(goals),
        "sha256": sequence.sha256,
    }
    report = {
        "task": task,
        "official_archive": official_archive,
        "asset": {
            "canonical_urdf_sha256": sha256(canonical),
            "collision_urdf_sha256": collision_urdf.sha256,
            "visual_mesh_sha256": visual_mesh.sha256,
            "collision_meshes": [part.sha256 for part in collision_meshes],
        },
        "grasp_box": {
            "size_m": [round(x * OBJECT_BASE_SIZE_M, 9) for x in policy_scale],
            "policy_scale": policy_scale,
            "source": f"NAME_TO_OBJECT[{instance}].scale",
            "objects_py_sha256": sha256(box_path),
        },
        "task_scene": {
            "path": task_scene.relative_to(REPO).as_posix(),
            "sha256": sha256(task_scene),
            "name": scene_xml.get("name"),
            "collision_elements": len(scene_xml.findall(".//collision")),
        },
        "official_trajectory": official_trajectory,
    }
    missing = [
        p.relative_to(REPO).as_posix() for p in (archive, source) if not p.exists()
    ]
    if missing:
        return {**report, "status": "missing_official_input", "missing": missing}
    try:
        origin_audit = archive_digest(archive, source, int(origin["bytes"]))
        demo = inspect_demo(source)
        empty_masks = inspect_mask_sequence(
            source, demo["frame_count"], demo["size_wh"]
        )
        comparison = compare_trajectory(source, task, demo["frame_count"])
    except (OSError, ValueError, BadZipFile, ZlibError) as error:
        return {**report, "status": "invalid_official_input", "error": str(error)}
    return {
        **report,
        "official_archive": {**official_archive, **origin_audit},
        "rgbd": {
            "frame_count": demo["frame_count"],
            "size_wh": demo["size_wh"],
            "depth_unit": demo["depth_unit"],
            "K": demo["K"],
            "empty_official_mask_frames": empty_masks,
        },
        "official_trajectory": {**official_trajectory, **comparison},
        "status": "verified_official_input",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", action="append", choices=TASKS, help="Limit audit to these tasks."
    )
    args = parser.parse_args()
    tasks = args.task or TASKS
    with DOWNLOADS.open() as table:
        urls = {
            r["task"]: r
            for r in csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE)
        }
    results = []
    for task in dict.fromkeys(tasks):
        try:
            results.append(audit_task(task, urls[task]))
        except (OSError, KeyError, ValueError, ET.ParseError) as error:
            results.append(
                {"task": task, "status": "invalid_official_asset", "error": str(error)}
            )
    print(
        json.dumps(
            {
                "categories": len({task.split("/")[0] for task in tasks}),
                "instances": len({"/".join(task.split("/")[:2]) for task in tasks}),
                "tasks": results,
            },
            indent=2,
        )
    )
    if any(report["status"] != "verified_official_input" for report in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
