"""Run the B-phase stages for one official RGB-D demonstration."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from dextoolbench.data_paths import OFFICIAL_DATA, REPO, WORK_ROOT, check_output
from dextoolbench.prepare_sources import TASKS, prepare_demo, sha256
from dextoolbench.reconstruct_mesh import (
    check_orbit,
    orbit_input_digests,
    verify_object,
)
from dextoolbench.target_trajectory import export_trajectory
from dextoolbench.track_poses import (
    mesh_source_record,
    reconstruction_source,
    tracking_inputs,
)

HAMMER = "hammer/claw_hammer/swing_down"
HAMMER_CALIBRATION = REPO / "dextoolbench/calibration/claw_hammer_swing_down.json"
PROMPTS = REPO / "dextoolbench/prompts/issue09"
DEFAULT_VERSION = "b09-v1"
TRACKING_RUN = "fp-01"
TRAJECTORY_RUN = "world-01"


def read_json(path: Path) -> dict:
    record = json.loads(path.read_text())
    if not isinstance(record, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return record


def write_new_json(path: Path, record: dict) -> None:
    if path.parent.resolve() != path.parent.absolute():
        raise ValueError(f"Linked output directory: {path.parent}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        draft = Path(tmp) / path.name
        draft.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        os.link(draft, path)


def calibration_for(work: Path, roi: list[int]) -> dict:
    """Measure the visible support from raw depth in the retained offline frame."""
    reference = read_json(HAMMER_CALIBRATION)
    manifest = work / "sources.json"
    source = read_json(manifest)
    depth_path = work / "demo/depth/frame_0000.png"
    depth_sha = sha256(depth_path)
    if source["sha256"]["depth/frame_0000.png"] != depth_sha:
        raise ValueError(f"Changed depth: {depth_path}")
    depth = np.asarray(Image.open(depth_path), dtype=float) / 1000
    height, width = depth.shape
    left, top, right, bottom = roi
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"Support ROI outside first frame: {roi}")
    v, u = np.mgrid[top:bottom, left:right]
    z = depth[v, u]
    valid = z > 0
    if np.count_nonzero(valid) < 30:
        raise ValueError(f"Insufficient valid support depth: {roi}")
    rays = np.column_stack((u[valid], v[valid], np.ones(np.count_nonzero(valid))))
    points = rays @ np.linalg.inv(source["K"]).T * z[valid, None]
    world_from_camera = np.asarray(reference["T_W_R"]) @ reference["T_R_C"]
    heights = points @ world_from_camera[2, :3] + world_from_camera[2, 3]
    normal = np.linalg.svd(points - points.mean(0), full_matrices=False)[2][-1]
    tilt = np.rad2deg(np.arccos(np.clip(abs(normal @ world_from_camera[2, :3]), 0, 1)))
    return {
        **reference,
        "task": source["task"],
        "sources_sha256": sha256(manifest),
        "table_source": "Median world z of first-frame depth in the selected support ROI. Right and bottom boundaries are exclusive.",
        "table_depth_sha256": depth_sha,
        "table_roi_xyxy_px": roi,
        "table_z_world_m": float(np.median(heights)),
        "table_height_p05_p95_m": np.percentile(heights, [5, 95]).tolist(),
        "table_normal_tilt_deg": float(tilt),
        "table_valid_depth_pixels": len(heights),
    }


def reuse_visual_steps(
    root: Path, task: str, version: str, previous_version: str
) -> Path:
    """Reuse independent masks and reconstruction when revising part labels."""
    if version == previous_version:
        raise ValueError("Select a new output version for reusing visual steps")
    if not (root / "B/derived" / task / previous_version / "sources.json").is_file():
        raise FileNotFoundError(f"Missing prior version of {task}: {previous_version}")
    previous = prepare_demo(OFFICIAL_DATA, root, task, previous_version)
    work = previous.with_name(version)
    previous_manifest = previous / "sources.json"
    check_output(work, OFFICIAL_DATA)
    if work.exists() or work.resolve() != work:
        raise FileExistsError(f"Existing or linked visual results: {work}")
    segmentation = verify_object(previous / "demo")
    old_segmentation = previous / "demo/masks/segment.json"
    reconstruction = previous / "reconstruction/reconstruction.json"
    stages = ["demo/masks"]
    if reconstruction.is_file():
        model = read_json(reconstruction)
        mesh = previous / "reconstruction/mesh/mesh.obj"
        if model["segmentation_sha256"] != sha256(old_segmentation) or model[
            "mesh_sha256"
        ] != sha256(mesh):
            raise ValueError(f"Reconstruction inputs changed: {reconstruction}")
        stages.append("reconstruction")
    if (previous / "orbit/orbit.json").is_file():
        orbit = read_json(previous / "orbit/orbit.json")
        if (
            "reconstruction" not in stages
            or orbit["mesh_sha256"] != model["mesh_sha256"]
        ):
            raise ValueError(
                f"Orbit does not reference the earlier reconstruction: {previous}"
            )
        names, _, _ = check_orbit(previous / "orbit")
        orbit_hashes = orbit_input_digests(previous / "orbit", names)
        stages.append("orbit")

    with TemporaryDirectory(dir=work.parent) as temporary:
        staged = prepare_demo(OFFICIAL_DATA, Path(temporary), task, version)
        manifest = staged / "sources.json"
        source = read_json(manifest)
        if source["sha256"] != read_json(previous_manifest)["sha256"]:
            raise ValueError(f"RGB-D sources differ between {previous} and {work}")
        source["output"] = str(work)
        manifest.write_text(json.dumps(source, indent=2, allow_nan=False) + "\n")
        for name in stages:
            original = previous / name
            if any(path.is_symlink() for path in (original, *original.rglob("*"))):
                raise ValueError(f"Linked prior visual results: {original}")
            shutil.copytree(original, staged / name)
        segment = staged / "demo/masks/segment.json"
        segment.write_text(
            json.dumps(
                {
                    **segmentation,
                    "sources_sha256": sha256(manifest),
                    "previous_version": previous_version,
                    "previous_sources_sha256": sha256(previous_manifest),
                    "previous_segmentation_sha256": sha256(old_segmentation),
                },
                indent=2,
            )
            + "\n"
        )
        if "reconstruction" in stages:
            (staged / "reconstruction/reconstruction.json").write_text(
                json.dumps(
                    {
                        **model,
                        "segmentation_sha256": sha256(segment),
                        "previous_version": previous_version,
                        "previous_reconstruction_sha256": sha256(reconstruction),
                    },
                    indent=2,
                )
                + "\n"
            )
        if "orbit" in stages:
            if orbit_input_digests(staged / "orbit", names) != orbit_hashes:
                raise ValueError(f"Orbit changed while copying: {previous}")
            (staged / "orbit/orbit.json").write_text(
                json.dumps(
                    {
                        **orbit,
                        "inputs_sha256": orbit_hashes,
                        "previous_orbit_sha256": sha256(previous / "orbit/orbit.json"),
                    },
                    indent=2,
                )
                + "\n"
            )
        staged.rename(work)
    return work


def reprocess(
    root: Path,
    task: str,
    version: str,
    prompt_path: Path,
    stage: str,
    donor: Path | None,
    bake_view_size: int,
    render_batch_size: int | None,
) -> None:
    work = root / "B/derived" / task / version
    check_output(work, root / "B/datasets")
    if work.resolve() != work.absolute():
        raise ValueError(f"Linked work directory: {work}")
    prompts = read_json(prompt_path)
    if prompts["task"] != task:
        raise ValueError(f"{prompt_path}: expected {task}")
    first_rgb = prompts.get("first_rgb_file", "frame_0000.jpg")
    if first_rgb not in ("frame_0000.jpg", "frame_0000.png"):
        raise ValueError(f"Expected a first-frame RGB file: {first_rgb}")
    if "first_rgb_sha256" in prompts and (
        sha256(OFFICIAL_DATA / task / "rgb" / first_rgb) != prompts["first_rgb_sha256"]
    ):
        raise ValueError(f"{prompt_path}: prompts apply to different first-frame bytes")
    common = ["--task", task, "--version", version, "--root", str(root)]

    if stage == "parts" and donor is not None:
        asset = work / "mesh_source.json"
        if not (work / "demo/masks/segment.json").is_file() or (work / "mesh").exists():
            raise ValueError(
                "Prepare independent demo masks and use an empty mesh destination"
            )
        if reconstruction_source(donor) != donor:
            raise ValueError(f"Expected a reconstructed donor: {donor}")
        donor_inputs = tracking_inputs(donor)
        if (
            donor == work
            or donor_inputs["task"].rsplit("/", 1)[0] != task.rsplit("/", 1)[0]
        ):
            raise ValueError(
                f"Expected a different demo of the same tool instance: {donor}"
            )
        if asset.exists():
            if reconstruction_source(work) != donor:
                raise ValueError(f"Different asset source: {asset}")
        else:
            write_new_json(asset, mesh_source_record(donor))
        return

    if stage in ("vision", "parts"):
        if stage == "parts" and "orbit_first_rgb_sha256" in prompts:
            orbit_first_rgb = work / "orbit/rgb/frame_0000.png"
            if sha256(orbit_first_rgb) != prompts["orbit_first_rgb_sha256"]:
                raise ValueError(
                    f"{prompt_path}: part prompts apply to a different orbit"
                )
        steps = ("object", "reconstruct", "render") if stage == "vision" else ("parts",)
        if donor is not None:
            steps = ("object",)
        stage_dirs = {
            "object": "demo/masks",
            "reconstruct": "reconstruction",
            "render": "orbit",
            "parts": "mesh",
        }
        for step in steps:
            output = work / stage_dirs[step]
            if not output.exists():
                options = (
                    ["--bake-view-size", str(bake_view_size)]
                    if step == "reconstruct"
                    else []
                )
                subprocess.run(
                    [
                        REPO / "scripts/mesh.sh",
                        step,
                        *common,
                        "--prompts",
                        prompt_path,
                        *options,
                    ],
                    check=True,
                )
            if (
                step == "reconstruct"
                and read_json(output / "reconstruction.json").get(
                    "bake_view_size_px", 1024
                )
                != bake_view_size
            ):
                raise ValueError(
                    f"Different bake-view resolution used in {output}. Select a new version."
                )
            if step == "parts":
                box = read_json(output / "grasp_box.json")
                if box.get("parts_method", "sam2") != prompts.get(
                    "parts_method", "sam2"
                ) or ("reference_urdf" in box) != prompts.get(
                    "align_to_official", False
                ):
                    raise ValueError(
                        f"Different part-processing method or frame used in {output}. Select a new version."
                    )
            for part in {"object": ("object",), "parts": ("handle", "head")}.get(
                step, ()
            ):
                masks = output if part == "object" else output / f"{part}_masks"
                if (
                    read_json(masks / "segment.json")["points_xy_label"]
                    != prompts[part]
                ):
                    raise ValueError(
                        f"Different prompts used for {masks}. Select a new version."
                    )
        return

    if stage == "track":
        options = (
            ["--render-batch-size", str(render_batch_size)] if render_batch_size else []
        )
        subprocess.run(
            [
                REPO / "scripts/track_poses.sh",
                *common,
                "--run",
                TRACKING_RUN,
                "--lift-frame",
                str(prompts["lift_frame"]),
                "--registration-frame",
                str(prompts.get("registration_frame", 0)),
                "--tracking-iterations",
                str(prompts.get("tracking_iterations", 2)),
                "--registration-candidates",
                str(prompts.get("registration_candidates", 1)),
                *options,
            ],
            check=True,
        )
        return

    calibration = work / "calibration/offline.json"
    record = calibration_for(work, prompts["table_roi_xyxy_px"])
    if calibration.exists():
        if read_json(calibration) != record:
            raise ValueError(f"Different support evidence: {calibration}")
    else:
        write_new_json(calibration, record)
    print(
        export_trajectory(work / "tracking" / TRACKING_RUN, calibration, TRAJECTORY_RUN)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("vision", "fork-vision", "parts", "track", "export")
    )
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--root", type=Path, default=WORK_ROOT)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--asset-task", choices=TASKS)
    parser.add_argument("--asset-version")
    parser.add_argument(
        "--from-version",
        help="Version supplying independent visual steps for fork-vision.",
    )
    parser.add_argument("--bake-view-size", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--render-batch-size", type=int, choices=(32, 64, 128))
    args = parser.parse_args()
    for version in (args.version, args.asset_version, args.from_version):
        if version is not None and (
            version in ("", ".", "..") or Path(version).name != version
        ):
            parser.error("Expected a single version directory name")
    root = args.root.absolute()
    donor = None
    if args.asset_task:
        version = args.asset_version or (
            "v1" if args.asset_task == HAMMER else args.version
        )
        donor = root / "B/derived" / args.asset_task / version
    prompt_path = args.prompts or PROMPTS / f"{args.task}.json"
    try:
        if args.stage == "fork-vision":
            if not args.from_version:
                parser.error("fork-vision requires --from-version")
            print(reuse_visual_steps(root, args.task, args.version, args.from_version))
            return
        reprocess(
            root,
            args.task,
            args.version,
            prompt_path.resolve(),
            args.stage,
            donor,
            args.bake_view_size,
            args.render_batch_size,
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
