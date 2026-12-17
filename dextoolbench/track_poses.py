"""Track an independently reconstructed tool in the original optical frame."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import REPO, WORK_ROOT, check_output
from dextoolbench.mesh_geometry import is_rigid_transform, transform
from dextoolbench.prepare_sources import TASKS, inspect_demo, run_metadata, sha256
from dextoolbench.reconstruct_mesh import (
    FULL_MESH,
    read_first_frame,
    read_mask,
    read_rgbd,
    verify_object,
)

SETTINGS = {"seed": 0, "register_iterations": 5, "track_iterations": 2}
DEFAULT_TASK = "hammer/claw_hammer/swing_down"
REVISION = "75d331c71e5e2f94825a4eb4ecd5733be5a6d390"
WEIGHTS = {
    "2023-10-28-18-33-37/config.yml": "28a6ba94a33230ee5fc3c51939486281578b0972542bd9e38ca6123e75605686",
    "2023-10-28-18-33-37/model_best.pth": "774700586ddc435d408fc01c9809c43e151232936369dfbea0f0f964ba471d60",
    "2024-01-11-20-02-45/config.yml": "a79db4de3b95885dd5ae86833b37b8698a75dad81e87d1086cd50b2fcd8dda3f",
    "2024-01-11-20-02-45/model_best.pth": "81924d384bf5c26c646ee4783104982ae3d1e049c181c36641b6a7aeae494c26",
}


def replay_digests(directory: Path, poses: dict) -> dict[str, str]:
    frames = (0, poses["lift_frame"], len(poses["poses_cam"]) - 1)
    files = [
        "reprojection.json",
        "reprojection.mp4",
        *(f"frame_{i:04d}.png" for i in frames),
    ]
    return {name: sha256(directory / name) for name in files}


def _verify_mesh(work: Path, T_W_H: np.ndarray) -> dict:
    import trimesh
    from trimesh.visual import TextureVisuals

    original = work / "reconstruction/mesh"
    full = work / FULL_MESH
    materials = {}
    for name in ("material.mtl", "material_0.png"):
        materials[name] = sha256(full.with_name(name))
        if materials[name] != sha256(original / name):
            raise ValueError(f"Different mesh texture: {full.with_name(name)}")
    # The export transforms vertices in place. Topology and UVs must be identical.
    raw = trimesh.load_mesh(original / "mesh.obj", process=False)
    mesh = trimesh.load_mesh(full, process=False)
    if (
        not is_rigid_transform(T_W_H)
        or not np.array_equal(raw.faces, mesh.faces)
        or not isinstance(raw.visual, TextureVisuals)
        or not isinstance(mesh.visual, TextureVisuals)
        or not np.array_equal(raw.visual.uv, mesh.visual.uv)
        or raw.vertices.shape != mesh.vertices.shape
        or not np.allclose(
            raw.vertices, transform(T_W_H, mesh.vertices), atol=1e-6, rtol=0
        )
    ):
        raise ValueError(f"Expected full rigid mesh from this reconstruction: {full}")
    return materials


def mesh_source_record(work: Path) -> dict:
    """Fingerprint the donor version and all files consumed as the tool asset."""
    files = [
        work / "sources.json",
        work / "demo/masks/segment.json",
        work / "reconstruction/reconstruction.json",
        *sorted((work / "reconstruction/mesh").glob("*")),
        *sorted((work / FULL_MESH.parent).rglob("*")),
        work / "mesh/grasp_box.json",
    ]
    hashes = {}
    for path in files:
        if path.resolve() != path or path.is_symlink():
            raise ValueError(f"Linked asset input: {path}")
        if path.is_dir():
            continue
        hashes[str(path.relative_to(work))] = sha256(path)
    if str(FULL_MESH) not in hashes:
        raise ValueError(f"Missing full tool mesh in {work}")
    return {
        "task": "/".join(work.parts[-4:-1]),
        "version": work.name,
        "sha256": hashes,
    }


def reconstruction_source(work: Path) -> Path:
    """Resolve an independently reconstructed asset shared by the two demos."""
    work = work.absolute()
    asset = work / "mesh_source.json"
    if not asset.exists():
        return work
    if asset.is_symlink():
        raise ValueError(f"Linked reconstruction source record: {asset}")
    record = json.loads(asset.read_text())
    task = "/".join(work.parts[-4:-1])
    donor = work.parents[3] / record["task"] / record["version"]
    if (
        donor == work
        or donor.resolve() != donor
        or record["task"] not in TASKS
        or record["task"].rsplit("/", 1)[0] != task.rsplit("/", 1)[0]
        or record["version"] in ("", ".", "..")
        or Path(record["version"]).name != record["version"]
        or donor.joinpath("mesh_source.json").exists()
        or (work / "mesh").exists()
    ):
        raise ValueError(
            f"Expected a reconstructed asset of the same tool instance: {asset}"
        )
    if mesh_source_record(donor) != record:
        raise ValueError(f"Changed asset in its reconstruction source: {donor}")
    return donor


def tracking_inputs(work: Path) -> dict:
    """Verify the working frames against the manifest without reading reference poses."""
    work = work.absolute()
    for folder in ("demo", "mesh", "reconstruction"):
        root = work / folder
        for path in (root, *root.rglob("*")):
            if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
                raise ValueError(f"Linked tracking input: {path}")
    sources = json.loads((work / "sources.json").read_text())
    raw = inspect_demo(work / "demo")
    for name, digest in raw["sha256"].items():
        if sources["sha256"].get(name) != digest:
            raise ValueError(f"Changed tracking input: {work / 'demo' / name}")
    task = "/".join(work.parts[-4:-1])
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}")
    raw.update(task=task, version=work.name, output=str(work.resolve()))
    del raw["source"]
    for key, value in raw.items():
        if sources.get(key) != value:
            raise ValueError(f"Inconsistent {key} in {work / 'sources.json'}")
    del raw["sha256"]
    masks = verify_object(work / "demo")
    segment = work / "demo/masks/segment.json"
    if masks["frame"] != raw["first_frame"] or masks["size_wh"] != raw["size_wh"]:
        raise ValueError(f"First mask frame or size differs: {segment}")
    inputs = {
        **raw,
        "sources_sha256": sha256(work / "sources.json"),
        "segmentation_sha256": sha256(segment),
        "initial_mask_sha256": masks["sha256"]["frame_0000.png"],
    }
    origin = reconstruction_source(work)
    if sources.get("stage") == "C":
        if origin != work:
            raise ValueError(
                "Local tracking requires a reconstruction of this recording"
            )
        # The box, collision shapes and visual mesh form one local asset. Bind
        # them to the track before any later export or visual inspection.
        hashes = mesh_source_record(work)["sha256"]
        for part in ("handle", "head"):
            relative = f"mesh/{part}_masks/segment.json"
            hashes[relative] = sha256(work / relative)
        inputs["local_asset_sha256"] = hashes
    if origin != work:
        donor_inputs = tracking_inputs(origin)
        return {
            **inputs,
            "tool_frame": donor_inputs["tool_frame"],
            "mesh_sha256": donor_inputs["mesh_sha256"],
            "material_sha256": donor_inputs["material_sha256"],
            "mesh_source_sha256": sha256(work / "mesh_source.json"),
            "mesh_source_task": donor_inputs["task"],
            "mesh_source_segmentation_sha256": donor_inputs["segmentation_sha256"],
        }
    reconstruction = work / "reconstruction/reconstruction.json"
    model = json.loads(reconstruction.read_text())
    _, mask, depth, _ = read_first_frame(work / "demo")
    for key, expected in {
        "frame": raw["first_frame"],
        "depth_unit": raw["depth_unit"],
        "depth_median_m": float(np.median(depth[mask & (depth > 0)])),
        "K_px": raw["K"],
        "segmentation_sha256": inputs["segmentation_sha256"],
        "mesh_sha256": sha256(work / "reconstruction/mesh/mesh.obj"),
    }.items():
        if model.get(key) != expected:
            raise ValueError(f"Inconsistent {key} in {reconstruction}")

    grasp = work / "mesh/grasp_box.json"
    box = json.loads(grasp.read_text())
    T_W_H = np.asarray(box["T_W_H"])
    head = np.asarray(box["head_center_W_m"]) - T_W_H[:3, 3]
    reference = box.get("reference_urdf")
    if (
        box["frame"] != "H"
        or box["mesh_sha256"] != sha256(work / FULL_MESH)
        or not (head @ T_W_H[:3, 0] > 0)
        or (reference is not None and reference != f"{work.parts[-3]}_decomposed.urdf")
    ):
        raise ValueError(f"Mesh or tool frame differs from {grasp}")
    return {
        **inputs,
        "tool_frame": box["frame"],
        "mesh_sha256": box["mesh_sha256"],
        "material_sha256": _verify_mesh(work, T_W_H),
    }


def _camera_pose(T: np.ndarray | None) -> list[float] | None:
    if T is None or not is_rigid_transform(T) or T[2, 3] <= 0:
        return None
    quat = Rotation.from_matrix(T[:3, :3]).as_quat()
    return T[:3, 3].tolist() + quat.tolist()


def track_frames(
    demo: Path,
    estimator,
    *,
    fps: float | None = None,
    capture: dict | None = None,
    registration_frame: int = 0,
    tracking_iterations: int = 2,
    registration_selector: Callable | None = None,
) -> dict:
    """Track in source order, preserving measured timestamps when available."""
    images = sorted((demo / "rgb").glob("*.png"))
    if capture is None:
        if fps is None or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Expected a positive finite nominal fps")
        timebase = {"source": "nominal_fps", "fps": fps}
        timestamps = [i / fps for i in range(len(images))]
    else:
        timebase = capture["timebase"]
        timestamps = capture["timestamps_s"]
        if (
            fps is not None
            or timebase.get("source") != "camera_capture"
            or len(timestamps) != len(images)
            or not timestamps
            or timestamps[0] != 0
            or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)
        ):
            raise ValueError(
                "Expected one measured capture timestamp per frame and no nominal fps"
            )
    K = np.loadtxt(demo / "cam_K.txt")
    if not 0 <= registration_frame < len(images):
        raise ValueError(f"Invalid registration frame: {registration_frame}")
    if tracking_iterations <= 0:
        raise ValueError("Expected at least one tracking refinement iteration")
    poses: list[list[float] | None] = [None] * len(images)
    losses = {}
    name = images[registration_frame].name
    rgb, depth = read_rgbd(demo, name)
    mask = read_mask(demo, name)
    T = None
    if np.count_nonzero(mask & (depth > 0)) >= 4:
        T = estimator.register(
            K=K,
            rgb=rgb,
            depth=depth,
            ob_mask=mask,
            iteration=SETTINGS["register_iterations"],
        )
    registration_review = None
    if (
        registration_selector is not None
        and T is not None
        and estimator.pose_last is not None
    ):
        T, registration_review = registration_selector(estimator, K, depth, mask, T)
    registration_state = estimator.pose_last
    if T is None or registration_state is None:
        losses[registration_frame] = "registration_failed"
    else:
        poses[registration_frame] = _camera_pose(T)
        if poses[registration_frame] is None:
            losses[registration_frame] = "invalid_camera_pose"

    forward = range(registration_frame + 1, len(images))
    backward = range(registration_frame - 1, -1, -1)
    for frames in (forward, backward):
        if not frames:
            continue
        # FoundationPose replaces pose_last on each step. Start each direction
        # with the same registered state in the centered mesh frame.
        estimator.pose_last = registration_state
        pose = poses[registration_frame]
        for i in frames:
            if pose is None:
                losses[i] = "no_tracking_state"
                continue
            rgb, depth = read_rgbd(demo, images[i].name)
            T = estimator.track_one(
                K=K, rgb=rgb, depth=depth, iteration=tracking_iterations
            )
            pose = poses[i] = _camera_pose(T)
            if pose is None:
                losses[i] = "invalid_camera_pose"
    return {
        "timebase": timebase,
        "timestamps_s": timestamps,
        "poses_cam": poses,
        "lost_frames": [{"frame": i, "reason": losses[i]} for i in sorted(losses)],
        **({"registration_review": registration_review} if registration_review else {}),
        **(
            {
                "registration_frame": registration_frame,
                "registration_mask_sha256": sha256(demo / "masks" / name),
            }
            if registration_frame
            else {}
        ),
    }


def _estimator(repo: Path, mesh_path: Path, scratch: Path):
    """Load the verified offline branch, without its GUI or calibration code."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    if (
        revision != REVISION
        or subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--"], cwd=repo, check=False
        ).returncode
    ):
        raise ValueError(f"Expected unmodified FoundationPose {REVISION} in {repo}")
    for name, digest in WEIGHTS.items():
        path = repo / "weights" / name
        if sha256(path) != digest:
            raise ValueError(f"Unexpected FoundationPose file: {path}")
    sys.path.insert(0, str(repo.resolve()))
    import nvdiffrast.torch as dr
    import trimesh
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor, set_seed

    logging.getLogger().setLevel(logging.WARNING)
    set_seed(SETTINGS["seed"])
    mesh = trimesh.load_mesh(mesh_path, process=False)
    return FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=ScorePredictor(),
        refiner=PoseRefinePredictor(),
        glctx=dr.RasterizeCudaContext(),
        debug=0,
        debug_dir=str(scratch),
    )


def _depth_registration(mesh_path: Path, candidate_count: int) -> Callable:
    from dextoolbench.pose_review import CameraView

    def select(model, K, depth, mask, initial):
        view = CameraView(mesh_path, K, mask.shape)
        candidates = model.poses[:candidate_count]
        conversion = model.get_tf_to_centered_mesh()
        checked = []
        for index, centered in enumerate(candidates):
            transform = (centered @ conversion).detach().cpu().numpy().reshape(4, 4)
            pose = _camera_pose(transform)
            if pose is not None:
                _, evidence = view.compare(pose, depth, mask)
                if evidence["loss"] is None:
                    error = evidence["median_abs_z_mm"]
                    score = evidence["iou"] / (1 + error / 15.0)
                    checked.append({"rank": index, "score": score, **evidence})
        chosen = max(checked, key=lambda row: row["score"], default=None)
        if chosen is not None:
            model.pose_last = candidates[chosen["rank"]]
            initial = (
                (model.pose_last @ conversion).detach().cpu().numpy().reshape(4, 4)
            )
        return initial, {
            "method": "depth_and_mask_rerank",
            "requested_candidates": candidate_count,
            "selected_rank": chosen["rank"] if chosen is not None else None,
            "candidates": checked,
        }

    return select


@contextmanager
def _bounded_crop_rendering(batch_size: int):
    """Bound rasterizer allocations while keeping the full model and pose set."""
    import torch
    from learning.training import predict_pose_refine, predict_score

    render = predict_pose_refine.nvdiffrast_render

    def render_crops(*, ob_in_cams, bbox2d, extra, **kwargs):
        if len(ob_in_cams) <= batch_size:
            return render(ob_in_cams=ob_in_cams, bbox2d=bbox2d, extra=extra, **kwargs)
        batches = []
        for start in range(0, len(ob_in_cams), batch_size):
            window = slice(start, start + batch_size)
            batch_extra = {}
            color, depth, normal = render(
                ob_in_cams=ob_in_cams[window],
                bbox2d=bbox2d[window],
                extra=batch_extra,
                **kwargs,
            )
            batches.append((color, depth, normal, batch_extra["xyz_map"]))
        color, depth, normal, extra["xyz_map"] = (
            torch.cat(values) if values[0] is not None else None
            for values in zip(*batches)
        )
        return color, depth, normal

    with ExitStack() as stack:
        for module in (predict_pose_refine, predict_score):
            stack.enter_context(patch.object(module, "nvdiffrast_render", render_crops))
        yield


def run_tracking(
    work: Path,
    *,
    run: str,
    lift_frame: int,
    fps: float | None,
    foundationpose: Path,
    render_batch_size: int | None = None,
    registration_frame: int = 0,
    tracking_iterations: int = 2,
    registration_candidates: int = 1,
) -> Path:
    """Publish a complete camera track and replay under its source version."""
    work = work.absolute()

    if not run or run in (".", "..") or Path(run).name != run:
        raise ValueError(f"Invalid tracking run name: {run!r}")
    dest = work / "tracking" / run
    check_output(dest, work / "demo")
    if dest.exists() or dest.resolve() != dest.absolute():
        raise FileExistsError(f"Existing or linked tracking output: {dest}")
    capture = None
    if work.parts[-6:-4] == ("C", "derived"):
        if fps is not None:
            raise ValueError("C recordings require capture timestamps, no nominal fps")
        from dextoolbench.reprocess_local import prepare_local

        capture = json.loads((work / "sources.json").read_text())
        if (
            prepare_local(Path(capture["source"]), work.name, require_existing=True)
            != work
        ):
            raise ValueError("Different source for local tracking")
    inputs = tracking_inputs(work)
    from dextoolbench.pose_review import replay

    mesh_path = reconstruction_source(work) / FULL_MESH
    metadata = run_metadata(
        dest,
        [
            "scripts/track_poses.sh",
            "dextoolbench/track_poses.py",
            "dextoolbench/pose_review.py",
            "dextoolbench/prepare_sources.py",
            "dextoolbench/reconstruct_mesh.py",
            "dextoolbench/mesh_geometry.py",
        ],
    )
    if not 0 < lift_frame < inputs["frame_count"] - 1:
        raise ValueError(f"Invalid lift frame: {lift_frame}")
    if not 0 <= registration_frame < inputs["frame_count"]:
        raise ValueError(f"Invalid registration frame: {registration_frame}")
    print(
        f"Verified {inputs['frame_count']} RGB-D frames and H mesh {inputs['mesh_sha256']}"
    )
    with TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp) / "track"
        stage.mkdir()
        model = _estimator(foundationpose, mesh_path, Path(tmp))
        context = (
            _bounded_crop_rendering(render_batch_size)
            if render_batch_size
            else nullcontext()
        )
        with context:
            poses = track_frames(
                work / "demo",
                model,
                fps=fps,
                capture=capture,
                registration_frame=registration_frame,
                tracking_iterations=tracking_iterations,
                registration_selector=(
                    _depth_registration(mesh_path, registration_candidates)
                    if registration_candidates > 1
                    else None
                ),
            )
        print(f"Reprojecting {len(poses['poses_cam'])} camera poses")
        result = replay(work, poses, stage, lift_frame=lift_frame, mesh_path=mesh_path)
        result.update(
            inputs=inputs,
            transform="T_C_H",
            position_unit="m",
            quaternion_order="xyzw",
            lift_frame=lift_frame,
            foundationpose={
                "commit": REVISION,
                "weights_sha256": WEIGHTS,
                **SETTINGS,
                "track_iterations": tracking_iterations,
                **(
                    {"render_batch_size": render_batch_size}
                    if render_batch_size
                    else {}
                ),
            },
        )
        (stage / "poses.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        metadata["poses_sha256"] = sha256(stage / "poses.json")
        metadata["replay_sha256"] = replay_digests(stage, result)
        (stage / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Lost frames: {len(result['lost_frames'])}")
        dest.parent.mkdir(exist_ok=True)
        stage.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=TASKS, default=DEFAULT_TASK, metavar="CATEGORY/TOOL/TASK"
    )
    parser.add_argument("--version", default="v1")
    parser.add_argument("--root", type=Path, default=WORK_ROOT)
    parser.add_argument("--run", default="fp-01")
    parser.add_argument("--recording", type=Path, help="Use one sealed C recording.")
    parser.add_argument(
        "--fps",
        type=float,
        help="Nominal rate for B demonstrations (default 30).",
    )
    parser.add_argument(
        "--lift-frame", type=int, help="Visually selected lifted frame for review."
    )
    parser.add_argument("--render-batch-size", type=int, choices=(32, 64, 128))
    parser.add_argument("--registration-frame", type=int, default=0)
    parser.add_argument("--tracking-iterations", type=int, choices=(2, 4), default=2)
    parser.add_argument(
        "--registration-candidates", type=int, choices=(1, 12, 24), default=1
    )
    parser.add_argument(
        "--foundationpose", type=Path, default=REPO / ".cache/issue05/FoundationPose"
    )
    args = parser.parse_args()
    if args.version in ("", ".", "..") or Path(args.version).name != args.version:
        parser.error("Expected a single version directory name")
    if args.lift_frame is None:
        if args.recording or args.task != DEFAULT_TASK:
            parser.error("Select a lifted frame for this demo with --lift-frame")
        args.lift_frame = 140
    try:
        if args.recording:
            from dextoolbench.reprocess_local import prepare_local

            work = prepare_local(args.recording, args.version, require_existing=True)
        else:
            work = args.root / "B/derived" / args.task / args.version
            if args.fps is None:
                args.fps = 30.0
        print(
            run_tracking(
                work,
                run=args.run,
                lift_frame=args.lift_frame,
                fps=args.fps,
                foundationpose=args.foundationpose,
                render_batch_size=args.render_batch_size,
                registration_frame=args.registration_frame,
                tracking_iterations=args.tracking_iterations,
                registration_candidates=args.registration_candidates,
            )
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
