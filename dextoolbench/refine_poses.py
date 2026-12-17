"""Refine a FoundationPose track against the same B masks and native optical depth."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import WORK_ROOT, check_output
from dextoolbench.prepare_sources import TASKS, run_metadata, sha256
from dextoolbench.reconstruct_mesh import (
    FULL_MESH,
    read_first_frame,
    read_mask,
    read_rgbd,
)
from dextoolbench.reprocess_official import TRACKING_RUN, read_json
from dextoolbench.track_poses import (
    REVISION,
    WEIGHTS,
    reconstruction_source,
    replay_digests,
    tracking_inputs,
)

# These are fit parameters. Final review uses the original unweighted replay.
SETTINGS: dict[str, float | int] = {
    "iterations": 10,
    "normal_scale_px": 6,
    "edge_scale_px": 7,
    "depth_scale_m": 0.016,
    "depth_weight": 0.6,
    "foreground_gap_m": 0.02,
    "temporal_rotation": 0.00002,
    "temporal_translation": 0.04,
    "score_depth_mm": 15,
    "minimum_prior_score": 0.05,
    "reseed_ratio": 1.1,
}


def _contour(mask):
    import cv2

    binary = mask.astype(np.uint8)
    v, u = np.nonzero(binary - cv2.erode(binary, np.ones((3, 3), np.uint8)))
    smooth = cv2.GaussianBlur(binary.astype(np.float32), (7, 7), 1.5)
    normal = np.column_stack(
        [cv2.Sobel(smooth, cv2.CV_32F, dx, 1 - dx)[v, u] for dx in (1, 0)]
    )
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-6)
    # Separate opposing edges of a thin object in the nearest-neighbour search.
    return np.column_stack((u, v, normal * SETTINGS["normal_scale_px"]))


def _edge_constraints(K, directions, mask, depth, edges, signed, z, name):
    """Pull both the observed and model contours toward one another.

    Distance to the mask is sampled inside the rendered edge, half a pixel
    from its ideal boundary. The opposite direction pairs edges by normal
    and location to allow the full mesh to extend behind the hand.
    """
    visible = np.isfinite(z)
    contour = _contour(visible)
    if not len(contour) or not len(edges):
        raise ValueError(f"Missing silhouette at {name}")
    distance, index = cKDTree(contour).query(edges)
    nearest = contour[index]
    matched = np.vstack((contour, nearest))
    measured_error = (
        (edges[:, :2] - nearest[:, :2]) * nearest[:, 2:] / SETTINGS["normal_scale_px"]
    ).sum(1)
    projected_error = signed[contour[:, 1].astype(int), contour[:, 0].astype(int)] + 0.5
    residual = np.r_[projected_error, measured_error]
    distance = np.r_[projected_error, distance]
    u, v = matched[:, :2].astype(int).T
    rays_uv = directions[v, u]
    normals = matched[:, 2:] / SETTINGS["normal_scale_px"]
    # Projected displacement along the contour normal, expressed in metres.
    projection = normals @ (K[:2, :2] / K[0, 0])
    gradient = np.column_stack((projection, -(projection * rays_uv[:, :2]).sum(1)))
    edge_error = residual * z[v, u] / K[0, 0]
    edge_weights = 1 / (1 + (distance / SETTINGS["edge_scale_px"]) ** 2) / len(distance)
    # A nearer object (typically the hand) can hide the true outline.
    occluded = (
        ~mask[v, u]
        & (depth[v, u] > 0)
        & (depth[v, u] < z[v, u] - SETTINGS["foreground_gap_m"])
    )
    edge_weights[occluded] = 0
    edge_points = rays_uv * z[v, u, None]

    return edge_points, gradient, edge_weights, edge_error


def _fit_frame(view, depth, mask, seed, name, prior):
    import cv2

    if mask.shape != depth.shape or np.count_nonzero(mask & (depth > 0)) < 4:
        raise ValueError(f"Missing masked depth at {name}")
    y, x = np.nonzero(mask)
    crop = np.s_[
        max(0, y.min() - 24) : y.max() + 25, max(0, x.min() - 24) : x.max() + 25
    ]
    directions = view.directions[crop]
    mask = mask[crop]
    depth = depth[crop]
    edges = _contour(mask)
    signed = cv2.distanceTransform(
        (~mask).astype("uint8"), cv2.DIST_L2, 5
    ) - cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)
    signed = cv2.GaussianBlur(signed, (5, 5), 1)

    t = np.array(seed[:3], dtype=float)
    R = Rotation.from_quat(seed[3:]).as_matrix()
    rays = np.empty((*mask.shape, 6), np.float32)
    # Pose increments are axis-angle in camera coordinates and metres.
    damping = np.diag([0.00001] * 3 + [0.001] * 3)
    regularizer = np.diag(
        [SETTINGS["temporal_rotation"]] * 3 + [SETTINGS["temporal_translation"]] * 3
    )
    for _ in range(int(SETTINGS["iterations"])):
        rays[..., :3] = -R.T @ t
        rays[..., 3:] = directions @ R
        cast = view.scene.cast_rays(rays, nthreads=4)
        z = cast["t_hit"].numpy()
        visible = np.isfinite(z)
        valid = mask & (depth > 0) & visible
        if valid.sum() < 4:
            raise ValueError(f"Missing depth overlap at {name}")
        edge_points, gradient, edge_weights, edge_error = _edge_constraints(
            view.K, directions, mask, depth, edges, signed, z, name
        )

        # The depth term uses only the first visible surface and a bounded
        # influence for mixed depth pixels and occlusion.
        n = cast["primitive_normals"].numpy()[valid] @ R.T
        dz = depth[valid] - z[valid]
        plane_error = (n * directions[valid]).sum(1) * dz
        plane_weights = (
            SETTINGS["depth_weight"]
            / (1 + (dz / SETTINGS["depth_scale_m"]) ** 2)
            / len(dz)
        )
        points = np.vstack((edge_points, directions[valid] * z[valid, None]))
        axis = np.vstack((gradient, n))
        J = np.column_stack((np.cross(points - t, axis), axis))
        weights = np.r_[edge_weights, plane_weights]
        error = np.r_[edge_error, plane_error]
        delta = np.r_[
            (Rotation.from_quat(prior[3:]) * Rotation.from_matrix(R).inv()).as_rotvec(),
            prior[:3] - t,
        ]
        step = np.linalg.solve(
            (J.T * weights) @ J + damping + regularizer,
            J.T @ (weights * error) + regularizer @ delta,
        )
        R = Rotation.from_rotvec(step[:3]).as_matrix() @ R
        t += step[3:]
    return t.tolist() + Rotation.from_matrix(R).as_quat().tolist()


def _support(view, pose, depth, mask):
    _, row = view.compare(pose, depth, mask)
    if row["loss"]:
        return 0.0
    return row["iou"] / (1 + row["median_abs_z_mm"] / SETTINGS["score_depth_mm"])


def refine_track(demo: Path, mesh: Path, source: dict) -> dict:
    """Fit each frame in both directions from the registered FoundationPose state."""
    if source["lost_frames"] or any(p is None for p in source["poses_cam"]):
        raise ValueError("Refinement cannot fill lost FoundationPose frames")
    from dextoolbench.pose_review import CameraView

    _, _, first_depth, K = read_first_frame(demo)
    view = CameraView(mesh, K, first_depth.shape)
    poses = source["poses_cam"].copy()
    anchor = source.get("registration_frame", 0)
    selections = []
    for order in (range(anchor, len(poses)), range(anchor - 1, -1, -1)):
        seed = poses[anchor]
        for i in order:
            name = f"frame_{i:04d}.png"
            _, depth = read_rgbd(demo, name)
            mask = read_mask(demo, name)
            fp_score = _support(view, poses[i], depth, mask)
            track_score = _support(view, seed, depth, mask)
            prior = seed if track_score > SETTINGS["minimum_prior_score"] else poses[i]
            if i == anchor or fp_score > SETTINGS["reseed_ratio"] * track_score:
                seed = poses[i]
                selections.append(i)
            poses[i] = seed = _fit_frame(view, depth, mask, seed, name, prior)
    return {
        **source,
        "poses_cam": poses,
        "foundationpose_seed_frames": sorted(selections),
    }


def _verified_pair(poses_file, work):
    previous = poses_file.parents[2]
    source = read_json(poses_file)
    if source["inputs"] != tracking_inputs(previous):
        raise ValueError(f"FoundationPose inputs changed: {poses_file}")
    inputs = tracking_inputs(work)
    model = source["foundationpose"]
    if (
        "refinement" in source
        or model["commit"] != REVISION
        or model["weights_sha256"] != WEIGHTS
    ):
        raise ValueError(
            "Expected an original FoundationPose track with known revision and weights"
        )
    for field in ("mesh_sha256", "mesh_source_sha256", "material_sha256"):
        if inputs.get(field) != source["inputs"].get(field):
            raise ValueError(f"Different source mesh or texture: {field}")
    count = inputs["frame_count"]
    poses = np.asarray(source["poses_cam"], dtype=float)
    anchor = source.get("registration_frame", 0)
    if (
        poses.shape != (count, 7)
        or not np.isfinite(poses).all()
        or not isinstance(anchor, int)
        or not 0 <= anchor < count
    ):
        raise ValueError("Expected a finite FoundationPose estimate per frame")
    if (
        source["transform"] != "T_C_H"
        or source["position_unit"] != "m"
        or source["quaternion_order"] != "xyzw"
        or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, rtol=0, atol=1e-5)
    ):
        raise ValueError("Expected metric T_C_H and a unit xyzw quaternion")
    if anchor and source.get("registration_mask_sha256") != sha256(
        previous / "demo/masks" / f"frame_{anchor:04d}.png"
    ):
        raise ValueError("Different registration mask")
    fps = source["timebase"]["fps"]
    if (
        not np.isfinite(fps)
        or fps <= 0
        or source["timestamps_s"] != [i / fps for i in range(count)]
    ):
        raise ValueError("FoundationPose clock differs from its nominal frame rate")
    for record in ("sources.json", "demo/masks/segment.json"):
        if read_json(previous / record)["sha256"] != read_json(work / record)["sha256"]:
            raise ValueError(
                f"Refinement requires the same RGB-D and mask files: {record}"
            )
    return source, inputs


def refine_tracking(work: Path, *, source_version: str) -> Path:
    """Refine one version under a new name, preserving the FoundationPose record."""
    if (
        source_version in ("", ".", "..", work.name)
        or Path(source_version).name != source_version
    ):
        raise ValueError("Select a distinct source version")
    work = work.absolute()
    dest = work / "tracking" / TRACKING_RUN
    check_output(dest, work / "demo")
    if dest.exists() or dest.resolve() != dest:
        raise FileExistsError(f"Existing or linked tracking output: {dest}")
    previous = work.with_name(source_version) / "tracking" / TRACKING_RUN
    poses_file = previous / "poses.json"
    for path in (poses_file, previous / "run.json"):
        if path.resolve() != path or path.stat().st_nlink != 1:
            raise ValueError(f"Refusing linked tracking input: {path}")
    run = read_json(previous / "run.json")
    if run.get("poses_sha256") != sha256(poses_file):
        raise ValueError(f"Changed FoundationPose input: {poses_file}")
    source, inputs = _verified_pair(poses_file, work)
    mesh = reconstruction_source(work) / FULL_MESH
    metadata = run_metadata(
        dest,
        [
            "dextoolbench/refine_poses.py",
            "dextoolbench/track_poses.py",
            "dextoolbench/pose_review.py",
            "dextoolbench/prepare_sources.py",
            "dextoolbench/reconstruct_mesh.py",
            "dextoolbench/mesh_geometry.py",
        ],
    )
    from dextoolbench.pose_review import replay

    result = refine_track(work / "demo", mesh, source)
    result["inputs"] = inputs
    result["refinement"] = {
        "method": "bidirectional_contour_point_to_plane",
        "parameters": SETTINGS,
        "source_version": source_version,
        "source_run": TRACKING_RUN,
        "source_poses_sha256": run["poses_sha256"],
        "source_run_sha256": sha256(previous / "run.json"),
        "foundationpose_seed_frames": result.pop("foundationpose_seed_frames"),
    }
    with TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp) / "refinement"
        stage.mkdir()
        result = replay(
            work, result, stage, lift_frame=result["lift_frame"], mesh_path=mesh
        )
        if result["lost_frames"]:
            raise ValueError("Refined replay contains lost frames")
        (stage / "poses.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        metadata.update(
            poses_sha256=sha256(stage / "poses.json"),
            replay_sha256=replay_digests(stage, result),
        )
        (stage / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        dest.parent.mkdir(exist_ok=True)
        stage.rename(dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=WORK_ROOT)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--version", required=True)
    parser.add_argument("--from-version", required=True)
    args = parser.parse_args()
    if args.version in ("", ".", "..") or Path(args.version).name != args.version:
        parser.error("Expected a single version directory name")
    work = args.root / "B/derived" / args.task / args.version
    try:
        print(refine_tracking(work, source_version=args.from_version))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
