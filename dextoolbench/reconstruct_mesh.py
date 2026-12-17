"""Reconstruct a metric tool mesh and grasp box from an independent RGB-D demo."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from dextoolbench.data_paths import OFFICIAL_DATA, REPO, WORK_ROOT, check_output
from dextoolbench.mesh_geometry import (
    backproject,
    camera_pose,
    grasp_box,
    project,
    transform,
)
from dextoolbench.prepare_sources import TASKS, prepare_demo, sha256

SAM2 = "segment-anything-2-real-time"
SAM3D = "sam-3d-objects"
REVISIONS = {
    SAM2: "309907a5099be73561eb2f8cad38055f9f55e4a6",
    SAM3D: "9afa095816b2c4de7a5c3ad6a741b6d42f9fd7a3",
}
SAM2_SHA256 = "7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b"
FULL_MESH = Path("mesh/mesh_handle_frame/mesh_handle_frame.obj")


def read_rgbd(demo: Path, name: str):
    """Read an RGB PNG and convert its paired 16-bit depth from mm to m."""
    with Image.open(demo / "rgb" / name) as image:
        rgb = np.array(image.convert("RGB"))
    with Image.open(demo / "depth" / name) as image:
        if image.format != "PNG" or image.mode not in ("I;16", "I"):
            raise ValueError("Expected a 16-bit depth PNG in millimetres")
        depth = np.asarray(image) / 1000.0
    if rgb.shape[:2] != depth.shape:
        raise ValueError(f"RGB and depth sizes differ: {name}")
    return rgb, depth


def read_mask(demo: Path, name: str) -> np.ndarray:
    with Image.open(demo / "masks" / name) as image:
        return np.asarray(image.convert("L")) > 0


def read_first_frame(demo: Path):
    """Load the same PNG frame in all streams. Depth PNGs store millimetres."""
    name = "frame_0000.png"
    rgb, depth = read_rgbd(demo, name)
    mask = read_mask(demo, name)
    if mask.shape != depth.shape:
        raise ValueError("First-frame RGB, mask and depth sizes differ")
    if not np.any(mask & (depth > 0)):
        raise ValueError("No valid depth on the segmented tool")
    return rgb, mask, depth, np.loadtxt(demo / "cam_K.txt")


def check_masks(frames: Path, masks: Path) -> dict[str, str]:
    """Validate a complete one-to-one correspondence before using SAM 2 outputs."""
    expected = sorted(p.name for p in (frames / "rgb").glob("*.png"))
    if not expected or sorted(p.name for p in masks.glob("*.png")) != expected:
        raise ValueError(f"Missing or mismatched frame IDs in {masks}")
    with Image.open(frames / "rgb" / expected[0]) as image:
        size = image.size
    digests = {}
    for name in expected:
        path = masks / name
        with Image.open(path) as mask:
            if mask.size != size or mask.format != "PNG":
                raise ValueError(f"Unexpected mask dimensions or format: {path}")
            mask.verify()
        digests[name] = sha256(path)
    return digests


def _new_output(path: Path, source: Path):
    check_output(path, source)
    if path.exists() or path.is_symlink() or path.resolve() != path.absolute():
        raise FileExistsError(
            f"Existing or linked output: {path}. Choose a new version."
        )


def _checkout(tools: Path, project: str) -> Path:
    repo = tools.resolve() / "src" / project
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True)
    if rev.strip() != REVISIONS[project]:
        raise ValueError(f"Expected {project} at {REVISIONS[project]}")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=repo, check=True)
    return repo


def _write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def segment(tools: Path, frames: Path, masks: Path, points: list[list[int]]):
    """Run the author's SAM 2 video predictor with two recorded pixel clicks."""
    _new_output(masks, frames / "rgb")
    rgb = frames / "rgb"
    with Image.open(rgb / "frame_0000.png") as first:
        width, height = first.size
    if (
        len(points) != 2
        or points[0][2] != 1
        or points[1][2] not in (0, 1)
        or any(not (0 <= x < width and 0 <= y < height) for x, y, _ in points)
    ):
        raise ValueError(f"Invalid SAM 2 prompts for {width}x{height}: {points}")
    repo = _checkout(tools, SAM2)
    checkpoint = repo / "checkpoints/sam2_hiera_large.pt"
    if sha256(checkpoint) != SAM2_SHA256:
        raise ValueError(f"Wrong SAM 2 checkpoint: {checkpoint}")
    second = "second" if points[1][2] else "negative"
    with TemporaryDirectory(dir=masks.parent) as tmp:
        output = Path(tmp) / "masks"
        # The upstream CLI creates JPEGs next to PNGs when JPEGs are absent.
        # Give it a private directory in that case, including for orbit images.
        inputs = rgb.resolve()
        if not any(rgb.glob("*.jpg")):
            inputs = Path(tmp) / "rgb"
            inputs.mkdir()
            for png in rgb.glob("*.png"):
                (inputs / png.name).symlink_to(png.resolve())
        subprocess.run(
            [
                tools.resolve() / "sam2/bin/python",
                "video_sam2.py",
                "--input_dir",
                inputs,
                "--output_dir",
                output,
                "--prompt_x",
                str(points[0][0]),
                "--prompt_y",
                str(points[0][1]),
                f"--use_{second}_prompt",
                f"--{second}_prompt_x",
                str(points[1][0]),
                f"--{second}_prompt_y",
                str(points[1][1]),
            ],
            cwd=repo,
            check=True,
            env=dict(os.environ, PYTHONPATH=str(repo), MPLBACKEND="Agg"),
        )
        digests = check_masks(frames, output)
        with Image.open(output / "frame_0000.png") as first_mask:
            selected = np.asarray(first_mask.convert("L")) > 0
            if any(selected[y, x] != label for x, y, label in points):
                raise ValueError("First mask disagrees with the prompts")
        _write_json(
            output / "segment.json",
            {
                # Only the raw demonstration has an Issue 02 input manifest.
                # The other two segmentations use synthetic orbit images.
                **(
                    {"sources_sha256": sha256(frames.parent / "sources.json")}
                    if frames.name == "demo"
                    else {}
                ),
                "commit": REVISIONS[SAM2],
                "checkpoint_sha256": SAM2_SHA256,
                "frame": "frame_0000",
                "points_xy_label": points,
                "size_wh": [width, height],
                "sha256": digests,
            },
        )
        output.rename(masks)


def verify_object(demo: Path) -> dict:
    """Accept only the locally recorded, complete set of SAM 2 masks."""
    masks = demo / "masks"
    path = masks / "segment.json"
    record = json.loads(path.read_text()) if path.is_file() else {}
    if (
        record.get("commit") != REVISIONS[SAM2]
        or record.get("checkpoint_sha256") != SAM2_SHA256
        or record.get("sha256") != check_masks(demo, masks)
    ):
        raise ValueError(f"Missing or inconsistent SAM 2 record: {path}")
    sources = demo.parent / "sources.json"
    # The first export predates sources_sha256. The two hashes below are
    # paired in issue04-claw-hammer-v1.zip / SHA256SUMS.txt.
    expected = record.get("sources_sha256")
    if (
        expected is None
        and sha256(path)
        == "5fe971c42cef7e001277b94acf6ae37c2c4a9572ab8d3bbf59e0a92eeb5f9673"
    ):
        expected = "5ff1fefeeb9c063ad0c24ee193d9007bedd37ecbe0cccc9458777d8c3b1c08b7"
    if expected != sha256(sources):
        raise ValueError(f"{path} does not match {sources}")
    return record


def reconstruct(tools: Path, demo: Path, out: Path, *, bake_view_size: int = 1024):
    """Author's first-frame inference and export, without starting the viewer."""
    verify_object(demo)
    rgb, mask, depth, K = read_first_frame(demo)
    repo = _checkout(tools, SAM3D)
    weights = json.loads(Path(__file__).with_name("sam3d_weights.json").read_text())
    checkpoint = tools / "checkpoints/hf"
    for name, expected in weights["sha256"].items():
        if sha256(checkpoint / name) != expected:
            raise ValueError(f"Wrong SAM 3D Objects model or configuration: {name}")

    sys.path[:0] = [str(repo), str(repo / "notebook")]
    import run_inference
    import torch

    Inference, _, _ = run_inference.load_inference_api()
    from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils

    model = Inference(str(checkpoint / "pipeline.yaml"), compile=False)
    render_views = postprocessing_utils.render_multiview
    bake = postprocessing_utils.bake_texture

    def render_bake_views(*args, **kwargs):
        return render_views(*args, **{**kwargs, "resolution": bake_view_size})

    def bake_with_free_cache(*args, **kwargs):
        # nvdiffrast allocates outside the PyTorch caching allocator.
        torch.cuda.empty_cache()
        return bake(*args, **kwargs)

    # The generator takes a torch seed, the texture optimizer samples via NumPy.
    np.random.seed(42)
    with patch.multiple(
        postprocessing_utils,
        render_multiview=render_bake_views,
        bake_texture=bake_with_free_cache,
    ):
        result = model(rgb, mask, seed=42, depth=depth, cam_K=K, mesh_mode="texture")
    original, mesh, posed = run_inference.get_meshes(result)
    scale = result["scale"][0].cpu().numpy()
    rotation = result["rotation"][0].cpu().numpy()
    translation = result["translation"][0].cpu().numpy()
    T_C_W = camera_pose(rotation, translation)
    # Cross-check the pose against the actual vertices exported by the author.
    np.testing.assert_allclose(
        transform(T_C_W, mesh.vertices), posed.vertices * [-1, -1, 1], atol=1e-6
    )
    if not np.all(np.isfinite(scale) & (scale > 0)) or not len(mesh.faces):
        raise ValueError("Invalid scale or empty reconstructed mesh")
    result["gs"].save_ply(out / "splat.ply")
    for name, obj in [
        ("original_mesh", original),
        ("mesh", mesh),
        ("posed_mesh", posed),
    ]:
        run_inference.save_mesh(obj, name, out)
    np.save(out / "T_C_W.npy", T_C_W)
    _write_json(
        out / "reconstruction.json",
        {
            "commit": REVISIONS[SAM3D],
            "weights": weights,
            "seed": 42,
            "mesh_mode": "texture",
            "bake_view_size_px": bake_view_size,
            "frame": "frame_0000",
            "depth_unit": "mm",
            "K_px": K.tolist(),
            "segmentation_sha256": sha256(demo / "masks/segment.json"),
            "depth_median_m": float(np.median(depth[mask & (depth > 0)])),
            "scale_m_per_model_unit": scale.tolist(),
            "rotation_wxyz_pytorch3d": rotation.tolist(),
            "translation_m_pytorch3d": translation.tolist(),
            "T_C_W": T_C_W.tolist(),
            "vertices": len(mesh.vertices),
            "faces": len(mesh.faces),
            "mesh_sha256": sha256(out / "mesh/mesh.obj"),
            "peak_torch_bytes": torch.cuda.max_memory_allocated(),
        },
    )


def render(tools: Path, reconstruction: Path, out: Path):
    """Save 120 views using the SimToolReal orbit camera defaults."""
    mesh = reconstruction / "mesh/mesh.obj"
    record = json.loads((reconstruction / "reconstruction.json").read_text())
    if sha256(mesh) != record["mesh_sha256"]:
        raise ValueError(f"Reconstructed mesh changed: {mesh}")
    sys.path.insert(0, str(_checkout(tools, SAM2)))
    from create_mesh_video import MeshVideoConfig, create_mesh_video

    config = MeshVideoConfig(mesh_filepath=mesh, output_dir=out)
    create_mesh_video(config)
    names, _, _ = check_orbit(out)
    if len(names) != config.num_frames:
        raise ValueError("Incomplete orbit")
    _write_json(
        out / "orbit.json",
        {
            "mesh_sha256": record["mesh_sha256"],
            "frames": len(names),
            "size_wh": [config.image_width, config.image_height],
            "elevation_deg": config.elevation_angle,
            "radius_scale": config.orbit_radius_scale,
            "depth_unit": "mm",
            "poses": "T_W_C",
            "inputs_sha256": orbit_input_digests(out, names),
        },
    )


def orbit_input_digests(orbit: Path, names: list[str]) -> dict[str, str]:
    files = [
        "cam_K.txt",
        "cam_poses.npy",
        *(f"{folder}/{name}" for name in names for folder in ("rgb", "depth")),
    ]
    return {name: sha256(orbit / name) for name in files}


def check_orbit(orbit: Path):
    """Pair the rendered streams by frame ID, including the pose array."""
    K = np.loadtxt(orbit / "cam_K.txt")
    poses = np.load(orbit / "cam_poses.npy", allow_pickle=False)
    names = [f"frame_{i:04d}.png" for i in range(len(poses))]
    if (
        not names
        or poses.shape != (len(names), 4, 4)
        or not np.isfinite(poses).all()
        or K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or any(
            sorted(p.name for p in (orbit / sub).glob("*.png")) != names
            for sub in ("rgb", "depth")
        )
    ):
        raise ValueError(f"Inconsistent orbit camera or frame IDs in {orbit}")
    record = orbit / "orbit.json"
    if record.is_file():
        hashes = json.loads(record.read_text()).get("inputs_sha256")
        if hashes is not None and hashes != orbit_input_digests(orbit, names):
            raise ValueError(f"Changed orbit RGB-D or camera inputs: {orbit}")
    return names, K, poses


def _part_views(orbit: Path, masks: Path):
    """Read each rendered depth/mask pair with its camera calibration."""
    names, K, poses = check_orbit(orbit)
    for name, T_W_C in zip(names, poses):
        with Image.open(orbit / "depth" / name) as image:
            depth = np.asarray(image)
        with Image.open(masks / name) as image:
            mask = np.asarray(image.convert("L")) > 0
        if mask.shape != depth.shape:
            raise ValueError(f"Depth and mask sizes differ in view {name}")
        yield depth, mask, K, T_W_C


def part_points(orbit: Path, masks: Path):
    """Merge the visible surfaces, with the same MAD filter as process_mesh.py."""
    views = [
        backproject(depth, mask & (depth < 10_000), K, T_W_C)
        for depth, mask, K, T_W_C in _part_views(orbit, masks)
    ]
    points = np.concatenate(views).astype(np.float32)
    if not len(points):
        raise ValueError(f"No valid part points in {masks}")
    distances = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    median = np.median(distances)
    mad = np.median(np.abs(distances - median))
    kept = points[distances < median + 3 * 1.4826 * mad]
    if not len(kept):
        raise ValueError(f"No part points left after filtering {masks}")
    return kept


def supported_handle_points(orbit: Path, masks: Path, samples: np.ndarray):
    """Check grip membership on the metric surface, one vote per visible view."""
    seen = np.zeros(len(samples), dtype=int)
    votes = np.zeros_like(seen)
    for depth, mask, K, T_W_C in _part_views(orbit, masks):
        points = transform(np.linalg.inv(T_W_C), samples)
        u, v = np.floor(project(points, K)).astype(int).T
        valid = (0 <= u) & (u < depth.shape[1]) & (0 <= v) & (v < depth.shape[0])
        index = np.flatnonzero(valid)
        # The renderer truncates to whole mm. Allow the adjacent depth bins
        # for a projected point that lies between pixel centers.
        z_mm = depth[v[index], u[index]]
        visible = (z_mm > 0) & (np.abs(z_mm + 0.5 - points[index, 2] * 1000) <= 1.5)
        index = index[visible]
        seen[index] += 1
        votes[index] += mask[v[index], u[index]]
    supported = (votes >= 3) & (votes * 2 > seen)
    if not supported.any():
        raise ValueError("No handle surface supported by multiple orbit views")
    return samples[supported]


def orbit_anchor_points(
    seed_depth: Path, mask_path: Path, K: np.ndarray, pose: np.ndarray, points_xy
) -> np.ndarray:
    """Backproject two annotated pixels supported by the first-view mask."""
    with Image.open(seed_depth) as image:
        depth = np.asarray(image)
    with Image.open(mask_path) as image:
        mask = np.asarray(image.convert("L")) > 0
    if len(points_xy) != 2 or depth.shape != mask.shape:
        raise ValueError("Expected two anchors on the first orbit mask")
    seeds = np.zeros_like(mask)
    centers = []
    for x, y in points_xy:
        if not (0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]):
            raise ValueError(f"Anchor outside the first orbit frame: {(x, y)}")
        if not mask[y, x] or not 0 < depth[y, x] < 10_000:
            raise ValueError(f"Anchor lacks foreground depth: {(x, y)}")
        seeds[y, x] = True
        centers.append(backproject(depth, seeds, K, pose)[0])
        seeds[y, x] = False
    return np.asarray(centers)


def split_orbit_parts(orbit: Path, foreground: Path, out: Path, prompts: dict) -> None:
    """Split a continuous tool into two regions using an annotated metric plane."""
    names, K, poses = check_orbit(orbit)
    frame = names[0]
    seed_depth = orbit / "depth" / frame
    part_names = ("handle", "head")
    centers = orbit_anchor_points(
        seed_depth,
        foreground / frame,
        K,
        poses[0],
        [prompts[p][0][:2] for p in part_names],
    )
    handle, head = centers
    axis = head - handle
    length = np.linalg.norm(axis)
    if length < 1e-3:
        raise ValueError("The part seeds must define a distinct axis")
    normal = axis / length
    midpoint = (handle + head) / 2

    folders = [out / f"{part}_masks" for part in part_names]
    for folder in folders:
        folder.mkdir()
    views = _part_views(orbit, foreground)
    for name, (depth, mask, K, pose) in zip(names, views):
        valid = mask & (0 < depth) & (depth < 10_000)
        points = backproject(depth, valid, K, pose)
        toward_head = ((points - midpoint) @ normal) >= 0
        for folder, side in zip(folders, (~toward_head, toward_head)):
            labels = np.zeros(depth.shape, dtype=np.uint8)
            labels[valid] = side.astype(np.uint8) * 255
            Image.fromarray(labels).save(folder / name)

    record = {
        "method": "long_axis_plane",
        "frame": frame,
        "position_unit": "m",
        "foreground_segment_sha256": sha256(foreground / "segment.json"),
        "orbit_sha256": sha256(orbit / "orbit.json"),
        "seed_depth_sha256": sha256(seed_depth),
        "seed_points_W_m": dict(zip(part_names, np.asarray(centers).tolist())),
        "plane_center_W_m": midpoint.tolist(),
        "normal_W_toward_head": normal.tolist(),
        "annotation": prompts["parts_annotation"],
    }
    for part, folder in zip(part_names, folders):
        _write_json(
            folder / "segment.json",
            {
                **record,
                "points_xy_label": prompts[part],
                "sha256": check_masks(orbit, folder),
            },
        )


def trim_grip_band(
    orbit: Path, raw_handle: Path, raw_head: Path, out: Path, prompts: dict
):
    """Keep the observed grip interval and remove raw grip leakage from the head."""
    names, K, poses = check_orbit(orbit)
    frame = names[0]
    seed_depth = orbit / "depth" / frame
    limits_xy = prompts["grip_band_xy"]
    first, last = orbit_anchor_points(
        seed_depth, raw_handle / frame, K, poses[0], limits_xy
    )
    span = float(np.linalg.norm(last - first))
    if span < 1e-3:
        raise ValueError("Grip limits must define a distinct interval")
    along_grip = (last - first) / span

    handle_dir, head_dir = out / "handle_masks", out / "head_masks"
    for folder in (handle_dir, head_dir):
        folder.mkdir()
    for name, (depth, grip, K, pose) in zip(names, _part_views(orbit, raw_handle)):
        with Image.open(raw_head / name) as image:
            head = np.asarray(image.convert("L")) > 0
        valid = (0 < depth) & (depth < 10_000)
        in_grip = grip & valid
        distance = (backproject(depth, in_grip, K, pose) - first) @ along_grip
        selected = np.zeros(depth.shape, dtype=bool)
        selected[in_grip] = (0 <= distance) & (distance <= span)
        Image.fromarray(selected.astype(np.uint8) * 255).save(handle_dir / name)
        Image.fromarray(((head & valid) & ~grip).astype(np.uint8) * 255).save(
            head_dir / name
        )

    record = {
        "method": "grasp_band",
        "frame": frame,
        "position_unit": "m",
        "orbit_sha256": sha256(orbit / "orbit.json"),
        "seed_depth_sha256": sha256(seed_depth),
        "raw_handle_segment_sha256": sha256(raw_handle / "segment.json"),
        "raw_head_segment_sha256": sha256(raw_head / "segment.json"),
        "grip_band_xy": limits_xy,
        "limit_points_W_m": [first.tolist(), last.tolist()],
        "normal_W_from_first_limit": along_grip.tolist(),
        "limit_distance_m": span,
        "annotation": prompts["parts_annotation"],
    }
    for part, folder in (("handle", handle_dir), ("head", head_dir)):
        _write_json(
            folder / "segment.json",
            {
                **record,
                "points_xy_label": prompts[part],
                "sha256": check_masks(orbit, folder),
            },
        )


def process_parts(tools: Path, work: Path, out: Path, prompts: dict):
    """Compute the handle frame without the interactive Viser display loop."""
    import trimesh

    from dextoolbench.generate_collision_meshes import decompose_urdf

    sys.path.insert(0, str(_checkout(tools, SAM2)))
    from process_mesh import compute_handle_frame, save_mesh

    orbit = work / "orbit"
    raw = work / "reconstruction"
    mesh_path = raw / "mesh/mesh.obj"
    record = json.loads((orbit / "orbit.json").read_text())
    names, _, _ = check_orbit(orbit)
    if len(names) != record["frames"] or sha256(mesh_path) != record["mesh_sha256"]:
        raise ValueError("The orbit does not match the reconstruction")
    handle_dir, head_dir = out / "handle_masks", out / "head_masks"
    parts_method = prompts.get("parts_method", "sam2")
    if parts_method == "long_axis_plane":
        foreground = out / "foreground_masks"
        foreground_points = [prompts[part][0] for part in ("handle", "head")]
        segment(tools, orbit, foreground, foreground_points)
        split_orbit_parts(orbit, foreground, out, prompts)
    elif parts_method == "grasp_band":
        raw_handle, raw_head = out / "raw_handle_masks", out / "raw_head_masks"
        segment(tools, orbit, raw_handle, prompts["handle"])
        segment(tools, orbit, raw_head, prompts["head"])
        trim_grip_band(orbit, raw_handle, raw_head, out, prompts)
    elif parts_method == "sam2":
        segment(tools, orbit, handle_dir, prompts["handle"])
        segment(tools, orbit, head_dir, prompts["head"])
    else:
        raise ValueError(f"Unknown part segmentation method: {parts_method}")
    handle = part_points(orbit, handle_dir)
    head = part_points(orbit, head_dir)
    grip, tip = handle.mean(0), head.mean(0)
    if np.allclose(grip, tip):
        raise ValueError("The handle and head do not define a direction")
    T_W_H, _ = compute_handle_frame(grip, tip)
    T_H_W = np.linalg.inv(T_W_H)
    T_C_H = np.load(raw / "T_C_W.npy") @ T_W_H
    handle_h = transform(T_H_W, handle)
    box = grasp_box(handle_h)
    mesh = trimesh.load_mesh(mesh_path)
    samples = trimesh.sample.sample_surface(mesh, 50_000, seed=42)[0]
    support = supported_handle_points(
        orbit, handle_dir, np.vstack([samples, mesh.vertices])
    )
    surface_box = grasp_box(transform(T_H_W, support))
    mesh.apply_transform(T_H_W)
    save_mesh(mesh, "mesh_handle_frame", out)
    # Keep the author's centroid-based crop for inspection, separate from the
    # full tracking mesh. A triangle can extend beyond the point-cloud bounds.
    centers = mesh.triangles_center
    inside = np.all((centers >= handle_h.min(0)) & (centers <= handle_h.max(0)), axis=1)
    if not inside.any():
        raise ValueError("No triangles in the handle region")
    crop = mesh.submesh([inside], append=True)
    if not isinstance(crop, trimesh.Trimesh):
        raise TypeError("Expected a single cropped handle mesh")
    save_mesh(crop, "handle_mesh_handle_frame", out)
    np.savetxt(out / "handle_mesh_bbox_size.txt", crop.extents)
    # Decompose the complete, already transformed object. The handle-only
    # bounds are an observation for the policy, not collision geometry.
    exported = out / "mesh_handle_frame/mesh_handle_frame.obj"
    name = prompts["task"].split("/")[1]
    robot = ET.Element("robot", name=name)
    link = ET.SubElement(robot, "link", name=name)
    for tag in ("visual", "collision"):
        geometry = ET.SubElement(link, tag)
        ET.SubElement(geometry, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(
            ET.SubElement(geometry, "geometry"),
            "mesh",
            filename=exported.name,
            scale="1 1 1",
        )
    ET.SubElement(ET.SubElement(link, "inertial"), "density", value="400.0")
    urdf = exported.with_suffix(".urdf")
    ET.indent(robot)
    ET.ElementTree(robot).write(urdf, encoding="utf-8", xml_declaration=True)
    parts = decompose_urdf(urdf)
    np.save(out / "T_W_H.npy", T_W_H)
    np.save(out / "T_H_W.npy", T_H_W)
    np.save(out / "T_C_H.npy", T_C_H)
    np.savetxt(out / "handle_bbox_size.txt", box["size_m"])
    _write_json(
        out / "grasp_box.json",
        {
            **box,
            "crop": grasp_box(crop.vertices),
            "surface_check": surface_box,
            "supported_samples": len(support),
            "T_W_H": T_W_H.tolist(),
            "T_C_H": T_C_H.tolist(),
            "handle_points": len(handle),
            "head_points": len(head),
            "parts_method": parts_method,
            "orbit_record_sha256": sha256(orbit / "orbit.json"),
            "orbit_inputs_sha256": orbit_input_digests(orbit, names),
            "head_center_W_m": tip.tolist(),
            "mesh_sha256": sha256(exported),
            "collision_parts": parts,
        },
    )
    # Fit only after the independent reconstruction, masks, box and collision
    # parts exist. The reference supplies the link frame, never the geometry.
    if prompts.get("align_to_official", False):
        from dextoolbench.mesh_frame import align_to_official
        from dextoolbench.objects import NAME_TO_OBJECT

        align_to_official(out, NAME_TO_OBJECT[name].decomposed_urdf_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    targets = {
        "reconstruct": "reconstruction",
        "render": "orbit",
        "parts": "mesh",
        "review": "review",
    }
    parser.add_argument("stage", choices=("object", *targets))
    parser.add_argument(
        "--task",
        choices=TASKS,
        default="hammer/claw_hammer/swing_down",
        metavar="CATEGORY/TOOL/TASK",
    )
    parser.add_argument("--root", type=Path, default=WORK_ROOT)
    parser.add_argument("--recording", type=Path, help="Use one sealed C recording.")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--tools", type=Path, default=REPO / ".cache/issue04")
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--bake-view-size", type=int, choices=(512, 1024), default=1024)
    args = parser.parse_args()
    tools = args.tools.resolve()
    if args.recording:
        from dextoolbench.reprocess_local import local_prompts, prepare_local

        if args.stage == "review":
            parser.error("Use the local review to avoid comparison against B geometry")
        work = prepare_local(args.recording, args.version)
        if args.stage in ("object", "parts"):
            if args.prompts is None:
                parser.error("Select --prompts for this recording")
            prompts = local_prompts(work, args.prompts, parts=args.stage == "parts")
    elif args.stage in ("object", "parts"):
        path = (
            args.prompts
            or Path(__file__).parent / "prompts/claw_hammer_swing_down.json"
        )
        prompts = json.loads(path.read_text())
        if prompts["task"] != args.task:
            parser.error(f"Select --prompts for {args.task}")
    if not args.recording:
        work = prepare_demo(OFFICIAL_DATA, args.root, args.task, args.version)
    demo = work / "demo"
    if args.stage == "object":
        segment(tools, demo, demo / "masks", prompts["object"])
        print(demo / "masks")
        return

    # Each step publishes one complete directory. Do not replace a previous run.
    dest = work / targets[args.stage]
    _new_output(dest, demo)
    with TemporaryDirectory(dir=work) as tmp:
        out = Path(tmp) / dest.name
        out.mkdir()
        if args.stage == "reconstruct":
            reconstruct(tools, demo, out, bake_view_size=args.bake_view_size)
        elif args.stage == "render":
            render(tools, work / "reconstruction", out)
        elif args.stage == "parts":
            process_parts(tools, work, out, prompts)
        else:
            from dextoolbench.mesh_review import review

            verify_object(demo)
            review(work, out, read_first_frame(demo))
        out.rename(dest)
    print(dest)


if __name__ == "__main__":
    main()
