"""Inspect generated meshes and compare them with the read-only URDF assets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dextoolbench.mesh_frame import asset_geometry, sample_surface
from dextoolbench.mesh_geometry import (
    align_asset,
    backproject,
    fit_depth_pose,
    grasp_corners,
    project,
    silhouette,
    transform,
)
from dextoolbench.prepare_sources import sha256


def _distances_mm(samples, surface):
    # Limit peak memory when the textured mesh has many small triangles.
    distance = (
        np.concatenate(
            [
                trimesh.proximity.closest_point(surface, samples[i : i + 128])[1]
                for i in range(0, len(samples), 128)
            ]
        )
        * 1000
    )
    return dict(
        zip(("median", "p95", "max"), np.percentile(distance, [50, 95, 100]).tolist())
    )


def review(work: Path, out: Path, first_frame):
    """Check the physical pose and measure any remaining official-frame offset."""
    folder = work / "mesh"
    raw = work / "reconstruction"
    rgb, mask, depth, K = first_frame
    box = json.loads((folder / "grasp_box.json").read_text())
    mesh_path = folder / "mesh_handle_frame/mesh_handle_frame.obj"
    if sha256(mesh_path) != box["mesh_sha256"]:
        raise ValueError("Grasp box and mesh versions differ")
    T_W_H = np.load(folder / "T_W_H.npy")
    T_H_W = np.load(folder / "T_H_W.npy")
    T_C_H = np.load(folder / "T_C_H.npy")
    np.testing.assert_allclose(T_W_H @ T_H_W, np.eye(4), atol=1e-6)
    np.testing.assert_allclose(T_W_H[:3, :3].T @ T_W_H[:3, :3], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(T_W_H[:3, :3]), 1, atol=1e-6)
    np.testing.assert_allclose(T_C_H, np.load(raw / "T_C_W.npy") @ T_W_H, atol=1e-6)
    np.testing.assert_allclose(box["T_W_H"], T_W_H, atol=1e-9)
    np.testing.assert_allclose(box["T_C_H"], T_C_H, atol=1e-9)
    # The mean grip-to-head vector defines +X in the original measured frame
    # H0. The fitted official axes can differ by a small tilt and translation.
    T_H_H0 = np.asarray(box.get("T_H_H0", np.eye(4)))
    if "T_H_H0" in box:
        np.testing.assert_allclose(T_H_H0, np.load(folder / "T_H_H0.npy"), atol=1e-9)
    head_h = transform(T_H_W, np.array([box["head_center_W_m"]]))[0]
    head_h0 = transform(np.linalg.inv(T_H_H0), head_h)
    if head_h[0] <= 0 or head_h0[0] <= 0 or not np.allclose(head_h0[1:], 0, atol=1e-6):
        raise ValueError("Handle +X must point toward the head")

    mesh, hulls, n = asset_geometry(
        mesh_path.with_name("mesh_handle_frame_decomposed.urdf")
    )
    reconstructed = trimesh.load_mesh(raw / "mesh/mesh.obj")
    restored = transform(T_W_H, mesh.vertices)
    error = max(
        np.max(cKDTree(restored).query(reconstructed.vertices)[0]),
        np.max(cKDTree(reconstructed.vertices).query(restored)[0]),
    )
    if error > 1e-6 or len(mesh.faces) != len(reconstructed.faces):
        raise ValueError("The exported mesh is not the full rigidly transformed tool")

    camera_mesh = mesh.copy().apply_transform(T_C_H)
    projected = silhouette(camera_mesh.vertices, camera_mesh.faces, K, mask.shape)
    live_points = backproject(depth * 1000, mask, K, np.eye(4))
    # This separate estimate tests whether the mismatch can be explained by
    # rigid pose alone. It must not change the recorded SAM 3D pose or scale.
    if not projected.any():
        raise ValueError("First-frame projection misses the image")
    initial = np.load(raw / "T_C_W.npy")
    offset = np.argwhere(mask).mean(0)[::-1] - np.argwhere(projected).mean(0)[::-1]
    initial[:2, 3] += offset * initial[2, 3] / K.diagonal()[:2]
    T_C_H_fit = fit_depth_pose(reconstructed, live_points, initial) @ T_W_H
    np.save(out / "T_C_H_depth_check.npy", T_C_H_fit)
    aligned = mesh.copy().apply_transform(T_C_H_fit)
    fitted_mask = silhouette(aligned.vertices, aligned.faces, K, mask.shape)
    samples = sample_surface(mesh)
    metrics = {
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "round_trip_max_m": float(error),
        "head_center_H_m": head_h.tolist(),
        "grip_center_H_m": T_H_H0[:3, 3].tolist(),
        "mask_pixels": int(mask.sum()),
        "valid_depth_pixels": len(live_points),
        "reprojection_iou": float((mask & projected).sum() / (mask | projected).sum()),
        "depth_to_mesh_mm": _distances_mm(live_points, camera_mesh),
        "depth_check": {
            "T_C_H": T_C_H_fit.tolist(),
            "translation_change_m": (T_C_H_fit[:3, 3] - T_C_H[:3, 3]).tolist(),
            "rotation_change_deg": float(
                np.rad2deg(
                    Rotation.from_matrix(
                        T_C_H_fit[:3, :3] @ T_C_H[:3, :3].T
                    ).magnitude()
                )
            ),
            "reprojection_iou": float(
                (mask & fitted_mask).sum() / (mask | fitted_mask).sum()
            ),
            "depth_to_mesh_mm": _distances_mm(live_points, aligned),
        },
        "mesh_bounds_H_m": mesh.bounds.tolist(),
        "collision_bounds_H_m": hulls.bounds.tolist(),
        "collision_parts": n,
        "mesh_to_collision_mm": _distances_mm(samples, hulls),
    }
    # This fit is a residual check only. Do not apply it to the export again.
    from dextoolbench.objects import NAME_TO_OBJECT

    task = json.loads((work / "sources.json").read_text())["task"]
    tool = NAME_TO_OBJECT[task.split("/")[1]]
    if "reference_urdf_sha256" in box and box["reference_urdf_sha256"] != sha256(
        tool.decomposed_urdf_path
    ):
        raise ValueError("The reference URDF has changed since frame alignment")
    official, official_hulls, count = asset_geometry(tool.decomposed_urdf_path)
    T_A_H = align_asset(samples, sample_surface(official))
    np.save(out / "T_A_H.npy", T_A_H)
    metrics["official_comparison"] = {
        "remaining_rotation_deg": float(
            np.degrees(Rotation.from_matrix(T_A_H[:3, :3]).magnitude())
        ),
        "remaining_translation_mm": float(np.linalg.norm(T_A_H[:3, 3]) * 1000),
        "urdf": str(tool.decomposed_urdf_path),
        "policy_scale": list(tool.scale),
        "mesh_bounds_A_m": official.bounds.tolist(),
        "collision_bounds_A_m": official_hulls.bounds.tolist(),
        "collision_parts": count,
        "mesh_to_collision_mm": _distances_mm(sample_surface(official), official_hulls),
        "T_A_H_rigid_fit": T_A_H.tolist(),
        "B_to_collision_identity_mm": _distances_mm(samples, official_hulls),
        "B_to_collision_after_fit_mm": _distances_mm(
            transform(T_A_H, samples), official_hulls
        ),
    }
    (out / "measurements.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    _overlays(
        work,
        out,
        rgb,
        mask,
        projected,
        fitted_mask,
        box,
        mesh,
        hulls,
        official_hulls,
        T_A_H,
    )


def _draw_box(ax, box, T_C_H, K):
    pixels = project(transform(T_C_H, grasp_corners(box)), K)
    for index, point in enumerate(pixels):
        for bit in (1, 2, 4):
            if not index & bit:
                ax.plot(
                    *np.stack([point, pixels[index + bit]]).T, color="#8952d5", lw=1
                )
    origin, *tips = project(
        transform(T_C_H, np.vstack([np.zeros(3), np.eye(3) * 0.026])), K
    )
    for axis, tip, color in zip("xyz", tips, ("#d73027", "#008653", "#0069cf")):
        ax.annotate(
            "", tip, origin, arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8}
        )
        ax.text(
            *tip,
            f"+{axis}",
            color=color,
            fontsize=9,
            weight="bold",
            bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.5},
        )


def _overlays(
    work,
    out,
    rgb,
    mask,
    projected,
    fitted_mask,
    box,
    mesh,
    hulls,
    official_hulls,
    T_A_H,
):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    handle_color, head_color, ref_color = "#19d5bc", "#ffb237", "#9a51c5"
    demo, orbit, folder = work / "demo", work / "orbit", work / "mesh"
    y, x = np.nonzero(mask | projected | fitted_mask)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    axes = axes.ravel()
    for ax, title in zip(
        axes,
        (
            "RGB-D  /  frame 0000",
            "SAM 2  /  two positive clicks",
            "SAM 3D Objects  /  original pose",
            "Depth check  /  rigid fit, same scale",
        ),
    ):
        ax.imshow(rgb, interpolation="nearest")
        ax.set(xlim=(x.min() - 16, x.max() + 16), ylim=(y.max() + 20, y.min() - 20))
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontsize=11)
    for ax in axes[1:]:
        ax.contour(mask, [0.5], colors=handle_color, linewidths=1.4)
    points = json.loads((demo / "masks/segment.json").read_text())["points_xy_label"]
    for u, v, label in points:
        axes[1].scatter(u, v, s=67, color="white", marker="+" if label else "x", lw=1.8)
    axes[2].contour(projected, [0.5], colors=head_color, linewidths=1.2)
    axes[3].contour(fitted_mask, [0.5], colors=head_color, linewidths=1.2)
    fig.suptitle(
        "First frame     /     SAM 2 mask (green) and projected mesh (orange)",
        fontsize=13,
    )
    fig.savefig(out / "first_frame.png", dpi=155, bbox_inches="tight")
    plt.close(fig)

    K = np.loadtxt(orbit / "cam_K.txt")
    poses = np.load(orbit / "cam_poses.npy")
    fig, axes = plt.subplots(2, 4, figsize=(11, 9), layout="constrained")
    for col, i in enumerate(np.linspace(0, len(poses), 4, endpoint=False, dtype=int)):
        name = f"frame_{i:04d}.png"
        image = np.asarray(Image.open(orbit / "rgb" / name).convert("RGB"))
        for ax in axes[:, col]:
            ax.imshow(image)
            ax.set_axis_off()
            ax.set(xlim=(220, 580), ylim=(599, 0))
        axes[0, col].set_title(f"View {i:03d}", fontsize=11)
        for part, color in (("handle", handle_color), ("head", head_color)):
            seg = (
                np.asarray(Image.open(folder / f"{part}_masks" / name).convert("L")) > 0
            )
            axes[0, col].contourf(seg, [0.5, 1.5], colors=[color], alpha=0.5)
            axes[0, col].contour(seg, [0.5], colors=[color], linewidths=1)
        _draw_box(axes[1, col], box, np.linalg.inv(poses[i]) @ box["T_W_H"], K)
    fig.suptitle(
        "Handle (green) and head (orange)     /     Grasp box and handle axes",
        fontsize=13,
    )
    fig.savefig(out / "parts.png", dpi=145, bbox_inches="tight")
    plt.close(fig)

    # Orthographic views in physical units. No rescaling between the three rows.
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 9.6), layout="constrained")
    all_points = (
        np.vstack(
            [
                mesh.vertices,
                hulls.vertices,
                official_hulls.vertices,
                transform(T_A_H, mesh.vertices),
            ]
        )
        * 1000
    )
    lo, hi = all_points.min(0) - 7, all_points.max(0) + 7
    for row, (title, collision, T) in enumerate(
        [
            ("B mesh and B collision", hulls, np.eye(4)),
            ("B mesh and official collision, as stored", official_hulls, np.eye(4)),
            ("B mesh and official collision, rigid fit", official_hulls, T_A_H),
        ]
    ):
        for col, side in enumerate([1, 2]):
            ax = axes[row, col]
            for vertices, faces, color in [
                (collision.vertices, collision.faces, ref_color),
                (transform(T, mesh.vertices), mesh.faces, "#008473"),
            ]:
                triangles = vertices[:, [0, side]][faces] * 1000
                ax.add_collection(
                    PolyCollection(
                        triangles, facecolor=color, ec=color, lw=0.15, alpha=0.34
                    )
                )
            ax.set_aspect("equal")
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[side], hi[side]))
            ax.set_xlabel("x (mm)")
            ax.set_ylabel("yz"[col] + " (mm)")
            ax.set_title(title, loc="left", fontsize=10)
            ax.axvline(0, lw=0.6, color="#516079", ls="--")
            ax.axhline(0, lw=0.6, color="#516079", ls="--")
    fig.suptitle(
        "Full mesh (green)     /     Convex collision parts (purple)", fontsize=13
    )
    fig.savefig(out / "collision.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
