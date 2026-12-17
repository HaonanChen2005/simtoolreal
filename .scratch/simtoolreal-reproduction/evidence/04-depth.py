"""Check the front surface in the original camera. Never modify a saved pose."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import WORK_ROOT, check_output
from dextoolbench.reconstruct_mesh import read_first_frame

ROOT = WORK_ROOT / "B/derived/hammer/claw_hammer/swing_down/v1"


def scene_for(mesh):
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(
        np.array(mesh.vertices, np.float32), np.array(mesh.faces, np.uint32)
    )
    return scene


def cast(scene, T_C_H, optical):
    R, t = T_C_H[:3, :3], T_C_H[:3, 3]
    rays = np.empty((*optical.shape[:2], 6), dtype=np.float32)
    rays[..., :3] = -R.T @ t
    rays[..., 3:] = optical @ R
    hit = scene.cast_rays(rays)
    # A unit z component in the optical frame makes ray parameter t equal to z.
    return hit["t_hit"].numpy(), hit["primitive_normals"].numpy()


def fit_visible(scene, initial, optical, mask, depth, K):
    """Estimate a diagnostic rigid pose using only the frontmost intersections."""
    T = initial.copy()
    z, _ = cast(scene, T, optical)
    delta = np.argwhere(mask).mean(0) - np.argwhere(np.isfinite(z)).mean(0)
    T[:2, 3] += delta[::-1] * T[2, 3] / K.diagonal()[:2]
    z, _ = cast(scene, T, optical)
    overlap = mask & np.isfinite(z) & (depth > 0)
    T[:3, 3] += T[:3, 3] * np.median((depth - z)[overlap]) / T[2, 3]

    # Restrict ray casting to the measured silhouette's rectangle. The pose
    # increments minimize point-to-plane residuals, with 3 mm Huber weighting.
    v, u = np.nonzero(mask)
    window = np.s_[v.min() : v.max() + 1, u.min() : u.max() + 1]
    rays = optical[window]
    for _ in range(24):
        z, normal = cast(scene, T, rays)
        ok = mask[window] & np.isfinite(z) & (depth[window] > 0)
        R, t = T[:3, :3], T[:3, 3]
        p = (rays[ok] * z[ok, None] - t) @ R
        q = (rays[ok] * depth[window][ok, None] - t) @ R
        n = normal[ok]
        J = np.column_stack((np.cross(p, n), n))
        r = ((q - p) * n).sum(1)
        weight = np.sqrt(np.minimum(1.0, 0.003 / np.maximum(abs(r), 1e-7)))
        step = np.linalg.lstsq(J * weight[:, None], r * weight, rcond=None)[0]
        D = np.eye(4)
        D[:3, :3] = Rotation.from_rotvec(step[:3]).as_matrix()
        D[:3, 3] = step[3:]
        T = T @ D
    return T


def inspect_views(scene, poses, optical, mask, depth, rgb):
    y, x = np.nonzero(mask)
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 6.8), layout="constrained")
    report = {}
    for i, (name, T) in enumerate(poses.items()):
        z, _ = cast(scene, T, optical)
        hit = np.isfinite(z) & (z > 0)
        valid = mask & hit & (depth > 0)
        delta = np.where(valid, 1000 * (z - depth), np.nan)
        iou = (mask & hit).sum() / (mask | hit).sum()
        med, p95, maximum = np.percentile(np.abs(delta[valid]), [50, 95, 100])
        report[name] = {
            "T_C_H": T.tolist(),
            "first_hit_iou": float(iou),
            "overlap_pixels": int(valid.sum()),
            "median_signed_z_mm": float(np.median(delta[valid])),
            "abs_z_error_mm": {
                "median": float(med),
                "p95": float(p95),
                "max": float(maximum),
            },
        }
        print(
            name,
            "IoU",
            round(iou, 4),
            "pixels",
            valid.sum(),
            "absolute z error median/P95/max mm",
            np.round([med, p95, maximum], 3),
        )
        axes[0, i].imshow(rgb, interpolation="nearest")
        axes[0, i].contour(mask, [0.5], colors="#24d4c1", linewidths=1.3)
        axes[0, i].contour(hit, [0.5], colors="#ffba42", linewidths=1.3)
        axes[0, i].set_title(f"{name}    /    IoU {iou:.3f}", fontsize=11, loc="left")
        axes[1, i].imshow(rgb, alpha=0.15)
        im = axes[1, i].imshow(
            delta, vmin=-25, vmax=25, cmap="RdBu_r", interpolation="nearest"
        )
        axes[1, i].set_title(
            f"Median |z error|   {med:.2f} mm", loc="left", fontsize=11
        )
        for ax in axes[:, i]:
            ax.set(xlim=(x.min() - 16, x.max() + 19), ylim=(y.max() + 20, y.min() - 19))
            ax.set_axis_off()
    fig.colorbar(
        im,
        ax=axes[1, :],
        location="bottom",
        shrink=0.55,
        aspect=42,
        label="First visible surface minus measured depth (mm)",
    )
    fig.suptitle(
        "Frame 0000     /     SAM 2 mask (green) and first-hit contour (orange)",
        fontsize=14,
    )
    return report, fig


def visible_pose(full, original, T_H_H0, rays, mask, depth, K):
    # Run the same numerical fit in the measured frame. Changing ICP's origin
    # would change its linearization. Only convert the final pose for export.
    inv = np.linalg.inv(T_H_H0)
    measured = scene_for(full.copy().apply_transform(inv))
    return fit_visible(measured, original @ T_H_H0, rays, mask, depth, K) @ inv


def main(root=ROOT):
    full = trimesh.load_mesh(root / "mesh/mesh_handle_frame/mesh_handle_frame.obj")
    rgb, mask, depth, K = read_first_frame(root / "demo")
    scene = scene_for(full)
    v, u = np.indices(mask.shape)
    rays = np.stack(
        [(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(v)], axis=-1
    )
    original = np.load(root / "mesh/T_C_H.npy")
    nearest = np.load(root / "review/T_C_H_depth_check.npy")
    change = np.load(root / "mesh/T_H_H0.npy")
    visible = visible_pose(full, original, change, rays, mask, depth, K)
    poses = {
        "SAM 3D Objects": original,
        "Nearest surface": nearest,
        "Visible surface": visible,
    }
    report, figure = inspect_views(scene, poses, rays, mask, depth, rgb)
    # Inspect connectivity only on a copy with coincident UV seams welded.
    full.merge_vertices(merge_tex=True, merge_norm=True)
    outer, inner = sorted(
        full.split(only_watertight=False), key=lambda m: m.volume, reverse=True
    )
    for shell in [outer, inner]:
        assert shell.is_watertight and shell.is_winding_consistent
        print(
            "Closed shell",
            len(shell.vertices),
            "vertices",
            len(shell.faces),
            "triangles, signed volume (cm3)",
            shell.volume * 1e6,
        )
    assert outer.volume > 0 and inner.volume < 0
    outside = scene_for(outer)
    samples = np.vstack((inner.vertices, inner.triangles_center)).astype(np.float32)
    inside = outside.compute_occupancy(samples, nsamples=5).numpy()
    assert (inside == 1).all()
    print("Inner vertices and triangle centers inside outer shell", len(inside))
    print(
        "Separation min / median / max (mm)",
        np.percentile(outside.compute_distance(samples).numpy() * 1000, [0, 50, 100]),
    )
    destination = root / "visible_check"
    check_output(destination, root / "demo")
    if destination.is_symlink() or destination.resolve() != destination:
        raise ValueError("Linked output directory")
    if destination.exists():
        np.testing.assert_allclose(
            visible, np.load(destination / "T_C_H_visible.npy"), atol=1e-6
        )
    else:
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "visible_check"
            stage.mkdir()
            np.save(stage / "T_C_H_visible.npy", visible)
            (stage / "first_hit.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
            figure.savefig(stage / "first_hit.png", dpi=150, bbox_inches="tight")
            stage.rename(destination)
    plt.close(figure)


if __name__ == "__main__":
    main()
