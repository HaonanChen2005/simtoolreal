"""Metric geometry for the independently reconstructed DexToolBench meshes."""

from itertools import product

import numpy as np

# SimToolRealEnvCfg.object_base_size and the convention in dextoolbench.objects
OBJECT_BASE_SIZE_M = 0.04


def grasp_box(handle_points_h: np.ndarray) -> dict:
    """Axis-aligned bounds in the handle frame. The origin is the sample mean."""
    lo = handle_points_h.min(axis=0)
    hi = handle_points_h.max(axis=0)
    size = hi - lo
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Invalid 3D handle bounds")
    return {
        "frame": "H",
        "center_m": ((lo + hi) / 2).tolist(),
        "size_m": size.tolist(),
        "object_base_size_m": OBJECT_BASE_SIZE_M,
        "policy_scale": (size / OBJECT_BASE_SIZE_M).tolist(),
    }


def transform(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply T_destination_source to one row per 3D point."""
    return points @ T[:3, :3].T + T[:3, 3]


def is_rigid_transform(T: np.ndarray) -> bool:
    """Check a homogeneous transform, allowing for estimated rotations."""
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return False
    rotation = T[:3, :3]
    return bool(
        np.allclose(T[3], [0, 0, 0, 1], atol=1e-6)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        and np.linalg.det(rotation) > 0
    )


def reframe_grasp_box(box: dict, T_H_H0: np.ndarray) -> dict:
    """Express the same physical box in H, without enlarging it to a new AABB."""
    center = T_H_H0[:3, :3] @ np.asarray(box["center_m"]) + T_H_H0[:3, 3]
    axes = T_H_H0[:3, :3].copy()
    # A box has no distinct positive/negative faces. Choose the equivalent
    # right-handed axes closest to H without changing the eight corners.
    if axes[1, 1] + axes[2, 2] < 0:
        axes[:, 1:] *= -1
    return {
        **box,
        "center_m": center.tolist(),
        "R_H_box": axes.tolist(),
    }


def grasp_corners(box: dict) -> np.ndarray:
    """Physical corners in the exported tool frame, in metres."""
    offsets = np.array(list(product((-0.5, 0.5), repeat=3))) * box["size_m"]
    return offsets @ np.asarray(box.get("R_H_box", np.eye(3))).T + box["center_m"]


def backproject(depth_mm, mask, K, T_W_C):
    """Use the orbit camera's optical depth and camera-to-mesh transform."""
    v, u = np.nonzero(mask & (depth_mm > 0))
    z = depth_mm[v, u] / 1000.0
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return transform(T_W_C, np.column_stack((x, y, z)))


def camera_pose(rotation_wxyz, translation_m):
    """T_C_W maps the author's metric mesh to the first optical camera frame."""
    from scipy.spatial.transform import Rotation

    # run_inference.get_meshes transposes the row-vector rotation. The external
    # depth path flips optical X and Y before passing points to PyTorch3D.
    R = Rotation.from_quat(np.asarray(rotation_wxyz)[[1, 2, 3, 0]]).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = translation_m
    return np.diag([-1, -1, 1, 1]) @ T


def align_asset(mesh_h, asset_a):
    """Estimate T_A_H by symmetric ICP. Both +X axes point toward the head.

    The hammer can have a different roll about its grip in the two frames.
    Use eight initial rolls and fit only a proper rotation and translation.
    """
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    tree_h, tree_a = cKDTree(mesh_h), cKDTree(asset_a)

    def correspondences(T):
        forward, i = tree_a.query(transform(T, mesh_h))
        reverse, j = tree_h.query(transform(np.linalg.inv(T), asset_a))
        return np.r_[forward, reverse], i, j

    best_score = np.inf
    for roll in range(0, 360, 45):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("x", roll, degrees=True).as_matrix()
        T[:3, 3] = asset_a.mean(0) - T[:3, :3] @ mesh_h.mean(0)
        for _ in range(60):
            distance, i, j = correspondences(T)
            # Suppress isolated surface differences such as a missing claw tip.
            keep = distance <= np.quantile(distance, 0.95)
            src = np.vstack((mesh_h, mesh_h[j]))[keep]
            dst = np.vstack((asset_a[i], asset_a))[keep]
            x, y = src.mean(0), dst.mean(0)
            u, _, vt = np.linalg.svd((src - x).T @ (dst - y))
            R = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
            fit = np.column_stack((R, y - R @ x))
            if np.allclose(T[:3], fit, rtol=0, atol=1e-8):
                break
            T[:3] = fit
        score = correspondences(T)[0].mean()
        if score < best_score:
            best_score = score
            best = T
    return best


def project(points_c, K):
    pixels = points_c @ K.T
    if not np.all(np.isfinite(pixels)) or np.any(pixels[:, 2] <= 0):
        raise ValueError("Mesh projection requires positive optical depth")
    return pixels[:, :2] / pixels[:, 2:]


def silhouette(vertices_c, faces, K, shape):
    """Rasterize the full outer silhouette, sampling the original pixel centers."""
    from PIL import Image, ImageDraw

    factor = 4
    pixels = np.rint(project(vertices_c, K) * factor).astype(np.int32)
    mask = Image.new("L", (shape[1] * factor, shape[0] * factor))
    draw = ImageDraw.Draw(mask)
    for tri in pixels[np.asarray(faces)]:
        draw.polygon(tri.ravel().tolist(), fill=1)
    return np.asarray(mask)[::factor, ::factor].astype(bool)


def fit_depth_pose(mesh, observed_c, initial):
    """Diagnostic point-to-plane ICP against the first masked depth frame."""
    import trimesh
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    surface, faces = trimesh.sample.sample_surface(mesh, 100_000, seed=42)
    normals = mesh.face_normals[faces]
    tree = cKDTree(surface)
    T = initial.copy()
    for _ in range(30):
        observed = transform(np.linalg.inv(T), observed_c)
        distances, nearest = tree.query(observed)
        nearest = np.asarray(nearest)
        # Reject distant depth samples, especially mixed pixels on the silhouette.
        keep = distances <= np.quantile(distances, 0.85)
        points = surface[nearest[keep]]
        n = normals[nearest[keep]]
        J = np.column_stack((np.cross(points, n), n))
        residual = np.sum((observed[keep] - points) * n, axis=1)
        delta = np.linalg.lstsq(J, residual, rcond=None)[0]
        step = np.eye(4)
        step[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix()
        step[:3, 3] = delta[3:]
        T = T @ step
    return T
