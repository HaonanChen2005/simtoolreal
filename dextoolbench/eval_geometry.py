"""Measure imported tool geometry in the simulator's rigid-link frame."""

from __future__ import annotations

from typing import cast

import numpy as np

from dextoolbench.eval_inputs import EvaluationInputs


def verify_tool_geometry(stage, root_path: str, inputs: EvaluationInputs) -> dict:
    import trimesh
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from scipy.optimize import linear_sum_assignment

    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid() or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError(f"{root_path}: expected a live tool link in a metre-based stage")
    transforms = UsdGeom.XformCache()
    root_world = cast(Gf.Matrix4d, transforms.GetLocalToWorldTransform(root))
    link_world = cast(Gf.Matrix4d, root_world.RemoveScaleShear())
    world_to_link = link_world.GetInverse()
    visual, collision = [], []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        mesh_world = cast(Gf.Matrix4d, transforms.GetLocalToWorldTransform(prim))
        transform = np.asarray(mesh_world * world_to_link)
        in_link = points @ transform[:3, :3] + transform[3, :3]
        bounds = np.stack([in_link.min(axis=0), in_link.max(axis=0)])
        (collision if prim.HasAPI(UsdPhysics.CollisionAPI) else visual).append(bounds)

    if not visual or len(collision) != len(inputs.collision_meshes):
        raise ValueError(f"{root_path}: found {len(visual)} visual meshes and {len(collision)} collision meshes")
    visual_bounds = np.stack([np.min(visual, axis=(0, 1)), np.max(visual, axis=(0, 1))])
    expected_visual = trimesh.load_mesh(inputs.visual_mesh.path, process=False).bounds
    expected_collision = np.stack([
        trimesh.load_mesh(part.path, process=False).bounds for part in inputs.collision_meshes
    ])
    collision_bounds = np.stack(collision)
    differences = np.max(
        np.abs(collision_bounds[:, None] - expected_collision[None, :]), axis=(2, 3)
    )
    rows, columns = linear_sum_assignment(differences)
    visual_error = float(np.max(np.abs(visual_bounds - expected_visual)))
    collision_error = float(np.max(differences[rows, columns]))
    if max(visual_error, collision_error) > 1e-4:
        raise ValueError(
            f"{root_path}: imported geometry differs from source bounds "
            f"(visual {visual_error:.6g} m, collision {collision_error:.6g} m)"
        )
    return {
        "prim_path": str(root_path),
        "visual_bounds_m": visual_bounds.tolist(),
        "collision_bounds_m": collision_bounds[rows[np.argsort(columns)]].tolist(),
        "visual_max_bound_error_m": visual_error,
        "collision_max_bound_error_m": collision_error,
    }
