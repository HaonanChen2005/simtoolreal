"""Read-only verification with the URDF loader used by the simulation project."""

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from yourdfpy import URDF

ROOT = Path("outputs/reproduction/B/derived/hammer/claw_hammer/swing_down/v1")
ASSET = ROOT / "mesh/mesh_handle_frame/mesh_handle_frame_decomposed.urdf"
OFFICIAL = Path(
    "assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer_decomposed.urdf"
)


def check(path, expected_count):
    # yourdfpy merges the parts unless force_collision_mesh is disabled.
    model = URDF.load(
        str(path),
        build_collision_scene_graph=True,
        load_collision_meshes=True,
        force_collision_mesh=False,
    )
    link = model.robot.links[0]
    visual = list(model.scene.geometry.values())
    parts = list(model.collision_scene.geometry.values())
    assert len(visual) == 1 and len(parts) == len(link.collisions) == expected_count
    print(path)
    print(
        "mass kg", link.inertial.mass, "inertial origin m", link.inertial.origin[:3, 3]
    )
    for item in link.visuals + link.collisions:
        np.testing.assert_allclose(item.origin, np.eye(4))
        np.testing.assert_allclose(item.geometry.mesh.scale, 1.0)
    print(
        "One visual and", len(parts), "collision meshes, identity origins, unit scales"
    )
    assert all(m.is_watertight and m.is_convex and m.volume > 0 for m in parts)
    print("All parts closed, convex and positive volume")
    print("Visual bounds (m)", model.scene.bounds)
    print("Collision bounds (m)", model.collision_scene.bounds)
    print(
        "Largest difference of axis-aligned bounds (mm)",
        np.abs(model.scene.bounds - model.collision_scene.bounds).max() * 1000,
    )
    print("Texture dimensions", visual[0].visual.material.image.size)
    # The claw is thinner than the striking end in the last 3 mm at either
    # end of the head. Check its physical side independently of the ICP fit.
    x, y, _ = visual[0].vertices.T
    tip = np.ptp(x[y > y.max() - 0.003])
    face = np.ptp(x[y < y.min() + 0.003])
    assert tip < face and x[y > y.max() - 0.003].min() > 0
    print("+Y claw / -Y striking face, X spans at tips (mm)", tip * 1000, face * 1000)
    return visual[0]


if __name__ == "__main__":
    mesh = check(ASSET, 4)
    glb = trimesh.load_mesh(ASSET.with_name("mesh_handle_frame.glb"))
    distance = np.max(cKDTree(glb.vertices).query(mesh.vertices)[0])
    print("OBJ to GLB max distance (m)", distance)
    assert distance < 1e-6 and len(mesh.faces) == len(glb.faces)
    check(OFFICIAL, 5)
    T = np.load(ROOT / "review/T_A_H.npy")
    rot = Rotation.from_matrix(T[:3, :3])
    assert rot.magnitude() < np.deg2rad(0.1) and np.linalg.norm(T[:3, 3]) < 1e-4
    print("B to official rigid fit, angle (degrees)", np.rad2deg(rot.magnitude()))
    print("Translation residual (mm)", T[:3, 3] * 1000)
    print("rotation determinant", np.linalg.det(T[:3, :3]))
