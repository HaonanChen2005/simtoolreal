"""Change the local coordinates of an unpublished Issue 04 handle export."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import OFFICIAL_DATA, check_output
from dextoolbench.mesh_geometry import align_asset, reframe_grasp_box
from dextoolbench.prepare_sources import sha256


def asset_geometry(urdf: Path):
    """Apply URDF scales and geometry origins in the single tool link frame."""
    links = ET.parse(urdf).findall("link")
    if len(links) != 1:
        raise ValueError(f"Expected one tool link in {urdf}")

    def load(element):
        spec = element.find("geometry/mesh")
        mesh = trimesh.load_mesh(urdf.parent / spec.attrib["filename"])
        mesh.apply_scale(np.fromstring(spec.get("scale", "1 1 1"), sep=" "))
        origin = element.find("origin")
        if origin is not None:
            T = np.eye(4)
            angles = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            T[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
            T[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            mesh.apply_transform(T)
        return mesh

    visual = load(links[0].find("visual"))
    parts = [load(col) for col in links[0].findall("collision")]
    if not parts:
        raise ValueError(f"No collision geometry in {urdf}")
    return visual, trimesh.util.concatenate(parts), len(parts)


def sample_surface(surface):
    return trimesh.sample.sample_surface(surface, 4000, seed=42)[0]


def _transform_obj(path: Path, change: np.ndarray) -> None:
    """Keep OBJ indices, groups, texture coordinates and vertex colors verbatim."""
    lines = path.read_text().splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith(("v ", "vn ")):
            kind, x, y, z, *extra = line.split()
            v = change[:3, :3] @ np.array([float(x), float(y), float(z)])
            if kind == "v":
                v += change[:3, 3]
            lines[i] = " ".join([kind, *(f"{a:.12g}" for a in v), *extra]) + "\n"
    path.write_text("".join(lines))


def _transform_inertia(path: Path, change: np.ndarray) -> None:
    """Update the existing CoACD mass properties about the same physical COM."""
    tree = ET.parse(path)
    origin = tree.find("link/inertial/origin")
    tensor = tree.find("link/inertial/inertia")
    if origin is None or tensor is None or origin.get("rpy") != "0 0 0":
        raise ValueError(f"Expected a link-aligned inertial frame in {path}")
    R = change[:3, :3]
    center = R @ np.fromstring(origin.attrib["xyz"], sep=" ") + change[:3, 3]
    origin.set("xyz", " ".join(f"{v:.12g}" for v in center))
    # The URDF inertia is relative to the center of mass, not the link origin.
    components = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
    xx, xy, xz, yy, yz, zz = (float(tensor.attrib[k]) for k in components)
    I = R @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ R.T
    for k, value in zip(components, I[np.triu_indices(3)]):
        tensor.set(k, f"{value:.12g}")
    tree.write(path, xml_declaration=True, encoding="utf-8")


def align_handle_export(
    folder: Path, T_H_H0: np.ndarray, *, reference: Path | None = None
) -> None:
    """Bake H0 -> H in the staged geometry and the inverse into its poses."""
    check_output(folder, OFFICIAL_DATA)
    if folder.absolute() != folder.resolve() or any(
        p.is_symlink() or (p.is_file() and p.stat().st_nlink > 1)
        for p in folder.rglob("*")
    ):
        raise FileExistsError(f"Refusing to write linked geometry in {folder}")
    if T_H_H0.shape != (4, 4):
        raise ValueError("Expected a 4x4 rigid transformation")
    R = T_H_H0[:3, :3]
    if (
        not np.isfinite(T_H_H0).all()
        or not np.allclose(T_H_H0[3], [0, 0, 0, 1], rtol=0, atol=1e-10)
        or not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-8)
        or np.linalg.det(R) < 0
    ):
        raise ValueError("Expected a proper rigid transformation from H0 to H")
    path = folder / "grasp_box.json"
    box = json.loads(path.read_text())
    full = folder / "mesh_handle_frame"
    if "T_H_H0" in box:
        raise FileExistsError("The handle coordinates have already been aligned")
    if sha256(full / "mesh_handle_frame.obj") != box["mesh_sha256"]:
        raise ValueError("Grasp box and mesh versions differ")
    for key in ("T_W_H", "T_C_H"):
        if not np.allclose(np.load(folder / f"{key}.npy"), box[key], rtol=0, atol=1e-9):
            raise ValueError(f"Pose and grasp box disagree: {key}")
    if not np.allclose(
        np.load(folder / "T_H_W.npy") @ box["T_W_H"], np.eye(4), atol=1e-8
    ):
        raise ValueError("Inconsistent handle transforms")
    for directory in (full, folder / "handle_mesh_handle_frame"):
        _transform_obj(directory / f"{directory.name}.obj", T_H_H0)
        glb = directory / f"{directory.name}.glb"
        mesh = trimesh.load_mesh(glb, process=False)
        mesh.apply_transform(T_H_H0)
        mesh.export(glb)

    collision = full / "mesh_handle_frame_collision"
    for name in [
        "mesh_handle_frame",
        *(f"decomp_{i}" for i in range(box["collision_parts"])),
    ]:
        _transform_obj(collision / f"{name}.obj", T_H_H0)
    _transform_inertia(full / "mesh_handle_frame_decomposed.urdf", T_H_H0)

    inv = np.linalg.inv(T_H_H0)
    for key in ("T_W_H", "T_C_H"):
        pose = np.asarray(box[key]) @ inv
        np.save(folder / f"{key}.npy", pose)
        box[key] = pose.tolist()
    np.save(folder / "T_H_W.npy", np.linalg.inv(box["T_W_H"]))

    for key in ("crop", "surface_check"):
        box[key] = reframe_grasp_box(box[key], T_H_H0)
    box = reframe_grasp_box(box, T_H_H0)
    np.save(folder / "T_H_H0.npy", T_H_H0)
    box["T_H_H0"] = T_H_H0.tolist()
    if reference is not None:
        box["reference_urdf_sha256"] = sha256(reference)
        box["reference_urdf"] = reference.name
    box["source_mesh_sha256"] = box["mesh_sha256"]
    box["mesh_sha256"] = sha256(full / "mesh_handle_frame.obj")
    path.write_text(json.dumps(box, indent=2, allow_nan=False) + "\n")


def align_to_official(folder: Path, reference: Path) -> None:
    """Fit the independently exported visual to the chosen tool link, once."""
    source = trimesh.load_mesh(folder / "mesh_handle_frame/mesh_handle_frame.obj")
    target, _, _ = asset_geometry(reference)
    change = align_asset(sample_surface(source), sample_surface(target))
    align_handle_export(folder, change, reference=reference)
