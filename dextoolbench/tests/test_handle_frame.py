"""Check the metric assets and camera transforms consumed after Issue 04."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from dextoolbench.mesh_geometry import grasp_box
from dextoolbench.prepare_sources import sha256

trimesh = pytest.importorskip("trimesh")


@pytest.fixture
def tool(tmp_path):
    """A small tool with distinct axes, off-center mass and a separate grip."""
    folder = tmp_path / "mesh"
    full = folder / "mesh_handle_frame"
    grip = folder / "handle_mesh_handle_frame"
    hulls = full / "mesh_handle_frame_collision"
    hulls.mkdir(parents=True)
    grip.mkdir()
    shape = trimesh.creation.box(extents=[0.12, 0.06, 0.04])
    shape.apply_translation([0.02, 0.01, -0.01])
    handle = trimesh.creation.box(extents=[0.08, 0.02, 0.01])
    for name, mesh in [(full, shape), (grip, handle)]:
        for ext in ("obj", "glb"):
            mesh.export(name / f"{name.name}.{ext}")
    shape.export(hulls / "decomp_0.obj")
    shape.export(hulls / "mesh_handle_frame.obj")
    (full / "mesh_handle_frame_decomposed.urdf").write_text(
        '<robot name="tool"><link name="tool"><inertial>'
        '<origin xyz="0.02 0.01 -0.01" rpy="0 0 0"/><mass value="1.5"/>'
        '<inertia ixx="3" ixy="0.1" ixz="0.2" iyy="4" iyz="-0.1" izz="5"/>'
        "</inertial></link></robot>"
    )
    pose = np.eye(4)
    pose[:3, 3] = [0.2, -0.1, 0.9]
    camera = pose.copy()
    camera[:3, 3] = [0.1, 0.03, 1.2]
    for name, matrix in [
        ("T_W_H", pose),
        ("T_C_H", camera),
        ("T_H_W", np.linalg.inv(pose)),
    ]:
        np.save(folder / f"{name}.npy", matrix)
    box = grasp_box(handle.vertices)
    (folder / "grasp_box.json").write_text(
        json.dumps(
            {
                **box,
                "surface_check": box,
                "crop": box,
                "T_W_H": pose.tolist(),
                "T_C_H": camera.tolist(),
                "mesh_sha256": sha256(full / "mesh_handle_frame.obj"),
                "collision_parts": 1,
            }
        )
    )
    return folder


# A nonzero translation and a quarter turn distinguish forward from inverse.
CHANGE = np.array(
    [[1, 0, 0, 0.004], [0, 0, -1, 0.003], [0, 1, 0, -0.002], [0, 0, 0, 1.0]]
)


def test_mesh_crop_and_camera_use_one_coordinate_change(tool):
    from dextoolbench.mesh_frame import align_handle_export

    align_handle_export(tool, CHANGE)
    for ext in ("glb", "obj"):
        full = trimesh.load_mesh(tool / f"mesh_handle_frame/mesh_handle_frame.{ext}")
        grip = trimesh.load_mesh(
            tool / f"handle_mesh_handle_frame/handle_mesh_handle_frame.{ext}"
        )
        np.testing.assert_allclose(full.centroid, [0.024, 0.013, 0.008], atol=1e-7)
        np.testing.assert_allclose(grip.centroid, [0.004, 0.003, -0.002], atol=1e-7)
        np.testing.assert_allclose(full.extents, [0.12, 0.04, 0.06], atol=1e-7)
    wh, hw, ch = (np.load(tool / f"{n}.npy") for n in ("T_W_H", "T_H_W", "T_C_H"))
    np.testing.assert_allclose(wh @ hw, np.eye(4), atol=1e-10)
    center = np.array([0.024, 0.013, 0.008, 1])
    np.testing.assert_allclose(wh @ center, [0.22, -0.09, 0.89, 1])
    np.testing.assert_allclose(ch @ center, [0.12, 0.04, 1.19, 1])
    box = json.loads((tool / "grasp_box.json").read_text())
    for region in (box, box["crop"], box["surface_check"]):
        np.testing.assert_allclose(region["center_m"], [0.004, 0.003, -0.002])
        np.testing.assert_allclose(region["policy_scale"], [2, 0.5, 0.25])
    np.testing.assert_allclose(box["T_C_H"], ch)
    assert box["mesh_sha256"] == sha256(
        tool / "mesh_handle_frame/mesh_handle_frame.obj"
    )


def test_collision_center_and_inertia_follow_the_mesh(tool):
    from dextoolbench.mesh_frame import align_handle_export

    align_handle_export(tool, CHANGE)
    folder = tool / "mesh_handle_frame"
    for name in ("mesh_handle_frame", "decomp_0"):
        hull = trimesh.load_mesh(folder / "mesh_handle_frame_collision" / f"{name}.obj")
        np.testing.assert_allclose(hull.centroid, [0.024, 0.013, 0.008], atol=1e-7)
        assert hull.is_convex and hull.is_watertight
    root = ET.parse(folder / "mesh_handle_frame_decomposed.urdf")
    origin = root.find("link/inertial/origin")
    mass = root.find("link/inertial/mass")
    inertia = root.find("link/inertial/inertia")
    assert origin is not None and mass is not None and inertia is not None
    assert float(mass.attrib["value"]) == 1.5
    np.testing.assert_allclose(
        np.fromstring(origin.attrib["xyz"], sep=" "), [0.024, 0.013, 0.008]
    )
    np.testing.assert_allclose(
        [float(inertia.attrib[k]) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")],
        [3, -0.2, 0.1, 5, 0.1, 4],
    )


@pytest.mark.parametrize(
    "bad",
    [
        np.diag([1, 1, -1, 1]),
        np.diag([1.5, 1, 1, 1]),
        np.diag([1, 1, 1, 0]),
        np.full((4, 4), np.nan),
    ],
)
def test_reject_mirroring_scaling_and_invalid_poses_before_writing(tool, bad):
    from dextoolbench.mesh_frame import align_handle_export

    before = {p: sha256(p) for p in tool.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="rigid"):
        align_handle_export(tool, bad)
    assert all(sha256(p) == digest for p, digest in before.items())


@pytest.mark.parametrize("fault", ["already_aligned", "stale_mesh", "linked_collision"])
def test_existing_frame_corrupt_data_and_links_are_not_rewritten(tool, fault):
    from dextoolbench.mesh_frame import align_handle_export

    full = tool / "mesh_handle_frame"
    if fault == "already_aligned":
        align_handle_export(tool, CHANGE)
    elif fault == "stale_mesh":
        (full / "mesh_handle_frame.obj").write_text("wrong version")
    else:
        target = full / "mesh_handle_frame_collision" / "decomp_0.obj"
        saved = tool.parent / "official.obj"
        target.rename(saved)
        target.symlink_to(saved)
    before = {p: sha256(p) for p in tool.rglob("*") if p.is_file()}
    with pytest.raises((FileExistsError, ValueError)):
        align_handle_export(tool, CHANGE)
    assert all(sha256(p) == digest for p, digest in before.items())


def test_rotated_grasp_box_does_not_grow_to_an_axis_aligned_envelope():
    from dextoolbench.mesh_geometry import grasp_box, grasp_corners, reframe_grasp_box

    points = np.array([[-0.04, -0.01, -0.006], [0.06, 0.02, 0.014]])
    box = grasp_box(points)
    # Direction change near a half-turn, with a small transverse tilt.
    change = np.eye(4)
    change[:3, :3] = [[0.96, 0.28, 0], [0.28, -0.96, 0], [0, 0, -1]]
    aligned = reframe_grasp_box(box, change)
    np.testing.assert_allclose(aligned["size_m"], box["size_m"])
    # A box can use either sign on two axes. Keep the signs nearest the target.
    assert np.all(np.diag(aligned["R_H_box"]) > 0)
    recovered = grasp_corners(aligned) @ change[:3, :3]
    np.testing.assert_allclose(recovered.min(0), points[0])
    np.testing.assert_allclose(recovered.max(0), points[1])


def test_claw_hammer_matches_official_face_and_claw_on_export(tool):
    from dextoolbench.data_paths import REPO
    from dextoolbench.mesh_frame import align_to_official

    reference = (
        REPO / "assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer_decomposed.urdf"
    )
    visual = tool / "mesh_handle_frame/mesh_handle_frame.obj"
    # Recover the frame of a known off-centre hammer, without copying the
    # reference mesh into the output or leaking its poses into the calculation.
    original = trimesh.load_mesh(reference.with_name("claw_hammer.obj"))
    change = np.diag([1.0, -1.0, -1.0, 1.0])
    change[:3, 3] = [0.003, -0.004, 0.001]
    source = original.copy().apply_transform(change)
    source.export(visual)
    source.export(visual.with_suffix(".glb"))
    path = tool / "grasp_box.json"
    data = json.loads(path.read_text())
    data["mesh_sha256"] = sha256(visual)
    path.write_text(json.dumps(data))
    align_to_official(tool, reference)
    result = trimesh.load_mesh(visual)
    np.testing.assert_allclose(result.bounds, original.bounds, atol=5e-4)
    np.testing.assert_allclose(
        np.load(tool / "T_H_H0.npy") @ change, np.eye(4), atol=0.005
    )
    assert json.loads(path.read_text())["reference_urdf_sha256"] == sha256(reference)
