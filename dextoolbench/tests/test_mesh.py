"""Checks for the RGB-D, mesh and grasp-box files used in reproduction."""

import json

import numpy as np
import pytest
from PIL import Image

from dextoolbench.reconstruct_mesh import read_first_frame


@pytest.fixture
def demo(tmp_path):
    folder = tmp_path / "demo"
    for subdir in ("rgb", "depth", "masks"):
        (folder / subdir).mkdir(parents=True)
    (folder / "cam_K.txt").write_text("100 0 1\n0 100 1\n0 0 1\n")
    Image.new("RGB", (3, 2), "red").save(folder / "rgb/frame_0000.png")
    Image.fromarray(np.array([[0, 0, 0], [0, 875, 900]], np.uint16)).save(
        folder / "depth/frame_0000.png"
    )
    mask = Image.new("RGB", (3, 2))
    mask.putpixel((1, 1), (255, 255, 255))
    mask.save(folder / "masks/frame_0000.png")
    return folder


def test_first_frame_uses_metric_depth_and_pixel_intrinsics(demo):
    rgb, mask, depth, K = read_first_frame(demo)
    assert tuple(rgb[1, 1]) == (255, 0, 0)
    assert mask.dtype == bool and mask.sum() == 1
    assert depth[mask].item() == pytest.approx(0.875)
    assert K[0, 0] == 100 and K[1, 2] == 1


@pytest.mark.parametrize(
    "fault", ["shifted", "empty_depth", "8bit", "size", "empty_mask"]
)
def test_bad_first_frame_cannot_supply_metric_scale(demo, fault):
    depth = demo / "depth/frame_0000.png"
    mask = demo / "masks/frame_0000.png"
    if fault == "shifted":
        mask.rename(mask.with_name("frame_0001.png"))
    elif fault == "empty_depth":
        Image.new("I;16", (3, 2)).save(depth)
    elif fault == "8bit":
        Image.new("L", (3, 2), 200).save(depth)
    elif fault == "size":
        Image.new("L", (2, 2), 255).save(mask)
    else:
        Image.new("L", (3, 2)).save(mask)
    with pytest.raises((FileNotFoundError, ValueError)):
        read_first_frame(demo)


def test_missing_or_shifted_mask_is_rejected_before_reconstruction(demo):
    from dextoolbench.reconstruct_mesh import check_masks

    masks = demo / "masks"
    first = masks / "frame_0000.png"
    assert check_masks(demo, masks)["frame_0000.png"]
    first.rename(masks / "frame_0001.png")
    with pytest.raises(ValueError, match="frame"):
        check_masks(demo, masks)


@pytest.mark.parametrize("linked", [False, True])
def test_segmentation_preserves_existing_masks_and_linked_sources(
    demo, tmp_path, linked
):
    from dextoolbench.reconstruct_mesh import segment

    existing = demo / "masks"
    if linked:
        existing.rename(tmp_path / "official")
        existing.symlink_to(tmp_path / "official", target_is_directory=True)
    first = existing / "frame_0000.png"
    before = first.read_bytes(), first.stat().st_mtime_ns
    with pytest.raises(FileExistsError):
        segment(tmp_path / "tools", demo, existing, [[1, 1, 1], [2, 1, 1]])
    assert (first.read_bytes(), first.stat().st_mtime_ns) == before


def test_grasp_box_keeps_offset_metric_size_and_policy_scale_separate():
    from dextoolbench.mesh_geometry import grasp_box

    box = grasp_box(np.array([[-0.055, -0.01, -0.008], [0.045, 0.01, 0.008]]))
    np.testing.assert_allclose(box["center_m"], [-0.005, 0, 0])
    np.testing.assert_allclose(box["size_m"], [0.1, 0.02, 0.016])
    np.testing.assert_allclose(box["policy_scale"], [2.5, 0.5, 0.4])


def test_orbit_camera_pose_maps_masked_depth_into_the_mesh_frame():
    from dextoolbench.mesh_geometry import backproject

    depth_mm = np.array([[0, 500, 650], [0, 0, 0]], dtype=np.uint16)
    K = np.diag([100, 100, 1])
    # A 90-degree turn around Z followed by a translation in the mesh frame.
    T_W_C = np.array([[0, -1, 0, 0.2], [1, 0, 0, 0.1], [0, 0, 1, -0.4], [0, 0, 0, 1]])
    mask = np.array([[True, True, False], [False, False, False]])
    points = backproject(depth_mm, mask, K, T_W_C)
    np.testing.assert_allclose(points, [[0.2, 0.105, 0.1]])


def test_pytorch3d_mesh_pose_projects_onto_the_optical_image():
    from dextoolbench.mesh_geometry import camera_pose, transform

    # PyTorch3D has +x left, +y up. Rotate +x to -y in row-vector convention.
    h = 0.5**0.5
    T_C_W = camera_pose([h, 0, 0, h], [-0.2, -0.1, 1.0])
    np.testing.assert_allclose(
        transform(T_C_W, np.array([[0.1, 0, 0]])), [[0.2, 0.2, 1.0]]
    )
    assert np.linalg.det(T_C_W[:3, :3]) == pytest.approx(1)


def test_unrecorded_masks_cannot_be_used_for_a_b_reconstruction(demo):
    from dextoolbench.reconstruct_mesh import verify_object

    # A copied official mask can have exactly the expected name and size.
    with pytest.raises(ValueError, match="SAM 2"):
        verify_object(demo)


def test_alignment_finds_roll_and_offset_without_changing_the_tool_scale():
    from dextoolbench.mesh_geometry import align_asset, transform

    # Synthetic grip and an asymmetric head. The URDF frame differs by a
    # quarter turn about the grip and a 5 mm translation.
    rng = np.random.default_rng(33)
    handle = rng.uniform([-0.05, -0.01, -0.006], [0.05, 0.01, 0.006], (400, 3))
    head = rng.uniform([0.05, -0.04, -0.01], [0.08, 0.02, 0.01], (220, 3))
    mesh = np.vstack([handle, head])
    asset = np.column_stack([mesh[:, 0] + 0.005, -mesh[:, 2], mesh[:, 1]])
    T_A_H = align_asset(mesh, asset[::-1])
    np.testing.assert_allclose(transform(T_A_H, mesh), asset, atol=1e-7)
    assert np.linalg.det(T_A_H[:3, :3]) == pytest.approx(1)


def test_orbit_requires_one_pose_and_depth_for_each_rgb_frame(demo):
    from dextoolbench.reconstruct_mesh import check_orbit

    np.save(demo / "cam_poses.npy", np.eye(4)[None])
    check_orbit(demo)
    np.save(demo / "cam_poses.npy", np.repeat(np.eye(4)[None], 2, axis=0))
    with pytest.raises(ValueError, match="orbit"):
        check_orbit(demo)
    np.save(demo / "cam_poses.npy", np.eye(4)[None])
    (demo / "depth/frame_0000.png").unlink()
    with pytest.raises(ValueError, match="orbit"):
        check_orbit(demo)


@pytest.mark.parametrize("changed", ["camera_pose", "depth"])
def test_orbit_rejects_changed_inputs_with_the_same_frame_ids(demo, changed):
    from dextoolbench.reconstruct_mesh import check_orbit, orbit_input_digests

    np.save(demo / "cam_poses.npy", np.eye(4)[None])
    names, _, _ = check_orbit(demo)
    (demo / "orbit.json").write_text(
        json.dumps({"inputs_sha256": orbit_input_digests(demo, names)})
    )
    check_orbit(demo)
    if changed == "camera_pose":
        pose = np.eye(4)
        pose[2, 3] = 0.01
        np.save(demo / "cam_poses.npy", pose[None])
    else:
        Image.new("I;16", (3, 2), 1000).save(demo / "depth/frame_0000.png")
    with pytest.raises(ValueError, match="Changed orbit"):
        check_orbit(demo)


def test_missing_part_cannot_define_a_handle_frame(demo):
    from dextoolbench.reconstruct_mesh import part_points

    np.save(demo / "cam_poses.npy", np.eye(4)[None])
    Image.new("L", (3, 2)).save(demo / "masks/frame_0000.png")
    with pytest.raises(ValueError, match="points"):
        part_points(demo, demo / "masks")


def test_metric_mesh_projects_back_to_the_expected_pixels():
    from dextoolbench.mesh_geometry import silhouette

    vertices = np.array([[0.0, 0, 1], [0.02, 0, 1], [0, 0.02, 1]])
    K = np.array([[100, 0, 3], [0, 100, 2], [0, 0, 1]])
    mask = silhouette(vertices, [[0, 1, 2]], K, (6, 8))
    assert set(zip(*np.nonzero(mask))) == {
        (2, 3),
        (2, 4),
        (2, 5),
        (3, 3),
        (3, 4),
        (4, 3),
    }


def test_derived_collision_keeps_the_full_mesh_origin_and_scale(tmp_path):
    import xml.etree.ElementTree as ET

    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("coacd")
    pytest.importorskip("tyro")
    from dextoolbench.generate_collision_meshes import decompose_urdf

    visual = trimesh.creation.box(extents=[0.1, 0.03, 0.02])
    visual.apply_translation([0.03, -0.02, 0.01])
    mesh_path = tmp_path / "mesh_handle_frame.obj"
    visual.export(mesh_path)
    urdf = mesh_path.with_suffix(".urdf")
    urdf.write_text(
        '<robot name="tool"><link name="tool">'
        '<visual><geometry><mesh filename="mesh_handle_frame.obj"/></geometry></visual>'
        '<collision><origin xyz="0 0 0" rpy="0 0 0"/></collision>'
        '<inertial><density value="400.0"/></inertial></link></robot>'
    )
    decompose_urdf(urdf)
    root = ET.parse(tmp_path / "mesh_handle_frame_decomposed.urdf")
    exported = root.find("link/visual/geometry/mesh")
    assert exported is not None and exported.get("filename") == mesh_path.name
    parts = []
    for collision in root.findall("link/collision"):
        origin = collision.find("origin")
        assert origin is not None and origin.get("xyz") == "0 0 0"
        mesh = collision.find("geometry/mesh")
        assert mesh is not None and mesh.get("scale") == "1 1 1"
        parts.append(trimesh.load_mesh(tmp_path / mesh.attrib["filename"]))
    np.testing.assert_allclose(
        trimesh.util.concatenate(parts).bounds, visual.bounds, atol=1e-5
    )


def test_repeated_decomposition_does_not_replace_saved_collision_data(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("coacd")
    pytest.importorskip("tyro")
    from dextoolbench.generate_collision_meshes import decompose_urdf

    saved = tmp_path / "tool_collision"
    saved.mkdir()
    (saved / "decomp_0.obj").write_text("old result")
    trimesh.creation.box().export(tmp_path / "tool.obj")
    path = tmp_path / "tool.urdf"
    path.write_text(
        '<robot name="tool"><link name="tool"><visual><geometry>'
        '<mesh filename="tool.obj"/></geometry></visual></link></robot>'
    )
    with pytest.raises(FileExistsError):
        decompose_urdf(path)
    assert (saved / "decomp_0.obj").read_text() == "old result"


def test_urdf_audit_applies_mesh_scale_and_origin_but_not_inertial_offset(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    from dextoolbench.mesh_review import asset_geometry

    trimesh.creation.box(extents=[100, 20, 10]).export(tmp_path / "box.obj")
    path = tmp_path / "tool.urdf"
    block = (
        '<origin xyz="0.05 0 0" rpy="0 0 1.5707963267948966"/>'
        '<geometry><mesh filename="box.obj" scale=".001 .001 .001"/></geometry>'
    )
    path.write_text(
        f'<robot name="tool"><link name="tool"><visual>{block}</visual>'
        f'<collision>{block}</collision><inertial><origin xyz="1 0 0"/>'
        "</inertial></link></robot>"
    )
    visual, collision, count = asset_geometry(path)
    assert count == 1
    for mesh in (visual, collision):
        np.testing.assert_allclose(mesh.extents, [0.02, 0.1, 0.01])
        np.testing.assert_allclose(mesh.centroid, [0.05, 0, 0], atol=1e-7)


def test_one_mislabelled_edge_view_does_not_enlarge_the_grasp_box(tmp_path):
    from dextoolbench.reconstruct_mesh import supported_handle_points

    # Three views see the handle. In just one view, an extra far-away pixel
    # from the tool head leaks into the handle mask. A fourth view is occluded.
    orbit, masks = tmp_path / "orbit", tmp_path / "handle"
    for path in [orbit / "depth", orbit / "rgb", masks]:
        path.mkdir(parents=True)
    np.save(orbit / "cam_poses.npy", np.repeat(np.eye(4)[None], 4, axis=0))
    np.savetxt(orbit / "cam_K.txt", np.diag([100, 100, 1]))
    for i in range(4):
        name = f"frame_{i:04d}.png"
        Image.new("RGB", (10, 2)).save(orbit / "rgb" / name)
        Image.new("I;16", (10, 2), 500 if i == 3 else 1000).save(orbit / "depth" / name)
        mask = Image.new("L", (10, 2))
        mask.putpixel((1, 0), 255)
        if i == 0:
            mask.putpixel((8, 0), 255)
        mask.save(masks / name)
    samples = np.array([[0.015, 0.005, 1], [0.085, 0.005, 1]])
    np.testing.assert_allclose(
        supported_handle_points(orbit, masks, samples), samples[:1]
    )


def test_decomposition_rejects_a_second_visual_scale(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("coacd")
    pytest.importorskip("tyro")
    from dextoolbench.generate_collision_meshes import decompose_urdf

    trimesh.creation.box(extents=[0.1, 0.02, 0.02]).export(tmp_path / "tool.obj")
    urdf = tmp_path / "tool.urdf"
    urdf.write_text(
        '<robot name="tool"><link name="tool"><visual><geometry>'
        '<mesh filename="tool.obj" scale="0.001 0.001 0.001"/></geometry></visual>'
        "</link></robot>"
    )
    with pytest.raises(ValueError, match="scale"):
        decompose_urdf(urdf)
    assert not (tmp_path / "tool_decomposed.urdf").exists()


def test_depth_check_corrects_a_rigid_offset_without_changing_the_mesh():
    trimesh = pytest.importorskip("trimesh")
    from dextoolbench.mesh_geometry import fit_depth_pose, transform

    mesh = trimesh.creation.box(extents=[0.12, 0.03, 0.02])
    points = trimesh.sample.sample_surface(mesh, 3000, seed=41)[0]
    observed = points + [0.18, 0.03, 0.85]
    initial = np.eye(4)
    initial[:3, 3] = [0.181, 0.028, 0.853]
    original = mesh.vertices.copy()
    fitted = fit_depth_pose(mesh, observed, initial)
    np.testing.assert_allclose(transform(fitted, points), observed, atol=1e-5)
    np.testing.assert_array_equal(mesh.vertices, original)
    np.testing.assert_array_equal(initial[:3, 3], [0.181, 0.028, 0.853])


def test_frame_change_preserves_grasp_region_in_camera_coordinates():
    from itertools import product

    from dextoolbench.mesh_geometry import grasp_box, reframe_grasp_box

    # A half turn about the handle plus a translation of the local origin.
    old = grasp_box(np.array([[-0.04, -0.01, -0.006], [0.06, 0.02, 0.014]]))
    change = np.array(
        [[1, 0, 0, 0.001], [0, -1, 0, -0.002], [0, 0, -1, 0.003], [0, 0, 0, 1]]
    )
    new = reframe_grasp_box(old, change)
    np.testing.assert_allclose(new["center_m"], [0.011, -0.007, -0.001])
    np.testing.assert_allclose(new["policy_scale"], [2.5, 0.75, 0.5])
    # The box's physical corners in the original frame must be unchanged.
    offsets = np.asarray(list(product((-0.5, 0.5), repeat=3))) * new["size_m"]
    corners = offsets @ np.array(new["R_H_box"]).T + new["center_m"]
    world = (corners - [0.001, -0.002, 0.003]) * [1, -1, -1]
    np.testing.assert_allclose(world.min(0), [-0.04, -0.01, -0.006])
    np.testing.assert_allclose(world.max(0), [0.06, 0.02, 0.014])


def test_registered_collision_entry_reuses_existing_files(tmp_path, monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("coacd")
    pytest.importorskip("tyro")
    from dextoolbench.generate_collision_meshes import decompose_object
    from dextoolbench.objects import NAME_TO_OBJECT, Object

    # Register an isolated tool so this regression never needs to regenerate an
    # official mesh, even when run against the previous command.
    mesh = tmp_path / "fixture.obj"
    trimesh.creation.box([0.08, 0.02, 0.02]).export(mesh)
    urdf = mesh.with_suffix(".urdf")
    urdf.write_text(
        '<robot name="fixture"><link name="tool"><visual><geometry>'
        '<mesh filename="fixture.obj"/></geometry></visual></link></robot>'
    )
    tool = Object(urdf_path=urdf, scale=(2, 0.5, 0.5), need_vhacd=False)
    monkeypatch.setitem(NAME_TO_OBJECT, "fixture", tool)
    n = decompose_object("fixture")
    old = {
        p: (p.read_bytes(), p.stat().st_mtime_ns)
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    assert decompose_object("fixture") == n
    assert all(
        (p.read_bytes(), p.stat().st_mtime_ns) == data for p, data in old.items()
    )


def test_surface_check_rejects_wrong_rendered_mask_size(demo):
    from dextoolbench.reconstruct_mesh import supported_handle_points

    np.save(demo / "cam_poses.npy", np.eye(4)[None])
    Image.new("L", (5, 4), 255).save(demo / "masks/frame_0000.png")
    with pytest.raises(ValueError, match="sizes differ"):
        supported_handle_points(demo, demo / "masks", np.array([[0, 0, 0.875]]))
