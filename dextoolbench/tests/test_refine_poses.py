"""Camera-frame refinement of previously tracked RGB-D demonstrations."""

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from dextoolbench.refine_poses import refine_track


def plate(tmp_path, *, width=0.12, height=0.06):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("open3d")
    mesh = tmp_path / "mesh.obj"
    trimesh.creation.box(extents=[width, height, 0.004]).export(mesh)
    demo = tmp_path / "demo"
    for stream in ("rgb", "depth", "masks"):
        (demo / stream).mkdir(parents=True)
    (demo / "cam_K.txt").write_text("400 0 80\n0 400 60\n0 0 1\n")
    return demo, mesh


def write_frame(demo, i, depth, mask):
    name = f"frame_{i:04d}.png"
    Image.new("RGB", (160, 120)).save(demo / "rgb" / name)
    Image.fromarray(depth).save(demo / "depth" / name)
    Image.fromarray(mask).save(demo / "masks" / name)


def test_depth_corrects_an_axial_jump_in_a_tracked_tool(tmp_path):
    # A 120 mm plate at 600 mm has an 80 px span under f = 400 px.
    demo, mesh = plate(tmp_path)
    for i, z in enumerate((600, 604, 608)):
        depth = np.zeros((120, 160), dtype=np.uint16)
        depth[40:81, 40:121] = z
        write_frame(demo, i, depth, depth > 0)
    source = {
        "poses_cam": [[0, 0, z, 0, 0, 0, 1] for z in (0.73, 0.606, 0.74)],
        "timestamps_s": [0, 1 / 30, 2 / 30],
        "registration_frame": 1,
        "lost_frames": [],
    }
    result = refine_track(demo, mesh, source)
    assert [pose[2] for pose in result["poses_cam"]] == pytest.approx(
        [0.602, 0.606, 0.610], abs=0.001
    )
    assert result["timestamps_s"] == [0, 1 / 30, 2 / 30]
    assert source["poses_cam"][0][2] == 0.73


def test_both_directions_recover_a_rotating_plate_from_an_edge_on_pose(tmp_path):
    demo, mesh = plate(tmp_path)
    v, u = np.indices((120, 160))
    y = (v - 60) / 400
    # Independent intersection of a camera ray with the front face in metres.
    for i, angle in enumerate(np.deg2rad([20, 25, 30, 35, 40])):
        x0 = 0.004 * (i - 2)
        z = (0.602 * np.cos(angle) - 0.002) / (np.cos(angle) - y * np.sin(angle))
        x_local = (u - 80) / 400 * z - x0
        y_local = (y * z - 0.002 * np.sin(angle)) / np.cos(angle)
        inside = (abs(x_local) <= 0.06) & (abs(y_local) <= 0.03)
        write_frame(demo, i, np.rint(1000 * z * inside).astype("uint16"), inside)
    anchor = [0, 0, 0.602, *Rotation.from_euler("x", 30, degrees=True).as_quat()]
    wrong = [0, 0, 0.72, *Rotation.from_euler("x", 85, degrees=True).as_quat()]
    source = {
        "poses_cam": [wrong, wrong, anchor, wrong, wrong],
        "registration_frame": 2,
        "lost_frames": [],
    }
    result = refine_track(demo, mesh, source)
    poses = np.array(result["poses_cam"])
    angles = Rotation.from_quat(poses[:, 3:]).as_euler("xyz", degrees=True)
    assert angles[:, 0] == pytest.approx([20, 25, 30, 35, 40], abs=3)
    assert poses[:, 0] == pytest.approx([-0.008, -0.004, 0, 0.004, 0.008], abs=0.002)


def test_motion_alone_cannot_fill_an_unobserved_frame(tmp_path):
    demo, mesh = plate(tmp_path)
    for i in range(2):
        depth = np.zeros((120, 160), dtype=np.uint16)
        depth[40:81, 40:121] = 600
        mask = depth > 0
        if i:
            depth.fill(0)
        write_frame(demo, i, depth, mask)
    source = {
        "poses_cam": [[0, 0, 0.602, 0, 0, 0, 1]] * 2,
        "registration_frame": 0,
        "lost_frames": [],
    }
    with pytest.raises(ValueError, match="frame_0001"):
        refine_track(demo, mesh, source)


def test_current_foundationpose_estimate_recovers_a_fast_motion(tmp_path):
    demo, mesh = plate(tmp_path, width=0.03, height=0.03)
    for i, u in enumerate((60, 100)):
        depth = np.zeros((120, 160), dtype=np.uint16)
        depth[50:71, u - 10 : u + 11] = 600
        mask = depth > 0
        write_frame(demo, i, depth, mask)
    source = {
        "poses_cam": [[x, 0, 0.603, 0, 0, 0, 1] for x in (-0.03, 0.03)],
        "registration_frame": 0,
        "lost_frames": [],
    }
    result = refine_track(demo, mesh, source)
    assert result["poses_cam"][1][:3] == pytest.approx([0.03, 0, 0.602], abs=0.001)


def test_a_recorded_tracking_loss_cannot_be_replaced_by_a_neighbour(tmp_path):
    source = {
        "poses_cam": [[0, 0, 0.602, 0, 0, 0, 1], None],
        "lost_frames": [{"frame": 1, "reason": "offscreen"}],
    }
    with pytest.raises(ValueError, match="lost"):
        refine_track(tmp_path / "demo", tmp_path / "mesh.obj", source)


def test_refinement_command_cannot_alias_an_existing_version(tmp_path):
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dextoolbench.refine_poses",
            "--root",
            str(tmp_path),
            "--task",
            "spatula/flat_spatula/flip_over",
            "--version",
            "old",
            "--from-version",
            "old",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "distinct source version" in result.stderr
    assert not (tmp_path / "B").exists()


def test_a_moving_occlusion_does_not_drag_a_stationary_plate(tmp_path):
    demo, mesh = plate(tmp_path)
    for i, right_edge in enumerate((121, 110, 99, 121)):
        depth = np.zeros((120, 160), dtype=np.uint16)
        depth[40:81, 40:right_edge] = 600
        mask = depth > 0
        depth[:, right_edge:] = 500
        write_frame(demo, i, depth, mask)
    source = {
        "poses_cam": [[0, 0, 0.602, 0, 0, 0, 1]] * 4,
        "registration_frame": 0,
        "lost_frames": [],
    }
    result = refine_track(demo, mesh, source)
    # The left edge remains stationary to within two pixels at 1.5 mm/px.
    assert [pose[0] for pose in result["poses_cam"]] == pytest.approx(
        [0] * 4, abs=0.003
    )
