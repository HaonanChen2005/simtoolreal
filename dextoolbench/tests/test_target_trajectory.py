"""Exercise the Issue 06 trajectory export with timestamped camera poses."""

import json
from pathlib import Path

import pytest

from dextoolbench.prepare_sources import sha256
from dextoolbench.target_trajectory import export_trajectory

TASK = "hammer/claw_hammer/swing_down"
MESH = Path("mesh/mesh_handle_frame/mesh_handle_frame.obj")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def inputs(tmp_path):
    work = tmp_path / TASK / "v1"
    mesh = work / MESH
    mesh.parent.mkdir(parents=True)
    mesh.write_bytes(b"H mesh")
    sources = work / "sources.json"
    write_json(sources, {"task": TASK, "version": "v1", "frame_count": 7})
    tracking = work / "tracking/fp"
    poses = {
        "inputs": {
            "task": TASK,
            "version": "v1",
            "sources_sha256": sha256(sources),
            "tool_frame": "H",
            "mesh_sha256": sha256(mesh),
            "frame_count": 7,
        },
        "transform": "T_C_H",
        "position_unit": "m",
        "quaternion_order": "xyzw",
        "poses_cam": [
            [1, 0, z, 0, 0, 0, 1] for z in [1.01, 1.09, 1.11, 1.12, 1.13, 1.14, 1.15]
        ],
        "lost_frames": [],
        "timestamps_s": [0, 0.10, 0.20, 0.31, 0.52, 0.56, 0.73],
        "timebase": {"source": "capture_timestamps"},
    }
    write_json(tracking / "poses.json", poses)
    write_json(tracking / "run.json", {"poses_sha256": sha256(tracking / "poses.json")})
    calibration = tmp_path / "calibration.json"
    write_json(
        calibration,
        {
            "task": TASK,
            "sources_sha256": sha256(sources),
            "position_unit": "m",
            "extrinsic_status": "official_comparison",
            "extrinsic_source": "synthetic fixture",
            "T_R_C": [[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 0.5], [0, 0, 0, 1]],
            "T_W_R": [[1, 0, 0, 0], [0, 1, 0, 0.8], [0, 0, 1, 0], [0, 0, 0, 1]],
            "historical_robot_offset_m": [0.005, 0, 0.010],
            "table_z_world_m": 1.5,
            "table_source": "synthetic fixture",
        },
    )
    return tracking, calibration, poses


def test_exports_start_and_samples_by_time_after_physical_lift(inputs):
    tracking, calibration, _ = inputs
    path = export_trajectory(tracking, calibration, "replay")
    result = json.loads(path.read_text())
    assert result["frame"] == "world"
    assert result["start_pose"] == pytest.approx(
        [2.005, 4.8, 1.52, 0, 0, 2**-0.5, 2**-0.5]
    )
    assert result["poses_robot"][0][:3] == pytest.approx([2.005, 4, 1.52])
    assert result["sampling_hz"] == 3
    assert result["goal_frames"] == [2, 4]
    assert result["goal_timestamps_s"] == [0.20, 0.52]
    assert [goal[2] for goal in result["goals"]] == pytest.approx([1.62, 1.64])
    assert result["poses_world"][-1][2] == pytest.approx(1.66)
    with pytest.raises(FileExistsError):
        export_trajectory(tracking, calibration, "replay")
    assert json.loads(path.read_text()) == result


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"lost_frames": [{"frame": 3, "reason": "fixture"}]}, "Tracking was lost"),
        ({"timestamps_s": [0, 0.1, 0.2, 0.2, 0.5, 0.6, 0.7]}, "increasing"),
        ({"transform": "T_H_C"}, "T_C_H"),
    ],
)
def test_invalid_tracking_cannot_publish_goals(inputs, change, error):
    tracking, calibration, poses = inputs
    poses.update(change)
    write_json(tracking / "poses.json", poses)
    write_json(tracking / "run.json", {"poses_sha256": sha256(tracking / "poses.json")})
    with pytest.raises(ValueError, match=error):
        export_trajectory(tracking, calibration, "invalid")
    assert not (tracking.parents[1] / "trajectories").exists()


def test_unverified_extrinsic_cannot_publish_goals(inputs):
    tracking, calibration, _ = inputs
    record = json.loads(calibration.read_text())
    record["extrinsic_status"] = "blocked"
    write_json(calibration, record)
    with pytest.raises(ValueError, match="extrinsic is unverified"):
        export_trajectory(tracking, calibration, "blocked")
    assert not (tracking.parents[1] / "trajectories").exists()


def test_tracking_must_match_the_exported_h_mesh(inputs):
    tracking, calibration, _ = inputs
    (tracking.parents[1] / MESH).write_bytes(b"modified mesh")
    with pytest.raises(ValueError, match="mesh_sha256"):
        export_trajectory(tracking, calibration, "wrong-mesh")
    assert not (tracking.parents[1] / "trajectories").exists()


def test_shortened_run_cannot_replace_the_source_frame_count(inputs):
    tracking, calibration, poses = inputs
    poses["inputs"]["frame_count"] -= 1
    poses["poses_cam"].pop()
    poses["timestamps_s"].pop()
    write_json(tracking / "poses.json", poses)
    write_json(tracking / "run.json", {"poses_sha256": sha256(tracking / "poses.json")})
    with pytest.raises(ValueError, match="Frame count differs from"):
        export_trajectory(tracking, calibration, "short")
    assert not (tracking.parents[1] / "trajectories").exists()
