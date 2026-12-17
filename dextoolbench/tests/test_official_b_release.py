"""The release command reports missing combinations and leaves no partial release."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from dextoolbench.official_b_release import check_world_frame, video_frames
from dextoolbench.prepare_sources import TASKS


def test_incomplete_dataset_is_reported_without_publication(tmp_path):
    command = [
        sys.executable,
        "-m",
        "dextoolbench.official_b_release",
        "--root",
        str(tmp_path),
    ]
    audit = subprocess.run(command, capture_output=True, text=True, check=True)
    report = json.loads(audit.stdout)
    assert report["complete"] is False
    assert set(report["tasks"]) == set(TASKS)
    assert report["tasks"]["brush/blue_brush/sweep_right"]["status"] == "not_started"
    assert not (tmp_path / "B/datasets").exists()

    publish = subprocess.run(
        [*command, "--publish", "v1"], capture_output=True, text=True, check=False
    )
    assert publish.returncode != 0
    assert "dataset is incomplete" in publish.stderr
    assert not (tmp_path / "B/datasets").exists()


def test_version_map_requires_names(tmp_path):
    version_map = tmp_path / "versions.json"
    version_map.write_text(json.dumps({TASKS[0]: None}))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dextoolbench.official_b_release",
            "--root",
            str(tmp_path),
            "--version-map",
            str(version_map),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "version directory name" in result.stderr


def test_existing_dataset_version_is_preserved(tmp_path):
    path = tmp_path / "B/datasets/v1.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"dataset_version":"v1"}')
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dextoolbench.official_b_release",
            "--root",
            str(tmp_path),
            "--publish",
            "v1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "Dataset version already exists" in result.stderr
    assert json.loads(path.read_text()) == {"dataset_version": "v1"}


def test_incomplete_audit_can_be_frozen_without_publishing_a_dataset(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dextoolbench.official_b_release",
            "--root",
            str(tmp_path),
            "--snapshot",
            "audit-v1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = tmp_path / "B/audits/audit-v1.json"
    assert result.stdout.strip() == str(manifest)
    report = json.loads(manifest.read_text())
    assert report["audit_version"] == "audit-v1"
    assert report["complete"] is False
    assert len(report["tasks"]) == 24
    assert not (tmp_path / "B/datasets").exists()


def test_known_visual_rejection_blocks_publication_without_an_override(
    tmp_path, monkeypatch
):
    from dextoolbench import official_b_release

    task = "spatula/flat_spatula/flip_over"
    row = {
        "status": "verified",
        "version": "b09-v3",
        "asset_task": "spatula/flat_spatula/serve_plate",
        "asset_version": "b09-v2",
    }
    monkeypatch.setattr(
        official_b_release, "audit", lambda *_: {"complete": True, "tasks": {task: row}}
    )
    monkeypatch.setattr(
        sys, "argv", ["audit", "--root", str(tmp_path), "--publish", "v1"]
    )
    with pytest.raises(SystemExit) as failure:
        official_b_release.main()

    assert failure.value.code == 2
    assert row["status"] == "failed_visual_review"
    assert not (tmp_path / "B/datasets/v1.json").exists()


def test_invalid_tracking_record_is_reported_for_its_task(tmp_path):
    task = "brush/blue_brush/sweep_right"
    track = tmp_path / "B/derived" / task / "b09-v1/tracking/fp-01"
    track.mkdir(parents=True)
    (track / "poses.json").write_text("{")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dextoolbench.official_b_release",
            "--root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert set(report["tasks"]) == set(TASKS)
    assert report["tasks"][task]["status"] == "failed"
    assert "Expecting property name" in report["tasks"][task]["reason"]


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="FFmpeg is required for replay"
)
def test_truncated_replay_cannot_use_the_container_frame_count(tmp_path):
    path = tmp_path / "replay.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=30",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-movflags",
            "+faststart",
            path,
        ],
        check=True,
    )
    assert video_frames(path) == 60
    contents = path.read_bytes()
    path.write_bytes(contents[: len(contents) // 2])
    with pytest.raises(subprocess.CalledProcessError):
        video_frames(path)


@pytest.mark.parametrize("frames", [[1], [1, 2], [1, 11]])
def test_replay_goals_match_the_three_hertz_samples(frames):
    poses = [[0, 0, 0, 0, 0, 0, 1]] + [[0, 0, 0.2, 0, 0, 0, 1]] * 19
    timestamps = [i / 30 for i in range(20)]
    trajectory = {
        "calibration": {
            "T_R_C": np.eye(4),
            "T_W_R": np.eye(4),
            "historical_robot_offset_m": [0, 0, 0],
            "table_z_world_m": 0,
        },
        "poses_robot": poses,
        "poses_world": poses,
        "start_pose": poses[0],
        "goals": [poses[i] for i in frames],
        "goal_frames": frames,
        "goal_timestamps_s": [timestamps[i] for i in frames],
        "goal_grid_s": [timestamps[1] + i / 3 for i in range(len(frames))],
        "height_above_table_m": [pose[2] for pose in poses],
    }
    camera = {"poses_cam": poses, "timestamps_s": timestamps}
    if frames == [1, 11]:
        check_world_frame(trajectory, camera)
    else:
        with pytest.raises(AssertionError, match="3 Hz"):
            check_world_frame(trajectory, camera)
