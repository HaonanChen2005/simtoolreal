import json
import sys
from subprocess import PIPE, Popen, run

import pytest
from PIL import Image

from dextoolbench.local_recordings import import_recording, validate_recording

TASK = "hammer/claw_hammer/swing_down"
RECORDING_ID = "take-01"


@pytest.fixture
def export(tmp_path):
    source = tmp_path / "export"
    for name in ("rgb", "depth", "original"):
        (source / name).mkdir(parents=True)
    for index in range(2):
        frame = f"frame_{index:04d}.png"
        Image.new("RGB", (8, 6), (12, 34, 56)).save(source / "rgb" / frame)
        Image.new("I;16", (8, 6), 750).save(source / "depth" / frame)
    (source / "cam_K.txt").write_text("5 0 4\n0 6 3\n0 0 1\n")
    (source / "original/capture.svo2").write_bytes(b"synthetic fixture")
    (source / "original/calibration.txt").write_text("synthetic fixture")
    (source / "frames.csv").write_text(
        "frame_id,rgb_stamp_ns,depth_stamp_ns\n"
        "frame_0000,90000000000000000,90000000000001000\n"
        "frame_0001,90000000040000000,90000000040000500\n"
    )
    capture = {
        "schema_version": 1,
        "source_type": "local_zed2i",
        "task": TASK,
        "recording_id": RECORDING_ID,
        "batch_id": "hammer-a",
        "started_at": "2026-12-18T00:00:00+08:00",
        "camera_model": "ZED 2i",
        "camera_serial": "fixture-only",
        "capture_software": "fixture-only",
        "conditions": "Synthetic test fixture",
        "task_direction": "From raised position toward the tabletop",
        "original_recording": "original/capture.svo2",
        "tool": {
            "make_model": "fixture-only",
            "match": "same_model",
            "differences": "None in this fixture",
        },
        "timebase": {
            "source": "camera_capture",
            "clock": "camera",
            "max_pair_skew_ns": 2000000,
        },
        "camera": {
            "size_wh": [8, 6],
            "camera_frame": "zed_left_camera_optical_frame",
            "axes": "x_right_y_down_z_forward",
            "projection": "rectified_pinhole",
            "depth_aligned_to": "left_rectified_rgb",
            "depth_unit": "mm",
            "depth_representation": "optical_z",
            "depth_invalid": 0,
        },
        "calibration": {
            "camera_serial": "fixture-only",
            "camera_frame": "zed_left_camera_optical_frame",
            "robot_frame": "m6s_base",
            "world_frame": "workspace",
            "position_unit": "m",
            "quaternion_order": "xyzw",
            "extrinsic_status": "independent",
            "extrinsic_source": "original/calibration.txt",
            "intrinsics_source": "original/calibration.txt",
            "table_source": "original/calibration.txt",
            "table_z_world_m": 0.24,
            "T_R_C": [[1, 0, 0, 0.15], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]],
            "T_W_R": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        },
    }
    (source / "recording.json").write_text(json.dumps(capture))
    return source


def test_import_preserves_original_and_publishes_replay_inputs(export, tmp_path):
    root = tmp_path / "reproduction"
    original = export / "original/capture.svo2"
    before = original.read_bytes(), original.stat().st_mtime_ns

    recording = import_recording(export, root)
    report = validate_recording(recording)

    assert recording == root / "C/raw" / TASK / RECORDING_ID
    assert report["task"] == TASK
    assert report["recording_id"] == RECORDING_ID
    assert report["frame_count"] == 2
    assert report["size_wh"] == [8, 6]
    assert report["depth_unit"] == "mm"
    assert report["K"] == [[5, 0, 4], [0, 6, 3], [0, 0, 1]]
    assert (recording / "original/capture.svo2").read_bytes() == before[0]
    assert (original.read_bytes(), original.stat().st_mtime_ns) == before
    assert (recording / "rgb/frame_0001.png").read_bytes() == (
        export / "rgb/frame_0001.png"
    ).read_bytes()


def test_replay_uses_measured_rgb_capture_timestamps(export, tmp_path):
    recording = import_recording(export, tmp_path / "reproduction")
    report = validate_recording(recording)

    assert report["timestamps_s"] == [0.0, 0.04]
    assert report["timebase"]["source"] == "camera_capture"
    assert report["timebase"]["clock"] == "camera"
    assert report["timebase"]["observed_max_pair_skew_ns"] == 1000


@pytest.mark.parametrize(
    ("last_row", "error"),
    [
        ("", "Timestamp rows"),
        ("frame_0002,90000000040000000,90000000040000500\n", "Timestamp rows"),
        ("frame_0001,90000000000000000,90000000040000500\n", "strictly increasing"),
        ("frame_0001,90000000040000000,90000000000001000\n", "strictly increasing"),
        ("frame_0001,90000000040000000,90000000043000000\n", "RGB-D skew"),
    ],
)
def test_import_rejects_bad_timestamp_pairs(export, tmp_path, last_row, error):
    timestamps = export / "frames.csv"
    timestamps.write_text(
        "frame_id,rgb_stamp_ns,depth_stamp_ns\n"
        "frame_0000,90000000000000000,90000000000001000\n" + last_row
    )
    root = tmp_path / "reproduction"

    with pytest.raises(ValueError, match=error):
        import_recording(export, root)

    assert not (root / "C/raw" / TASK / RECORDING_ID).exists()


def test_import_rejects_missing_depth_frame(export, tmp_path):
    (export / "depth/frame_0001.png").unlink()
    root = tmp_path / "reproduction"

    with pytest.raises(ValueError, match="Missing or mismatched RGB-D"):
        import_recording(export, root)

    assert not (root / "C/raw" / TASK / RECORDING_ID).exists()


def change_capture(export, section, field, value):
    metadata = export / "recording.json"
    record = json.loads(metadata.read_text())
    record[section][field] = value
    metadata.write_text(json.dumps(record))


def test_replay_returns_local_calibration_bound_to_camera(export, tmp_path):
    report = validate_recording(import_recording(export, tmp_path / "reproduction"))
    calibration = report["calibration"]

    assert calibration["camera_frame"] == "zed_left_camera_optical_frame"
    assert calibration["T_R_C"][0][3] == 0.15
    assert calibration["table_z_world_m"] == 0.24
    assert calibration["quaternion_order"] == "xyzw"
    assert "original/calibration.txt" in report["sha256"]


@pytest.mark.parametrize(
    ("section", "field", "value", "error"),
    [
        ("camera", "depth_unit", "m", "camera.depth_unit"),
        ("camera", "depth_aligned_to", "right", "camera.depth_aligned_to"),
        ("camera", "size_wh", [6, 8], "camera.size_wh"),
        ("calibration", "camera_serial", "another-camera", "calibration.camera_serial"),
        ("calibration", "camera_frame", "right_camera", "calibration.camera_frame"),
        ("calibration", "position_unit", "mm", "calibration.position_unit"),
        ("calibration", "quaternion_order", "wxyz", "calibration.quaternion_order"),
        (
            "calibration",
            "extrinsic_status",
            "official_comparison",
            "calibration.extrinsic_status",
        ),
        (
            "calibration",
            "T_R_C",
            [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            "T_R_C",
        ),
        ("calibration", "extrinsic_source", "original/missing.txt", "extrinsic_source"),
    ],
)
def test_import_rejects_incompatible_calibration(
    export, tmp_path, section, field, value, error
):
    change_capture(export, section, field, value)
    root = tmp_path / "reproduction"

    with pytest.raises(ValueError, match=error):
        import_recording(export, root)

    assert not (root / "C/raw" / TASK / RECORDING_ID).exists()


def test_import_rejects_frame_with_no_valid_depth(export, tmp_path):
    Image.new("I;16", (8, 6), 0).save(export / "depth/frame_0001.png")

    with pytest.raises(ValueError, match="No valid depth"):
        import_recording(export, tmp_path / "reproduction")


def test_import_refuses_existing_recording_even_if_directory_is_empty(export, tmp_path):
    root = tmp_path / "reproduction"
    recording = root / "C/raw" / TASK / RECORDING_ID
    recording.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="Recording already exists"):
        import_recording(export, root)

    assert list(recording.iterdir()) == []


def test_import_never_follows_a_link_into_protected_sources(export, tmp_path):
    root = tmp_path / "reproduction"
    root.mkdir()
    (root / "C").symlink_to(export, target_is_directory=True)

    with pytest.raises(ValueError, match="Linked recording"):
        import_recording(export, root)

    assert not (export / "raw").exists()


def test_import_rejects_linked_original(export, tmp_path):
    archived = export / "original/capture.svo2"
    archived.unlink()
    replacement = tmp_path / "unrelated.svo2"
    replacement.write_bytes(b"unrelated")
    archived.symlink_to(replacement)

    with pytest.raises(ValueError, match="Linked recording"):
        import_recording(export, tmp_path / "reproduction")


def test_verify_reads_only_and_detects_modified_original(export, tmp_path):
    recording = import_recording(export, tmp_path / "reproduction")
    files = [p for p in recording.rglob("*") if p.is_file()]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in files}

    validate_recording(recording)
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in files} == before
    (recording / "original/capture.svo2").write_bytes(b"changed capture")

    with pytest.raises(ValueError, match="differs from its import manifest"):
        validate_recording(recording)


def test_verify_rejects_recording_moved_to_different_task(export, tmp_path):
    recording = import_recording(export, tmp_path / "reproduction")
    moved = recording.parent.parent / "swing_side" / RECORDING_ID
    moved.parent.mkdir()

    with pytest.raises(ValueError, match="recording path"):
        validate_recording(recording.rename(moved))


def test_import_requires_original_recording_and_differences_for_substitute(
    export, tmp_path
):
    change_capture(export, "tool", "match", "substitute")
    change_capture(export, "tool", "differences", "")
    root = tmp_path / "reproduction"

    with pytest.raises(ValueError, match="differences"):
        import_recording(export, root)

    change_capture(export, "tool", "differences", "Shorter handle")
    (export / "original/capture.svo2").unlink()

    with pytest.raises(ValueError, match="original_recording"):
        import_recording(export, root)

    assert not (root / "C/raw" / TASK / RECORDING_ID).exists()


def test_import_rejects_b_stage_copy_even_with_local_metadata(export, tmp_path):
    root = tmp_path / "reproduction"
    b_demo = root / "B/derived" / TASK / "v1/demo"
    b_demo.parent.mkdir(parents=True)

    with pytest.raises(ValueError, match="local capture export"):
        import_recording(export.rename(b_demo), root)


def test_cli_competing_imports_publish_one_complete_copy(export, tmp_path):
    root = tmp_path / "reproduction"
    entry = [sys.executable, "-m", "dextoolbench.local_recordings"]
    command = [*entry, "import", "--source", str(export), "--root", str(root)]
    with Popen(command, stdout=PIPE, stderr=PIPE, text=True) as first:
        second = run(command, capture_output=True, text=True, check=False)
        first_stdout, first_stderr = first.communicate()

    assert sorted((first.returncode, second.returncode)) == [0, 2]
    assert "Recording already exists" in first_stderr + second.stderr
    recording = root / "C/raw" / TASK / RECORDING_ID
    assert str(recording) in first_stdout + second.stdout
    check = run(
        [*entry, "validate", "--recording", str(recording)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(check.stdout)["timestamps_s"] == [0.0, 0.04]
    assert list(recording.parent.iterdir()) == [recording]


def test_import_reads_a_frozen_export_without_changing_permissions(export, tmp_path):
    export.chmod(0o555)
    try:
        recording = import_recording(export, tmp_path / "reproduction")
        assert validate_recording(recording)["frame_count"] == 2
        assert export.stat().st_mode & 0o777 == 0o555
    finally:
        export.chmod(0o755)
