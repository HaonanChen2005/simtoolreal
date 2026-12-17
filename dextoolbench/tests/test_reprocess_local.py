"""Exercise the phase C commands on synthetic, offline recording exports."""

import json
import sys
from subprocess import run

import pytest

from dextoolbench.local_recordings import import_recording, validate_recording
from dextoolbench.prepare_sources import sha256
from dextoolbench.tests.test_local_recordings import TASK

pytest_plugins = ["dextoolbench.tests.test_local_recordings"]


def test_prepare_publishes_only_independent_rgbd_and_preserves_capture(
    export, tmp_path
):
    root = tmp_path / "reproduction"
    recording = import_recording(export, root)
    work = root / "C/derived" / TASK / "c01"
    command = [
        sys.executable,
        "-m",
        "dextoolbench.reprocess_local",
        "prepare",
        "--recording",
        str(recording),
        "--version",
        "c01",
    ]
    result = run(command, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    assert str(work) in result.stdout
    manifest = json.loads((work / "sources.json").read_text())
    assert manifest["recording_manifest_sha256"] == sha256(recording / "manifest.json")
    assert manifest["recording_id"] == "take-01"
    assert manifest["batch_id"] == "hammer-a"
    assert manifest["timestamps_s"] == [0.0, 0.04]
    assert manifest["calibration"]["camera_serial"] == "fixture-only"
    assert manifest["stage"] == "C"
    assert {p.name for p in (work / "demo").iterdir()} == {"rgb", "depth", "cam_K.txt"}
    for name, digest in manifest["sha256"].items():
        copy = work / "demo" / name
        assert digest == sha256(copy) == sha256(recording / name)
        assert not copy.samefile(recording / name)
    assert len(manifest["sha256"]) == 5
    assert not (root / "B").exists()
    assert validate_recording(recording)["frame_count"] == 2


def test_repeat_checks_each_copy_even_when_source_metadata_still_matches(
    export, tmp_path
):
    from dextoolbench.reprocess_local import prepare_local

    recording = import_recording(export, tmp_path / "reproduction")
    work = prepare_local(recording, "c01")
    copy = work / "demo/rgb/frame_0001.png"
    original_time = copy.stat().st_mtime_ns
    assert prepare_local(recording, "c01") == work
    assert copy.stat().st_mtime_ns == original_time
    copy.write_bytes(b"changed")
    with pytest.raises(ValueError, match="frame_0001"):
        prepare_local(recording, "c01")
    assert copy.read_bytes() == b"changed"
    assert validate_recording(recording)["frame_count"] == 2


@pytest.mark.parametrize(
    "change",
    ["linked_root", "linked_copy", "alternate_rgb", "asset_donor", "other_take"],
)
def test_processing_rejects_alternate_sources(export, tmp_path, change):
    from dextoolbench.reprocess_local import prepare_local

    root = tmp_path / "reproduction"
    recording = import_recording(export, root)
    other = root / "B/derived"
    other.mkdir(parents=True)
    if change == "linked_root":
        (root / "C/derived").symlink_to(other, target_is_directory=True)
    else:
        work = prepare_local(recording, "c01")
        if change == "linked_copy":
            copied = work / "demo/depth/frame_0000.png"
            copied.unlink()
            copied.symlink_to(recording / "depth/frame_0000.png")
        if change == "alternate_rgb":
            (work / "demo/rgb/frame_0000.jpg").write_bytes(b"SAM 2 prioritizes JPEGs")
        if change == "asset_donor":
            (work / "mesh_source.json").write_text("{}")
        if change == "other_take":
            metadata = export / "recording.json"
            data = json.loads(metadata.read_text())
            data["recording_id"] = "take-02"
            metadata.write_text(json.dumps(data))
            recording = import_recording(export, root)
    with pytest.raises((ValueError, FileExistsError)):
        prepare_local(recording, "c01")
    assert not list(other.iterdir())


@pytest.mark.parametrize(
    "field",
    ["task", "recording_manifest_sha256", "first_rgb_sha256", "align_to_official"],
)
def test_vision_refuses_unrelated_prompts_before_running_models(
    export, tmp_path, field
):
    from dextoolbench.reprocess_local import process_recording

    root = tmp_path / "reproduction"
    recording = import_recording(export, root)
    prompt_file = tmp_path / "prompts.json"
    prompts = {
        "task": TASK,
        "recording_manifest_sha256": sha256(recording / "manifest.json"),
        "first_rgb_sha256": sha256(recording / "rgb/frame_0000.png"),
        "object": [[1, 1, 1], [3, 2, 1]],
    }
    prompts[field] = True if field == "align_to_official" else "different"
    prompt_file.write_text(json.dumps(prompts))
    with pytest.raises(ValueError, match=field):
        process_recording(recording, "c01", "vision", prompts=prompt_file)
    assert not (root / "C/derived" / TASK / "c01/demo/masks").exists()
    assert not (root / "B").exists()


def test_diagnostic_marker_is_preserved_on_derived_inputs(export, tmp_path):
    from dextoolbench.reprocess_local import prepare_local

    metadata = export / "recording.json"
    data = json.loads(metadata.read_text())
    data["diagnostic_only"] = True
    metadata.write_text(json.dumps(data))
    recording = import_recording(export, tmp_path / "diagnostic")
    work = prepare_local(recording, "c01")
    assert json.loads((work / "sources.json").read_text())["diagnostic_only"] is True


def test_tracking_preserves_nonuniform_exposure_times_in_source_order(export, tmp_path):
    from PIL import Image

    from dextoolbench.reprocess_local import prepare_local
    from dextoolbench.tests.test_track_poses import DepthTracker
    from dextoolbench.track_poses import track_frames

    Image.new("RGB", (8, 6), (12, 34, 57)).save(export / "rgb/frame_0002.png")
    Image.new("I;16", (8, 6), 744).save(export / "depth/frame_0002.png")
    with (export / "frames.csv").open("a") as timestamps:
        timestamps.write("frame_0002,90000000117000000,90000000117000500\n")
    recording = import_recording(export, tmp_path / "reproduction")
    work = prepare_local(recording, "c01")
    masks = work / "demo/masks"
    masks.mkdir()
    Image.new("L", (8, 6), 255).save(masks / "frame_0001.png")
    capture = validate_recording(recording)
    result = track_frames(
        work / "demo", DepthTracker(), capture=capture, registration_frame=1
    )

    assert result["timestamps_s"] == [0, 0.04, 0.117]
    assert result["timebase"]["source"] == "camera_capture"
    assert result["timebase"]["observed_max_rgb_interval_ns"] == 77_000_000
    assert result["poses_cam"][2][:3] == pytest.approx([0.012, 0.057, 0.744])
    assert "fps" not in result["timebase"]


@pytest.mark.parametrize("count", [3, 495])
def test_reprojection_movie_and_measurements_follow_capture_times(
    export, tmp_path, count
):
    pytest.importorskip("open3d")
    import trimesh
    from PIL import Image

    from dextoolbench.pose_review import replay
    from dextoolbench.reconstruct_mesh import FULL_MESH
    from dextoolbench.reprocess_local import prepare_local

    times = [0.0, 0.04, 0.117]
    with (export / "frames.csv").open("a") as timestamps:
        for i in range(2, count):
            ns = 117_000_000 + (i - 2) * 33_333_333 + ((i - 2) * 147_113) % 1_000_000
            if i > 2:
                times.append(ns / 1_000_000_000)
            name = f"frame_{i:04d}.png"
            Image.new("RGB", (8, 6), (12, 34, 57)).save(export / "rgb" / name)
            Image.new("I;16", (8, 6), 750).save(export / "depth" / name)
            stamp = 90_000_000_000_000_000 + ns
            timestamps.write(f"frame_{i:04d},{stamp},{stamp}\n")
    recording = import_recording(export, tmp_path / "reproduction")
    work = prepare_local(recording, "c01")
    masks = work / "demo/masks"
    masks.mkdir()
    for index in range(count):
        Image.new("L", (8, 6), 255).save(masks / f"frame_{index:04d}.png")
    (work / FULL_MESH).parent.mkdir(parents=True)
    trimesh.creation.box(extents=[0.6, 0.4, 0.04]).export(work / FULL_MESH)
    clip = {
        "timebase": {"source": "camera_capture", "clock": "fixture-only"},
        "timestamps_s": times,
        "poses_cam": [[0, 0, 0.77, 0, 0, 0, 1]] * count,
        "lost_frames": [],
    }
    output = tmp_path / "review"
    output.mkdir()
    result = replay(work, clip, output, lift_frame=1)
    assert not result["lost_frames"]
    report = json.loads((output / "reprojection.json").read_text())
    assert [row["timestamp_s"] for row in report] == times
    movie = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(output / "reprojection.mp4"),
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    pts = [
        float(frame["best_effort_timestamp_time"])
        for frame in json.loads(movie.stdout)["frames"]
    ]
    assert pts == pytest.approx(times, abs=1e-6)


def test_parts_annotation_must_match_the_generated_orbit_pixels(export, tmp_path):
    from dextoolbench.reprocess_local import prepare_local, process_recording

    recording = import_recording(export, tmp_path / "reproduction")
    work = prepare_local(recording, "c01")
    orbit = work / "orbit/rgb/frame_0000.png"
    orbit.parent.mkdir(parents=True)
    orbit.write_bytes(b"fixture-only")
    prompt_file = tmp_path / "parts.json"
    prompt_file.write_text(
        json.dumps(
            {
                "task": TASK,
                "recording_manifest_sha256": sha256(recording / "manifest.json"),
                "first_rgb_sha256": sha256(recording / "rgb/frame_0000.png"),
                "orbit_first_rgb_sha256": "different",
                "handle": [[1, 1, 1], [5, 3, 0]],
                "head": [[5, 3, 1], [1, 1, 0]],
            }
        )
    )

    with pytest.raises(ValueError, match="orbit_first_rgb_sha256"):
        process_recording(recording, "c01", "parts", prompts=prompt_file)
    assert not (work / "mesh").exists()


def test_local_tracker_never_substitutes_a_nominal_rate(export, tmp_path):
    from dextoolbench.reprocess_local import prepare_local
    from dextoolbench.track_poses import run_tracking

    recording = import_recording(export, tmp_path / "reproduction")
    work = prepare_local(recording, "c01")
    with pytest.raises(ValueError, match="nominal fps"):
        run_tracking(work, run="fp-01", lift_frame=1, fps=30, foundationpose=tmp_path)
    assert not (work / "tracking").exists()


@pytest.fixture
def camera_track(export, tmp_path, request):
    """Known camera poses, independent of model inference and the physical camera."""
    from PIL import Image

    from dextoolbench.reconstruct_mesh import FULL_MESH
    from dextoolbench.reprocess_local import prepare_local

    metadata = json.loads((export / "recording.json").read_text())
    metadata["diagnostic_only"] = True
    calibration = metadata["calibration"]
    calibration["table_z_world_m"] = 0.24
    calibration["T_R_C"] = [[1, 0, 0, 0.15], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]]
    calibration["T_W_R"] = [[0, -1, 0, 0.2], [1, 0, 0, 0.5], [0, 0, 1, 0], [0, 0, 0, 1]]
    if getattr(request, "param", None) == "rounded":
        calibration["T_W_R"][:2] = [
            [0.707107, -0.707107, 0, 0.2],
            [0.707107, 0.707107, 0, 0.5],
        ]
    (export / "recording.json").write_text(json.dumps(metadata))
    with (export / "frames.csv").open("a") as timestamps:
        for i, ms in enumerate([115, 195, 310, 450, 600, 790, 910], 2):
            name = f"frame_{i:04d}.png"
            Image.new("RGB", (8, 6), (12, 34, i)).save(export / "rgb" / name)
            Image.new("I;16", (8, 6), 620).save(export / "depth" / name)
            stamp = 90_000_000_000_000_000 + ms * 1_000_000
            timestamps.write(f"frame_{i:04d},{stamp},{stamp}\n")
    recording = import_recording(export, tmp_path / "diagnostic")
    work = prepare_local(recording, "c01")
    (work / FULL_MESH).parent.mkdir(parents=True)
    (work / FULL_MESH).write_text("fixture for timestamp and calibration tests")
    track = work / "tracking/fp-01"
    track.mkdir(parents=True)
    source = json.loads((work / "sources.json").read_text())
    camera = {
        "inputs": {
            "task": TASK,
            "version": "c01",
            "frame_count": 9,
            "sources_sha256": sha256(work / "sources.json"),
            "tool_frame": "H",
            "mesh_sha256": sha256(work / FULL_MESH),
        },
        "transform": "T_C_H",
        "position_unit": "m",
        "quaternion_order": "xyzw",
        "poses_cam": [
            [0.1, 0.2, z, 0, 0, 0, 1]
            for z in [0.75, 0.69, 0.64, 0.61, 0.58, 0.55, 0.52, 0.48, 0.46]
        ],
        "lost_frames": [],
        "lift_frame": 3,
        "timebase": source["timebase"],
        "timestamps_s": source["timestamps_s"],
    }
    (track / "poses.json").write_text(json.dumps(camera))
    (track / "run.json").write_text(
        json.dumps({"poses_sha256": sha256(track / "poses.json")})
    )
    return track


def test_local_world_trajectory_applies_both_transforms_and_samples_measured_time(
    camera_track,
):
    from dextoolbench.target_trajectory import trajectory_record

    trajectory = trajectory_record(camera_track, None)
    assert trajectory["stage"] == "C" and trajectory["diagnostic_only"] is True
    assert trajectory["recording_id"] == "take-01"
    assert trajectory["calibration"]["historical_robot_offset_m"] == [0, 0, 0]
    assert trajectory["poses_robot"][0][:3] == pytest.approx([0.25, -0.2, 0.25])
    assert trajectory["start_pose"][:3] == pytest.approx([0.4, 0.75, 0.25])
    assert trajectory["start_pose"][3:] == pytest.approx([2**-0.5, 2**-0.5, 0, 0])
    assert trajectory["goal_frames"] == [2, 5, 7]
    assert trajectory["goal_timestamps_s"] == [0.115, 0.45, 0.79]
    assert trajectory["goals"][0][:3] == pytest.approx([0.4, 0.75, 0.36])
    assert trajectory["sampling_hz"] == 3


@pytest.mark.parametrize(
    "change",
    [
        "timestamps_s",
        "timebase",
        "no_initial_rest",
        "camera_lost",
        "foreign_calibration",
    ],
)
def test_local_export_refuses_untraceable_or_incomplete_motion(camera_track, change):
    from dextoolbench.target_trajectory import trajectory_record

    pose_file = camera_track / "poses.json"
    track = json.loads(pose_file.read_text())
    calibration = None
    if change == "timestamps_s":
        track["timestamps_s"][1] = 0.03
    elif change == "timebase":
        track["timebase"] = {"source": "nominal_fps", "fps": 30}
    elif change == "no_initial_rest":
        track["poses_cam"][0][2] = 0.51
    elif change == "camera_lost":
        track["lost_frames"] = [{"frame": 4, "reason": "no_mask_overlap"}]
    else:
        calibration = camera_track / "other.json"
        calibration.write_text("{}")
    pose_file.write_text(json.dumps(track))
    (camera_track / "run.json").write_text(
        json.dumps({"poses_sha256": sha256(pose_file)})
    )
    with pytest.raises(ValueError):
        trajectory_record(camera_track, calibration)
    assert not (camera_track.parents[1] / "trajectories").exists()


def test_end_to_end_command_needs_the_matching_mesh_and_video_before_publication(
    camera_track,
):
    from pathlib import Path

    from dextoolbench.reprocess_local import process_recording

    work = camera_track.parents[1]
    recording = Path(json.loads((work / "sources.json").read_text())["source"])
    with pytest.raises(
        (ValueError, FileNotFoundError), match="SAM 2|reprojection|replay"
    ):
        process_recording(recording, "c01", "export")
    assert not (work / "trajectories").exists()


def test_verified_diagnostic_replay_from_the_visual_models():
    """Opt-in replay of the actual synthetic model run. Never select a site recording."""
    import os
    from pathlib import Path

    from dextoolbench.reprocess_local import process_recording

    folder = os.environ.get("SIMTOOLREAL_C_DIAGNOSTIC")
    if not folder:
        pytest.skip("Select the standalone synthetic model run")
    recording = Path(folder)
    assert validate_recording(recording)["capture"]["diagnostic_only"] is True
    manifest = process_recording(recording, "diag-v3", "verify")
    report = json.loads(manifest.read_text())
    assert report["diagnostic_only"] is True
    assert report["review_status"] == "diagnostic_only"
    assert report["frame_count"] == 24
    assert report["goal_frames"] == [8, 14, 20]
    assert report["goal_timestamps_s"] == [0.451, 0.778, 1.136]
    assert [row["frame"] for row in report["review"]] == [0, 15, 23]
    for row in report["review"]:
        assert row["x_direction_camera"][0] > 0.99
        assert row["iou"] > 0.85
        assert (manifest.parent / row["overlay"]).stat().st_size > 1000
    before = sha256(manifest)
    with pytest.raises(FileExistsError):
        process_recording(recording, "diag-v3", "export")
    assert sha256(manifest) == before


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("grasp", "different inputs"),
        ("collision", "different inputs"),
        ("replay", "Replay files changed"),
        ("review", "artifacts changed"),
    ],
)
def test_modified_assets_or_replay_fail_the_local_release(tmp_path, change, error):
    """Overlay a modified copy in an isolated mount namespace. Keep the run intact."""
    import os
    import shutil
    from pathlib import Path

    folder = os.environ.get("SIMTOOLREAL_C_DIAGNOSTIC")
    if not folder or not shutil.which("bwrap"):
        pytest.skip("Select a standalone diagnostic run with bwrap installed")
    recording = Path(folder)
    raw = validate_recording(recording)
    assert raw["capture"]["diagnostic_only"] is True
    work = recording.parents[4] / "derived" / raw["task"] / "diag-v3"
    copy = tmp_path / "diagnostic"
    stage = "verify" if change == "review" else "export"
    ignore = None if change == "review" else shutil.ignore_patterns("trajectories")
    shutil.copytree(work, copy, ignore=ignore)
    if change == "grasp":
        path = copy / "mesh/grasp_box.json"
        box = json.loads(path.read_text())
        box["center_m"] = [0.3, 0.0, 0.0]
        path.write_text(json.dumps(box))
    elif change == "collision":
        (
            copy / "mesh/mesh_handle_frame/mesh_handle_frame_collision/decomp_0.obj"
        ).write_bytes(b"wrong hull")
    elif change == "replay":
        (copy / "tracking/fp-01/reprojection.mp4").write_bytes(b"changed")
    else:
        (copy / "trajectories/review_0015.png").write_bytes(b"changed")
    attempt = run(
        [
            "bwrap",
            "--ro-bind",
            "/",
            "/",
            "--bind",
            str(copy),
            str(work),
            "--dev",
            "/dev",
            "--",
            sys.executable,
            "-m",
            "dextoolbench.reprocess_local",
            stage,
            "--recording",
            str(recording),
            "--version",
            "diag-v3",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert attempt.returncode == 2, attempt.stderr
    assert error in attempt.stderr
    if stage == "export":
        assert not (copy / "trajectories").exists()
    else:
        assert (copy / "trajectories/review_0015.png").read_bytes() == b"changed"


@pytest.mark.parametrize("camera_track", ["rounded"], indirect=True)
def test_round_trip_accepts_capture_precision_and_keeps_original_calibration(
    camera_track,
):
    from dextoolbench.local_review import check_world_frame
    from dextoolbench.target_trajectory import trajectory_record

    trajectory = trajectory_record(camera_track, None)
    camera = json.loads((camera_track / "poses.json").read_text())
    check_world_frame(trajectory, camera)
    assert trajectory["calibration"]["T_W_R"][0][0] == 0.707107
    assert trajectory["start_pose"][:2] == pytest.approx(
        [0.51819805, 0.53535534], abs=1e-6
    )
