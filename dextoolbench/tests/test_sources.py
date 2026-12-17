import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from dextoolbench.prepare_sources import prepare_demo

TASK = "hammer/claw_hammer/swing_down"


@pytest.fixture
def official(tmp_path):
    data = tmp_path / "dextoolbench/data"
    demo = data / TASK
    for name in ("rgb", "depth", "masks"):
        (demo / name).mkdir(parents=True)
    (demo / "cam_K.txt").write_text("3 0 2\n0 3 1\n0 0 1\n")
    (demo / "poses.json").write_text("[[0, 0, 0, 0, 0, 0, 1]]")
    for suffix in ("png", "jpg"):
        Image.new("RGB", (4, 2), "red").save(demo / f"rgb/frame_0000.{suffix}")
    Image.new("I;16", (4, 2), 800).save(demo / "depth/frame_0000.png")
    Image.new("L", (4, 2), 255).save(demo / "masks/frame_0000.png")
    return data


def snapshot(directory: Path):
    return {
        p.relative_to(directory): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in directory.rglob("*")
        if p.is_file()
    }


def test_repeat_preparation_preserves_official_and_recorded_originals(
    official, tmp_path
):
    root = tmp_path / "reproduction"
    recording = root / "C/raw" / TASK / "take1"
    recording.mkdir(parents=True)
    (recording / "cam_K.txt").write_text("local calibration")
    before = snapshot(official), snapshot(root / "C/raw")

    work = prepare_demo(official, root, TASK, "v1")
    assert work == root / "B/derived" / TASK / "v1"
    assert (root / "C/derived").is_dir() and (root / "runs").is_dir()
    demo = work / "demo"
    assert set(snapshot(demo)) == {
        Path("cam_K.txt"),
        Path("depth/frame_0000.png"),
        Path("rgb/frame_0000.png"),
        Path("rgb/frame_0000.jpg"),
    }
    for name in snapshot(demo):
        original = official / TASK / name
        assert (demo / name).read_bytes() == original.read_bytes()
        assert not (demo / name).samefile(original)
    assert json.loads((work / "sources.json").read_text())["task"] == TASK

    (demo / "masks").mkdir()
    (demo / "masks/frame_0000.png").write_bytes(b"independent mask")
    existing = snapshot(work)
    assert prepare_demo(official, root, TASK, "v1") == work
    assert snapshot(work) == existing
    assert (snapshot(official), snapshot(root / "C/raw")) == before


def test_manifest_identifies_each_rgbd_pair_once_and_records_intrinsics(
    official, tmp_path
):
    work = prepare_demo(official, tmp_path / "out", TASK, "v1")
    manifest = json.loads((work / "sources.json").read_text())
    assert manifest["frame_count"] == 1
    assert manifest["size_wh"] == [4, 2]
    assert manifest["K"] == [[3, 0, 2], [0, 3, 1], [0, 0, 1]]
    assert set(manifest["sha256"]) == {
        "cam_K.txt",
        "depth/frame_0000.png",
        "rgb/frame_0000.png",
        "rgb/frame_0000.jpg",
    }


@pytest.mark.parametrize(
    "fault", ["frame", "gap", "depth", "dimension", "calibration", "empty"]
)
def test_invalid_rgbd_is_not_published(official, tmp_path, fault):
    demo = official / TASK
    depth = demo / "depth/frame_0000.png"
    if fault == "frame":
        depth.rename(demo / "depth/frame_0001.png")
    elif fault == "gap":
        for path in [depth, *(demo / "rgb").iterdir()]:
            path.with_name("frame_0002" + path.suffix).write_bytes(path.read_bytes())
    elif fault == "depth":
        Image.new("L", (4, 2), 80).save(depth)
    elif fault == "dimension":
        Image.new("I;16", (2, 2), 800).save(depth)
    elif fault == "calibration":
        (demo / "cam_K.txt").write_text("nan 0 2\n0 3 1\n0 0 1\n")
    else:
        (demo / "rgb/frame_0000.png").unlink()
    with pytest.raises(ValueError):
        prepare_demo(official, tmp_path / "out", TASK, "v1")
    assert not (tmp_path / "out/B/derived" / TASK / "v1").exists()


@pytest.mark.parametrize(
    "change", ["source", "copy", "unfinished", "link", "mask_link", "extra_frame"]
)
def test_existing_version_cannot_hide_changed_or_incomplete_data(
    official, tmp_path, change
):
    root = tmp_path / "out"
    work = prepare_demo(official, root, TASK, "v1")
    source = official / TASK / "cam_K.txt"
    copied = work / "demo/cam_K.txt"
    if change == "source":
        source.write_text("4 0 2\n0 4 1\n0 0 1\n")
    elif change == "copy":
        copied.write_text("edited")
    elif change == "unfinished":
        (work / "sources.json").unlink()
    elif change == "mask_link":
        (work / "demo/masks").symlink_to(
            official / TASK / "masks", target_is_directory=True
        )
    elif change == "extra_frame":
        (work / "demo/rgb/frame_0001.png").write_bytes(b"stale")
    else:
        copied.unlink()
        copied.symlink_to(source)
    existing = snapshot(work), snapshot(official)
    with pytest.raises(FileExistsError):
        prepare_demo(official, root, TASK, "v1")
    assert (snapshot(work), snapshot(official)) == existing
    assert prepare_demo(official, root, TASK, "v2") != work


@pytest.mark.parametrize(
    "fault", ["official", "recording", "alias", "escape", "absolute", "wrong_task"]
)
def test_output_paths_cannot_redirect_writes_into_originals(official, tmp_path, fault):
    root = tmp_path / "out"
    recording = root / "C/raw/take1"
    recording.mkdir(parents=True)
    task, version = TASK, "v1"
    if fault == "official":
        root = official / TASK
    elif fault == "recording":
        root = recording
    elif fault == "alias":
        (root / "B").symlink_to(recording, target_is_directory=True)
    elif fault == "escape":
        version = "../../../../../../C/raw/escape"
    elif fault == "absolute":
        version = str(recording / "v1")
    else:
        task = TASK + "/../swing_down"
    before = set(tmp_path.rglob("*"))
    with pytest.raises(ValueError):
        prepare_demo(official, root, task, version)
    assert set(tmp_path.rglob("*")) == before


def test_default_sample_command_reports_the_working_copy(official, tmp_path):
    root = tmp_path / "results"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "dextoolbench.prepare_sources",
            "--data-dir",
            str(official),
            "--root",
            str(root),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    work = root / "B/derived" / TASK / "v1"
    assert str(work / "demo") in result.stdout
    assert (work / "sources.json").is_file()


def test_pose_export_requires_a_separate_destination_and_preserves_existing_files(
    official, tmp_path
):
    (official / TASK / "poses.json").write_text("[[0, 0, 0.7, 0, 0, 0, 1]]")
    command = [
        sys.executable,
        "-m",
        "dextoolbench.process_poses",
        "--dextoolbench-data-dir",
        str(official),
    ]
    output = tmp_path / "runs/check"
    export = [*command, "--destination-dir", str(output)]
    subprocess.run(export, check=True, capture_output=True)
    trajectory = output / (TASK + ".json")
    assert json.loads(trajectory.read_text())["goals"] == [[0, 0.8, 0.7, 0, 0, 0, 1]]

    trajectory.write_bytes(b"keep this")
    previous = snapshot(tmp_path)
    for forbidden in (output, official, tmp_path / "C/raw"):
        result = subprocess.run(
            [*command, "--destination-dir", str(forbidden)],
            capture_output=True,
            check=False,
        )
        assert result.returncode != 0
    assert snapshot(tmp_path) == previous


def test_recording_cannot_be_mislabeled_as_an_official_demo(official, tmp_path):
    recording = tmp_path / "C/raw"
    recording.parent.mkdir()
    official.rename(recording)
    official.symlink_to(recording, target_is_directory=True)
    with pytest.raises(ValueError, match="C/raw"):
        prepare_demo(official, tmp_path / "out", TASK, "v1")
    assert not (tmp_path / "out").exists()


def test_preparation_refuses_to_mix_input_and_output_under_a_custom_root(
    official, tmp_path
):
    data = tmp_path / "out/B/derived"
    data.parent.mkdir(parents=True)
    official.rename(data)
    before = set(tmp_path.rglob("*"))
    with pytest.raises(ValueError):
        prepare_demo(data, tmp_path / "out", TASK, "v1")
    assert set(tmp_path.rglob("*")) == before
