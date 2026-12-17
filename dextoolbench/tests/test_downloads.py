from zipfile import BadZipFile, ZipFile

import pytest

import download_dextoolbench_data as demos
import download_pretrained_policy as policies


def test_filtered_download_does_not_overwrite_a_local_archive_or_existing_demo(
    tmp_path,
):
    base = tmp_path / "upstream"
    source = base / "dextoolbench/data/hammer/claw_hammer/swing_down.zip"
    source.parent.mkdir(parents=True)
    with ZipFile(source, "w") as archive:
        archive.writestr("swing_down/cam_K.txt", "initial")
        archive.writestr("swing_down/rgb/frame_0000.png", b"rgb")
        archive.writestr("swing_down/depth/frame_0000.png", b"depth")
    data = tmp_path / "data"
    local_archive = data / "hammer/claw_hammer/swing_down.zip"
    local_archive.parent.mkdir(parents=True)
    local_archive.write_bytes(b"original zip")
    args = demos.DownloadArgs(
        download_url=base.as_uri(),
        data_folder=data,
        object_name="claw_hammer",
        task_name="swing_down",
    )
    demos.run_download(args)
    intrinsics = local_archive.with_suffix("") / "cam_K.txt"
    assert intrinsics.read_text() == "initial"
    timestamp = intrinsics.stat().st_mtime_ns
    source.unlink()
    demos.run_download(args)
    assert intrinsics.stat().st_mtime_ns == timestamp
    assert local_archive.read_bytes() == b"original zip"


def test_policy_respects_its_destination_and_keeps_both_existing_files(tmp_path):
    base = tmp_path / "upstream"
    base.mkdir()
    with ZipFile(base / "pretrained_policy.zip", "w") as archive:
        archive.writestr("pretrained_policy/config.yaml", "first")
        archive.writestr("pretrained_policy/model.pth", b"weights")
    target = tmp_path / "custom"
    args = policies.DownloadArgs(download_url=base.as_uri(), data_folder=target)
    policies.run_download(args)
    (target / "config.yaml").write_text("preserve")
    (target / "model.pth").write_bytes(b"existing")
    policies.run_download(args)
    assert (target / "config.yaml").read_text() == "preserve"
    assert (target / "model.pth").read_bytes() == b"existing"
    assert not (tmp_path / "pretrained_policy").exists()


@pytest.mark.parametrize("fault", ["missing", "truncated", "unexpected", "traversal"])
def test_incomplete_or_misplaced_archive_never_becomes_an_installed_policy(
    tmp_path, fault
):
    source = tmp_path / "pretrained_policy.zip"
    target = tmp_path / "pretrained_policy"
    with ZipFile(source, "w") as archive:
        archive.writestr("pretrained_policy/config.yaml", "config")
        if fault != "missing":
            archive.writestr("pretrained_policy/model.pth", b"model")
        if fault == "unexpected":
            archive.writestr("another_task/poses.json", b"other")
        if fault == "traversal":
            archive.writestr("pretrained_policy/../../C/raw/frame.png", b"bad")
    if fault == "truncated":
        source.write_bytes(source.read_bytes()[:-10])
    with pytest.raises((ValueError, BadZipFile)):
        policies.run_download(
            policies.DownloadArgs(download_url=tmp_path.as_uri(), data_folder=target)
        )
    assert list(tmp_path.iterdir()) == [source]


def test_download_refuses_a_recording_directory_even_through_a_link(tmp_path):
    recordings = tmp_path / "C/raw"
    recordings.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(recordings, target_is_directory=True)
    for folder in (recordings, alias):
        with pytest.raises(ValueError, match="C/raw"):
            demos.run_download(
                demos.DownloadArgs(
                    download_url=tmp_path.as_uri(),
                    data_folder=folder,
                    object_name="claw_hammer",
                    task_name="swing_down",
                )
            )
    assert not list(recordings.iterdir())


def test_original_archive_helper_extracts_under_the_requested_parent(tmp_path):
    source = tmp_path / "pretrained_policy.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("pretrained_policy/config.yaml", "config")
        archive.writestr("pretrained_policy/model.pth", b"model")
    parent = tmp_path / "local"
    policies.download_and_extract_zip(url=source.as_uri(), extract_to=parent)
    assert (parent / "pretrained_policy/model.pth").read_bytes() == b"model"
