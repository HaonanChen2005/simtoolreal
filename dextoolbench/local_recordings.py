"""Import and verify an offline ZED 2i recording for C-stage processing."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import re
import shutil
import stat
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dextoolbench.data_paths import WORK_ROOT, check_output
from dextoolbench.mesh_geometry import is_rigid_transform
from dextoolbench.prepare_sources import TASKS, inspect_demo, sha256

MANIFEST = "manifest.json"
EXPORT_ENTRIES = {
    "recording.json",
    "frames.csv",
    "cam_K.txt",
    "rgb",
    "depth",
    "original",
}


def _read_timebase(source: Path, spec: dict, frame_count: int) -> dict:
    if spec.get("source") != "camera_capture":
        raise ValueError("Timebase source must be original camera capture timestamps")
    if not isinstance(spec.get("clock"), str) or not spec["clock"].strip():
        raise ValueError("Identify the common camera capture clock")
    max_skew = spec.get("max_pair_skew_ns")
    if type(max_skew) is not int or max_skew < 0:
        raise ValueError("RGB-D skew limit must be a non-negative integer in ns")

    with (source / "frames.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["frame_id", "rgb_stamp_ns", "depth_stamp_ns"]:
            raise ValueError("Expected frame_id,rgb_stamp_ns,depth_stamp_ns header")
        rows = list(reader)
    if len(rows) != frame_count or any(
        len(row) != 3 or row[0] != f"frame_{index:04d}"
        for index, row in enumerate(rows)
    ):
        raise ValueError("Timestamp rows must match the RGB-D frame IDs in order")
    if frame_count < 2:
        raise ValueError("A demonstration requires at least two timestamped pairs")
    if any(
        not value.isascii() or not value.isdecimal()
        for row in rows
        for value in row[1:]
    ):
        raise ValueError("Capture timestamps must be non-negative integer nanoseconds")
    rgb, depth = zip(*((int(row[1]), int(row[2])) for row in rows))
    rgb_intervals = [nxt - cur for cur, nxt in zip(rgb, rgb[1:])]
    depth_intervals = [nxt - cur for cur, nxt in zip(depth, depth[1:])]
    min_interval = min(*rgb_intervals, *depth_intervals)
    if min_interval <= 0:
        raise ValueError("RGB and depth timestamps must each be strictly increasing")
    observed_skew = max(abs(color - z) for color, z in zip(rgb, depth))
    if observed_skew > max_skew or 2 * observed_skew >= min_interval:
        raise ValueError(
            "RGB-D skew exceeds the recording limit or permits ambiguous pairs"
        )
    return {
        "timebase": {
            **spec,
            "observed_max_pair_skew_ns": observed_skew,
            "observed_max_rgb_interval_ns": max(rgb_intervals),
            "observed_max_depth_interval_ns": max(depth_intervals),
        },
        "timestamps_s": [(stamp - rgb[0]) / 1_000_000_000 for stamp in rgb],
    }


def _required_text(metadata: dict, field: str) -> str:
    value = metadata.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Record a non-empty {field}")
    return value


def _original_path(source: Path, metadata: dict, field: str) -> Path:
    path = Path(_required_text(metadata, field))
    if (
        len(path.parts) < 2
        or path.parts[0] != "original"
        or ".." in path.parts
        or not (source / path).is_file()
        or (source / path).stat().st_size == 0
    ):
        raise ValueError(f"{field} must name a non-empty file below original/")
    return path


def _checked_calibration(source: Path, capture: dict, demo: dict) -> dict:
    camera = _section(capture, "camera")
    optical_frame = _required_text(camera, "camera_frame")
    serial = _required_text(capture, "camera_serial")
    for field, expected in {
        "size_wh": demo["size_wh"],
        "axes": "x_right_y_down_z_forward",
        "projection": "rectified_pinhole",
        "depth_aligned_to": "left_rectified_rgb",
        "depth_unit": "mm",
        "depth_representation": "optical_z",
        "depth_invalid": 0,
    }.items():
        if camera.get(field) != expected:
            raise ValueError(f"Expected camera.{field} = {expected!r}")
    K = demo["K"]
    width, height = demo["size_wh"]
    if (
        K[0][1] != 0
        or K[1][0] != 0
        or not 0 <= K[0][2] < width
        or not 0 <= K[1][2] < height
    ):
        raise ValueError("Camera intrinsics do not match the rectified image geometry")

    calibration = _section(capture, "calibration")
    for field, expected in {
        "camera_serial": serial,
        "camera_frame": optical_frame,
        "position_unit": "m",
        "quaternion_order": "xyzw",
        "extrinsic_status": "independent",
    }.items():
        if calibration.get(field) != expected:
            raise ValueError(f"Expected calibration.{field} = {expected!r}")
    robot_frame = _required_text(calibration, "robot_frame")
    world_frame = _required_text(calibration, "world_frame")
    if optical_frame in (robot_frame, world_frame):
        raise ValueError("Camera optical frame must differ from robot and world frames")
    for field in ("T_R_C", "T_W_R"):
        try:
            matrix = np.asarray(calibration.get(field), dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{field}: expected a proper rigid transform") from error
        if not is_rigid_transform(matrix):
            raise ValueError(f"{field}: expected a proper rigid transform")
        if (
            field == "T_W_R"
            and robot_frame == world_frame
            and not np.allclose(matrix, np.eye(4), atol=1e-6)
        ):
            raise ValueError(
                "T_W_R must be identity when robot and world share a frame"
            )
    table_z = calibration.get("table_z_world_m")
    if type(table_z) not in (int, float) or not math.isfinite(table_z):
        raise ValueError("Record a finite table_z_world_m in metres")
    for field in ("intrinsics_source", "extrinsic_source", "table_source"):
        _original_path(source, calibration, field)
    return calibration


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _section(metadata: dict, name: str) -> dict:
    value = metadata.get(name)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object for {name}")
    return value


def _capture_metadata(source: Path) -> dict:
    capture = _read_json(source / "recording.json")
    task = capture.get("task")
    recording_id = _required_text(capture, "recording_id")
    if (
        task not in TASKS
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", recording_id) is None
    ):
        raise ValueError("Invalid DexToolBench task or recording ID")
    if (
        type(capture.get("schema_version")) is not int
        or capture["schema_version"] != 1
        or capture.get("source_type") != "local_zed2i"
        or capture.get("camera_model") != "ZED 2i"
    ):
        raise ValueError("Expected schema version 1 for a local ZED 2i capture")
    started_at = _required_text(capture, "started_at")
    try:
        iso_date = (
            started_at[:-1] + "+00:00" if started_at.endswith("Z") else started_at
        )
        start = datetime.fromisoformat(iso_date)
    except ValueError as error:
        raise ValueError(
            "started_at must be a capture datetime with a UTC offset"
        ) from error
    if start.utcoffset() is None:
        raise ValueError("started_at must be a capture datetime with a UTC offset")
    for field in ("batch_id", "capture_software", "conditions", "task_direction"):
        _required_text(capture, field)
    tool = _section(capture, "tool")
    _required_text(tool, "make_model")
    if tool.get("match") not in ("same_model", "substitute"):
        raise ValueError("tool.match must be same_model or substitute")
    if tool["match"] == "substitute" or "differences" in tool:
        _required_text(tool, "differences")
    _original_path(source, capture, "original_recording")
    return capture


def _recording_files(source: Path, *, published: bool) -> set[str]:
    allowed = EXPORT_ENTRIES | {MANIFEST} if published else EXPORT_ENTRIES
    if {entry.name for entry in source.iterdir()} != allowed:
        raise ValueError(f"Unexpected or missing recording entries at {source}")
    files = set()
    pending = [source]
    while pending:
        for path in pending.pop().iterdir():
            if path.is_symlink():
                raise ValueError(f"Linked recording entry: {path}")
            if path.is_dir():
                pending.append(path)
                continue
            if not path.is_file() or (published and path.stat().st_nlink != 1):
                raise ValueError(
                    f"Recording entry must be an independent regular file: {path}"
                )
            files.add(path.relative_to(source).as_posix())
    return files - {MANIFEST}


def _inspect_recording(source: Path, *, published: bool = False) -> dict:
    files = _recording_files(source, published=published)
    capture = _capture_metadata(source)
    demo = inspect_demo(source, require_valid_depth=True)
    del demo["source"]
    hashes = demo["sha256"]
    if any(
        name not in hashes and not name.startswith("original/")
        for name in (files - {"recording.json", "frames.csv"})
    ):
        raise ValueError(f"Unexpected frame export files in {source}")
    hashes.update(
        {name: sha256(source / name) for name in sorted(files - hashes.keys())}
    )
    return {
        **demo,
        "task": capture["task"],
        "recording_id": capture["recording_id"],
        "capture": capture,
        "calibration": _checked_calibration(source, capture, demo),
        **_read_timebase(source, _section(capture, "timebase"), demo["frame_count"]),
    }


def import_recording(source: Path, root: Path) -> Path:
    """Publish an independent copy of one export under C/raw."""
    if Path(os.path.abspath(source)) != source.resolve():
        raise ValueError(f"Linked recording export: {source}")
    source = source.resolve()
    root = root.resolve()
    check_output(root, source)
    try:
        check_output(source, root / "B")
    except ValueError as error:
        raise ValueError(f"Expected a local capture export: {source}") from error
    if any(p.name == "derived" and p.parent.name in {"B", "C"} for p in source.parents):
        raise ValueError(f"Expected a local capture export: {source}")
    files = _recording_files(source, published=False)
    capture = _capture_metadata(source)
    recording = root / "C/raw" / capture["task"] / capture["recording_id"]
    if recording.resolve() != recording or any(
        path.is_symlink() for path in (recording, *recording.parents)
    ):
        raise ValueError(f"Linked recording destination: {recording}")
    if recording.exists():
        raise FileExistsError(f"Recording already exists: {recording}")

    hashes = {name: sha256(source / name) for name in files}
    recording.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=recording.parent) as tmp:
        stage = Path(tmp) / "recording"
        shutil.copytree(source, stage, symlinks=True)
        report = _inspect_recording(stage)
        if report["sha256"] != hashes or report["capture"] != capture:
            raise ValueError(f"Recording export changed during import: {source}")
        stage.chmod(stat.S_IMODE(stage.stat().st_mode) | stat.S_IWUSR)
        manifest = {"manifest_version": 1, "source_export": str(source), **report}
        (stage / MANIFEST).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        # Lock the task directory so competing imports cannot replace one another.
        directory = os.open(recording.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            if recording.exists() or recording.is_symlink():
                raise FileExistsError(f"Recording already exists: {recording}")
            stage.rename(recording)
        finally:
            os.close(directory)
    return recording


def validate_recording(recording: Path) -> dict:
    """Verify a published recording and return its metadata without writing files."""
    if Path(os.path.abspath(recording)) != recording.resolve():
        raise ValueError(f"Linked recording path: {recording}")
    recording = recording.resolve()
    report = _inspect_recording(recording, published=True)
    if recording.parts[-6:] != (
        "C",
        "raw",
        *report["task"].split("/"),
        report["recording_id"],
    ):
        raise ValueError(
            f"Task or recording ID differs from the recording path: {recording}"
        )
    expected = _read_json(recording / MANIFEST)
    source_export = _required_text(expected, "source_export")
    report.update(manifest_version=1, source_export=source_export)
    if report != expected:
        raise ValueError(f"Recording differs from its import manifest: {recording}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser(
        "import", help="Publish one local capture export under C/raw"
    )
    ingest.add_argument("--source", type=Path, required=True)
    ingest.add_argument("--root", type=Path, default=WORK_ROOT)
    verify = commands.add_parser(
        "validate", help="Read and validate a published recording"
    )
    verify.add_argument("--recording", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "import":
            print(import_recording(args.source, args.root))
        else:
            print(json.dumps(validate_recording(args.recording), indent=2))
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
