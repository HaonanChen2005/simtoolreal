"""Prepare a writable B demo without exposing official masks or poses to the pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from dextoolbench.data_paths import (
    OFFICIAL_DATA,
    REPO,
    WORK_ROOT,
    check_output,
    is_recording,
)
from dextoolbench.metadata import DEXTOOLBENCH_DATA_STRUCTURE

TASKS = [
    f"{category}/{name}/{task}"
    for category, objects in DEXTOOLBENCH_DATA_STRUCTURE.items()
    for name, tasks in objects.items()
    for task in tasks
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_metadata(output: Path | str | None, files: list[str]) -> dict:
    """Record the code actually used, including local edits outside the commit."""
    commit = None
    modified = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
        modified = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--", *files], cwd=REPO
            )
        )
    except (OSError, subprocess.CalledProcessError):
        # A source archive still has exact content hashes.
        pass
    return {
        "output_dir": str(Path(output).resolve()) if output is not None else None,
        "git_commit": commit,
        "local_changes": modified,
        "code_sha256": {name: sha256(REPO / name) for name in files},
    }


def inspect_demo(source: Path, *, require_valid_depth: bool = False) -> dict:
    """Report only the raw files used by SAM 2, SAM 3D Objects and FoundationPose."""
    intrinsics = source / "cam_K.txt"
    matrix = [
        list(map(float, line.split())) for line in intrinsics.read_text().splitlines()
    ]
    if (
        len(matrix) != 3
        or any(len(row) != 3 for row in matrix)
        or not all(math.isfinite(x) for row in matrix for x in row)
        or matrix[0][0] <= 0
        or matrix[1][1] <= 0
        or matrix[2] != [0, 0, 1]
    ):
        raise ValueError(f"Invalid camera intrinsics: {intrinsics}")
    rgb = sorted((source / "rgb").glob("*.png"))
    jpg = sorted((source / "rgb").glob("*.jpg"))
    depth = sorted((source / "depth").glob("*.png"))
    ids = [p.stem for p in rgb]
    if (
        not ids
        or ids != [f"frame_{i:04d}" for i in range(len(rgb))]
        or ids != [p.stem for p in depth]
        or (jpg and ids != [p.stem for p in jpg])
    ):
        raise ValueError(f"Missing or mismatched RGB-D frame IDs in {source}")
    with Image.open(rgb[0]) as image:
        size = image.size
    for frames, expected_format, modes in (
        (rgb, "PNG", ("RGB",)),
        (jpg, "JPEG", ("RGB",)),
        (depth, "PNG", ("I", "I;16")),
    ):
        for frame in frames:
            with Image.open(frame) as image:
                if (
                    image.format != expected_format
                    or image.mode not in modes
                    or image.size != size
                ):
                    raise ValueError(f"Unexpected image format or dimensions: {frame}")
                image.load()
                if (
                    require_valid_depth
                    and frames is depth
                    and image.getextrema()[1] == 0
                ):
                    raise ValueError(f"No valid depth in {frame}")
    return {
        "source": str(source.resolve()),
        "frame_count": len(rgb),
        "first_frame": ids[0],
        "last_frame": ids[-1],
        "size_wh": list(size),
        "depth_unit": "mm",
        "K": matrix,
        "sha256": {
            str(path.relative_to(source)): sha256(path)
            for path in [intrinsics, *rgb, *jpg, *depth]
        },
    }


def _verify_copy(work: Path, files: dict) -> None:
    demo = work / "demo"
    # The upstream pipeline writes masks under demo/ and meshes under mesh/.
    for path in (demo, work / "mesh", *demo.rglob("*")):
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink > 1):
            raise FileExistsError(f"Linked working file or directory: {path}")
        if (
            path.parent in (demo / "rgb", demo / "depth")
            and path.suffix in (".png", ".jpg")
            and str(path.relative_to(demo)) not in files
        ):
            raise FileExistsError(f"Unexpected working frame: {path}")
    for name, digest in files.items():
        path = demo / name
        if not path.is_file() or sha256(path) != digest:
            raise FileExistsError(
                f"Modified or missing working copy: {path}. Choose a new version."
            )


def prepare_demo(data: Path, root: Path, task: str, version: str) -> Path:
    """Return the version directory. The mesh pipeline may write to its demo/ copy."""
    if task not in TASKS or version in {"", ".", ".."} or Path(version).name != version:
        raise ValueError(f"Invalid task or version: {task!r}, {version!r}")
    check_output(root, data)
    root = root.resolve()
    source = data / task
    if is_recording(source) or is_recording(source.resolve()):
        raise ValueError(f"Cannot prepare B from a C/raw recording: {source}")
    work = root / "B/derived" / task / version
    check_output(work, data)
    directories = (root / "C/raw", root / "C/derived", root / "runs", work)
    if any(p.resolve() != p for p in directories):
        raise ValueError(f"Output paths must not use symlinks under {root}")
    manifest: dict = {
        "task": task,
        "version": version,
        "output": str(work.resolve()),
        **inspect_demo(source),
    }
    for directory in (*directories[:-1], work.parent):
        directory.mkdir(parents=True, exist_ok=True)
    if work.exists():
        record = work / "sources.json"
        saved = json.loads(record.read_text()) if record.is_file() else {}
        if any(saved.get(key) != value for key, value in manifest.items()):
            raise FileExistsError(
                f"Different or incomplete inputs at {work}. Choose a new version."
            )
        _verify_copy(work, manifest["sha256"])
        return work

    # Publish only after every file is copied, even if reading a frame fails.
    with TemporaryDirectory(dir=work.parent) as tmp:
        stage = Path(tmp) / "work"
        demo = stage / "demo"
        for name in manifest["sha256"]:
            target = demo / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        _verify_copy(stage, manifest["sha256"])
        manifest["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
        manifest["preparation_sha256"] = sha256(Path(__file__))
        (stage / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(work)
    return work


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=OFFICIAL_DATA,
        help="Read-only official DexToolBench data directory.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=WORK_ROOT,
        help="Parent of B/derived, C/raw, C/derived and runs.",
    )
    parser.add_argument(
        "--task",
        default="hammer/claw_hammer/swing_down",
        choices=TASKS,
        metavar="CATEGORY/OBJECT/TASK",
    )
    parser.add_argument(
        "--version", default="v1", help="Use a new version for changed inputs."
    )
    args = parser.parse_args()
    try:
        work = prepare_demo(args.data_dir, args.root, args.task, args.version)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"DEMO_DIR={work / 'demo'}")
    print(f"OUTPUT_DIR={work / 'mesh'}")
    print(f"Manifest: {work / 'sources.json'}")


if __name__ == "__main__":
    main()
