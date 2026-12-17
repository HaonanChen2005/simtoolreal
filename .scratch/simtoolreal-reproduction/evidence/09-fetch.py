"""Keep resumable copies of the official archives and install their raw data."""

from __future__ import annotations

import argparse
import csv
import fcntl
import stat
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from ipaddress import IPv4Address
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from dextoolbench.data_paths import OFFICIAL_ARCHIVES, OFFICIAL_DATA
from dextoolbench.prepare_sources import TASKS

DOWNLOADS = Path(__file__).with_name("09-sources.tsv")
REQUIRED = ("cam_K.txt", "rgb/*.png", "depth/*.png", "masks/*.png", "poses.json")
INVALID_ARCHIVE = (BadZipFile, ZlibError, ValueError, NotImplementedError)


def verify_members(zipped: ZipFile, task_name: str) -> None:
    membership: set[PurePosixPath] = set()
    files: set[PurePosixPath] = set()
    nonempty: set[PurePosixPath] = set()
    for entry in zipped.infolist():
        name = entry.filename.removesuffix("/")
        parts = name.split("/")
        path = PurePosixPath(name)
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if (
            parts[0] != task_name
            or any(part in ("", ".", "..") for part in parts)
            or (len(parts) == 1 and not entry.is_dir())
            or "\\" in name
            or path in membership
            or mode not in (0, stat.S_IFDIR if entry.is_dir() else stat.S_IFREG)
            or entry.flag_bits & 1
        ):
            raise ValueError(f"Unexpected ZIP member: {entry.filename}")
        membership.add(path)
        if not entry.is_dir():
            files.add(path)
            if entry.file_size:
                nonempty.add(path)
    if any(parent in files for path in membership for parent in path.parents):
        raise ValueError(f"ZIP uses a file as a directory: {zipped.filename}")
    for pattern in REQUIRED:
        requested = PurePosixPath(task_name) / pattern
        requested_pattern = requested.as_posix()
        if not any(
            len(path.parts) == len(requested.parts) and path.match(requested_pattern)
            for path in nonempty
        ):
            raise ValueError(f"Missing or empty {pattern} in {zipped.filename}")


def verify_archive(archive: Path, task_name: str, expected_size: int) -> None:
    if archive.stat().st_size != expected_size:
        raise ValueError(f"Expected {expected_size} bytes: {archive}")
    with ZipFile(archive) as zipped:
        verify_members(zipped, task_name)
        bad = zipped.testzip()
        if bad is not None:
            raise BadZipFile(f"Corrupt ZIP member: {bad} in {archive}")


def install_archive(archive: Path, source: Path) -> None:
    def check_inputs(directory: Path) -> None:
        for pattern in REQUIRED:
            if not any(
                p.is_file() and p.stat().st_size for p in directory.glob(pattern)
            ):
                raise ValueError(f"Missing or empty {pattern} in {directory}")

    if source.resolve() != source or (source.exists() and not source.is_dir()):
        raise FileExistsError(f"Keeping existing path: {source}")
    if source.is_dir():
        check_inputs(source)
        print(f"Keeping existing {source}", flush=True)
        return

    source.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=source.parent) as temporary, ZipFile(archive) as zipped:
        stage = Path(temporary) / source.name
        verify_members(zipped, source.name)
        # zipfile validates each file's CRC while extracting into the staging directory.
        zipped.extractall(temporary)
        check_inputs(stage)
        if source.exists() or source.is_symlink():
            raise FileExistsError(f"Keeping existing path: {source}")
        stage.rename(source)


def fetch(origin: dict[str, str], address: IPv4Address | None) -> bool:
    task = origin["task"]
    archive = OFFICIAL_ARCHIVES / "dextoolbench/data" / f"{task}.zip"
    partial = archive.with_suffix(".zip.part")
    expected_size = int(origin["bytes"])
    source = OFFICIAL_DATA / task
    try:
        archive.parent.mkdir(parents=True, exist_ok=True)
        lock = archive.with_suffix(".lock")
        if any(path.resolve() != path for path in (archive, partial, lock)):
            raise ValueError(f"Unexpected archive symlink: {archive}")
        with lock.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            if archive.exists():
                verify_archive(archive, source.name, expected_size)
            else:
                receive_archive(partial, origin, expected_size, address)
                archive.hardlink_to(partial)
                partial.unlink()
            install_archive(archive, source)
    except (*INVALID_ARCHIVE, OSError, subprocess.CalledProcessError) as error:
        print(f"UNAVAILABLE {task}: {error}", flush=True)
        return False
    print(f"READY {task}", flush=True)
    return True


def receive_archive(
    partial: Path,
    origin: dict[str, str],
    expected_size: int,
    address: IPv4Address | None,
) -> None:
    command = [
        "curl",
        "-q",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--connect-timeout",
        "20",
        "--speed-limit",
        "98304",
        "--speed-time",
        "75",
        "--max-time",
        "1800",
        "--continue-at",
        "-",
        "--header",
        f"If-Match: {origin['etag']}",
        "--output",
        str(partial),
    ]
    if address is not None:
        command.extend(["--resolve", f"download.cs.stanford.edu:443:{address}"])
    command.append(origin["url"])
    for attempt in range(6):
        try:
            if not partial.is_file() or partial.stat().st_size < expected_size:
                subprocess.run(command, check=True)
            verify_archive(partial, origin["task"].rsplit("/", 1)[-1], expected_size)
        except INVALID_ARCHIVE as error:
            if partial.is_file() and partial.stat().st_size >= expected_size:
                rejected = (
                    Path(mkdtemp(prefix=f"{partial.name}.invalid-", dir=partial.parent))
                    / partial.name
                )
                partial.rename(rejected)
                print(f"Retained invalid partial at {rejected}: {error}", flush=True)
            if attempt == 5:
                raise
        except subprocess.CalledProcessError:
            if attempt == 5:
                raise
        else:
            return
        time.sleep(2**attempt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=TASKS)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument(
        "--resolve-ip",
        type=IPv4Address,
        help="Use this IPv4 address for the Stanford HTTPS host during downloads.",
    )
    args = parser.parse_args()
    with DOWNLOADS.open() as table:
        origins = {
            record["task"]: record
            for record in csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE)
        }
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(
            pool.map(
                lambda task: fetch(origins[task], args.resolve_ip),
                dict.fromkeys(args.task or TASKS),
            )
        )
    print(f"{sum(results)}/{len(results)} official task inputs ready.")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
