"""Keep resumable copies of the official archives and install their raw data."""

from __future__ import annotations

import argparse
import csv
import fcntl
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from ipaddress import IPv4Address
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import BadZipFile, ZipFile, ZipInfo

from dextoolbench.data_paths import OFFICIAL_ARCHIVES, OFFICIAL_DATA
from dextoolbench.official_archive import ARCHIVE_ERRORS, official_members
from dextoolbench.prepare_sources import TASKS

DOWNLOADS = Path(__file__).with_name("09-sources.tsv")
REQUIRED = ("cam_K.txt", "rgb/*.png", "depth/*.png", "masks/*.png", "poses.json")


def required_members(zipped: ZipFile, task_name: str) -> dict[str, ZipInfo]:
    members = official_members(zipped, task_name)
    nonempty = [PurePosixPath(name) for name, info in members.items() if info.file_size]
    for pattern in REQUIRED:
        depth = len(PurePosixPath(pattern).parts)
        if not any(
            len(path.parts) == depth and path.match(pattern) for path in nonempty
        ):
            raise ValueError(f"Missing or empty {pattern} in {zipped.filename}")
    return members


def verify_archive(archive: Path, task_name: str, expected_size: int) -> None:
    if archive.stat().st_size != expected_size:
        raise ValueError(f"Expected {expected_size} bytes: {archive}")
    with ZipFile(archive) as zipped:
        required_members(zipped, task_name)
        bad = zipped.testzip()
        if bad is not None:
            raise BadZipFile(f"Corrupt ZIP member: {bad} in {archive}")


def check_installed(source: Path, members: dict[str, ZipInfo]) -> None:
    for name, info in members.items():
        target = source / name
        if (
            target.resolve() != target
            or not target.is_file()
            or target.stat().st_size != info.file_size
        ):
            raise ValueError(f"Missing, linked, or truncated raw file: {target}")


def install_archive(archive: Path, source: Path) -> None:
    if source.resolve() != source or (source.exists() and not source.is_dir()):
        raise FileExistsError(f"Keeping existing path: {source}")
    with ZipFile(archive) as zipped:
        members = required_members(zipped, source.name)
        if source.is_dir():
            check_installed(source, members)
            print(f"Keeping existing {source}", flush=True)
            return

        source.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=source.parent) as temporary:
            stage = Path(temporary) / source.name
            # zipfile validates each file's CRC while extracting into staging.
            zipped.extractall(temporary)
            check_installed(stage, members)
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
    except (*ARCHIVE_ERRORS, OSError, subprocess.CalledProcessError) as error:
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
        except ARCHIVE_ERRORS as error:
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
