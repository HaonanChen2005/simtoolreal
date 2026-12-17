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
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from dextoolbench.data_paths import OFFICIAL_ARCHIVES, OFFICIAL_DATA
from dextoolbench.prepare_sources import TASKS

DOWNLOADS = Path(__file__).with_name("09-sources.tsv")
REQUIRED = ("cam_K.txt", "rgb/*.png", "depth/*.png", "masks/*.png", "poses.json")


def install_archive(archive: Path, source: Path) -> None:
    try:
        from dextoolbench.download import download_and_extract_zip
    except ModuleNotFoundError as error:
        if error.name != "dextoolbench.download":
            raise
    else:
        download_and_extract_zip(archive.as_uri(), source.parent, required=REQUIRED)
        return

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
        membership = set()
        for entry in zipped.infolist():
            name = entry.filename.rstrip("/")
            parts = name.split("/")
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if (
                parts[0] != source.name
                or any(part in ("", ".", "..") for part in parts)
                or (len(parts) == 1 and not entry.is_dir())
                or "\\" in name
                or name in membership
                or mode not in (0, stat.S_IFDIR if entry.is_dir() else stat.S_IFREG)
                or entry.flag_bits & 1
            ):
                raise ValueError(f"Unexpected ZIP member: {entry.filename}")
            membership.add(name)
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
            if not archive.exists():
                receive_archive(partial, origin, expected_size, address)
                archive.hardlink_to(partial)
                partial.unlink()
            if archive.stat().st_size != expected_size:
                raise ValueError(f"Expected {expected_size} bytes: {archive}")
            install_archive(archive, source)
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as error:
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
        if partial.is_file() and partial.stat().st_size >= expected_size:
            break
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError:
            if attempt == 5:
                raise
            time.sleep(2**attempt)
    if partial.stat().st_size != expected_size:
        raise ValueError(f"Expected {expected_size} bytes: {partial}")
    with ZipFile(partial) as zipped:
        bad = zipped.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt ZIP member: {bad} in {partial}")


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
