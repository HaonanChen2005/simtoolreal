"""Install one official archive without merging it into an existing directory."""

from __future__ import annotations

import hashlib
import stat
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile

from dextoolbench.data_paths import is_recording

DEFAULT_DOWNLOAD_URL = "https://download.cs.stanford.edu/juno/simtoolreal/"


def download_and_extract_zip(
    url: str,
    extract_to: Path,
    *,
    folder_name: str | None = None,
    required: tuple[str, ...] = (),
) -> None:
    """Install the ZIP's top-level folder under extract_to without replacing files."""

    def check_contents(folder: Path) -> None:
        for pattern in required:
            if not any(p.is_file() and p.stat().st_size for p in folder.glob(pattern)):
                raise ValueError(f"Missing or empty {pattern} in {folder}")

    archive_path = Path(urlparse(url).path)
    name = archive_path.stem
    if archive_path.suffix != ".zip" or name in {"", ".", ".."}:
        raise ValueError(f"Invalid archive name: {archive_path.name}")
    destination = extract_to / (folder_name or name)
    if is_recording(destination) or is_recording(destination.resolve()):
        raise ValueError(f"Cannot install official data in C/raw: {destination}")
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise FileExistsError(f"Keeping existing path: {destination}")
    if destination.is_dir():
        check_contents(destination)
        print(f"Keeping existing {destination}")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / "download.zip"
        print(f"Downloading {url} to {destination}", flush=True)
        digest = hashlib.sha256()
        last_update = time.monotonic()
        with urlopen(url, timeout=60) as response, archive.open("xb") as stream:
            total = response.headers.get("Content-Length")
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(chunk)
                digest.update(chunk)
                if time.monotonic() - last_update >= 15:
                    print(
                        f"Downloaded {stream.tell()} / {total or '?'} bytes", flush=True
                    )
                    last_update = time.monotonic()
            if total and stream.tell() != int(total):
                raise OSError(f"Incomplete download: {url}")
        print(f"{name}.zip SHA-256: {digest.hexdigest()}")
        with ZipFile(archive) as zipped:
            for info in zipped.infolist():
                parts = info.filename.rstrip("/").split("/")
                if (
                    parts[0] != name
                    or any(part in {"", ".", ".."} for part in parts)
                    or "\\" in info.filename
                    or stat.S_ISLNK(info.external_attr >> 16)
                ):
                    raise ValueError(f"Unexpected archive member: {info.filename}")
            zipped.extractall(tmp)
        folder = Path(tmp) / name
        check_contents(folder)
        folder.rename(destination)
