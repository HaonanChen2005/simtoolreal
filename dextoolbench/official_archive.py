"""Validate the member layout of a DexToolBench release archive."""

from __future__ import annotations

import stat
import zipfile
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile, ZipInfo
from zlib import error as ZlibError

ARCHIVE_ERRORS = (BadZipFile, ZlibError, ValueError, NotImplementedError, EOFError)

_SUPPORTED_COMPRESSION = {zipfile.ZIP_STORED}
for _method, _codec in (
    (zipfile.ZIP_DEFLATED, "zlib"),
    (zipfile.ZIP_BZIP2, "bz2"),
    (zipfile.ZIP_LZMA, "lzma"),
):
    if getattr(zipfile, _codec, None) is not None:
        _SUPPORTED_COMPRESSION.add(_method)


def official_members(zipped: ZipFile, folder: str) -> dict[str, ZipInfo]:
    """Return regular files keyed by POSIX member paths relative to the task folder."""
    if folder in ("", ".", "..") or any(c in folder for c in "/\\\0"):
        raise ValueError(f"Expected a top-level task folder, got {folder!r}")

    seen: set[PurePosixPath] = set()
    files: dict[PurePosixPath, ZipInfo] = {}
    for entry in zipped.infolist():
        parts = entry.filename.removesuffix("/").split("/")
        directory = entry.is_dir()
        path = PurePosixPath(*parts)
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if (
            parts[0] != folder
            or any(part in ("", ".", "..") for part in parts)
            or (len(parts) == 1 and not directory)
            or "\\" in entry.filename
            or entry.orig_filename != entry.filename
            or path in seen
            or mode not in (0, stat.S_IFDIR if directory else stat.S_IFREG)
            or entry.flag_bits & 0x61
        ):
            raise ValueError(f"Unexpected ZIP member: {entry.filename}")
        if entry.compress_type not in _SUPPORTED_COMPRESSION:
            raise NotImplementedError(
                f"Unsupported ZIP compression {entry.compress_type}: {entry.filename}"
            )
        seen.add(path)
        if not directory:
            files[path] = entry

    if any(parent in files for path in seen for parent in path.parents):
        raise ValueError(f"ZIP uses a file as a directory: {zipped.filename}")
    return {path.relative_to(folder).as_posix(): entry for path, entry in files.items()}
