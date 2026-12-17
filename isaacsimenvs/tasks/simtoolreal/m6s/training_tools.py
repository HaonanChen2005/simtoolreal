"""Reuse an explicitly selected and verified set of procedural tool USDs."""

import hashlib
import tarfile
from pathlib import Path


def restore_training_tools(urdfs, archive, expected_sha256, directory):
    """Bind the bake to the current generated source bytes, preserving the sampled order."""
    paths = [Path(path) for path in urdfs]
    combined = hashlib.sha256()
    for path in sorted(paths):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        combined.update(f"{digest}  ./{path.name}\n".encode())
    with Path(archive).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            combined.update(block)
        if combined.hexdigest() != expected_sha256:
            raise ValueError("Procedural URDFs or baked tool archive failed SHA-256 verification")
        stream.seek(0)
        directory.mkdir()
        with tarfile.open(fileobj=stream) as tar:
            tar.extractall(directory, filter="data")

    def models(role):
        root = directory / "baked_usd" / role
        return [str((root / path.stem / (path.stem + ".usda")).resolve(strict=True)) for path in paths]

    return models("object"), models("goalviz")
