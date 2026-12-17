"""Shared source and output boundaries for DexToolBench."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OFFICIAL_ARCHIVES = REPO / "downloads/official"
OFFICIAL_DATA = REPO / "dextoolbench/data"
OFFICIAL_TRAJECTORIES = REPO / "dextoolbench/trajectories"
OFFICIAL_POLICY = REPO / "pretrained_policy"
WORK_ROOT = REPO / "outputs/reproduction"


def is_recording(path: Path) -> bool:
    return any(p.name == "raw" and p.parent.name == "C" for p in (path, *path.parents))


def check_output(path: Path, source: Path) -> None:
    """Reject derived outputs inside the inputs, including through directory links."""
    protected = (
        source,
        OFFICIAL_ARCHIVES,
        OFFICIAL_DATA,
        OFFICIAL_TRAJECTORIES,
        OFFICIAL_POLICY,
        REPO / "assets",
    )
    resolved = path.resolve()
    if (
        is_recording(path)
        or is_recording(resolved)
        or any(p.resolve() in (resolved, *resolved.parents) for p in protected)
    ):
        raise ValueError(f"Output inside a protected source directory: {path}")
