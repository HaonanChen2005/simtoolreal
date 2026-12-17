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


def check_report_output(path: Path) -> None:
    """Keep reports outside published data, frozen policies and training runs."""
    check_output(path, OFFICIAL_DATA)
    for location in (path.absolute(), path.resolve()):
        for parent in (location, *location.parents):
            if (
                parent.name in {"raw", "derived", "datasets"} and parent.parent.name in {"B", "C"}
                or parent.name == "checkpoints" and "runs" in parent.parts
                or parent.name == "0_m6s_wuji_sapg"
                or (parent / "run.json").is_file() and (parent / ".hydra").is_dir()
                or (parent / "policy.json").is_file() and (parent / "model.pth").is_file()
                or (parent / "model.json").is_file() and (parent / "m6s.usdc").is_file()
            ):
                raise ValueError(f"Report inside a data or checkpoint directory: {path}")
