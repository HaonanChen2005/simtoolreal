"""Prove existing B replays against the recorded camera poses by rendering again."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from dextoolbench.data_paths import REPO
from dextoolbench.pose_review import replay
from dextoolbench.prepare_sources import sha256
from dextoolbench.reconstruct_mesh import FULL_MESH
from dextoolbench.reprocess_official import read_json, write_new_json
from dextoolbench.track_poses import (
    reconstruction_source,
    replay_digests,
    tracking_inputs,
)


def attest(tracking: Path) -> Path:
    tracking = tracking.absolute()
    if tracking.resolve() != tracking or tracking.parent.name != "tracking":
        raise ValueError(f"Expected a real tracking run directory: {tracking}")
    work = tracking.parents[1]
    inputs = tracking_inputs(work)
    poses_path = tracking / "poses.json"
    poses_sha = sha256(poses_path)
    run = read_json(tracking / "run.json")
    camera = read_json(poses_path)
    if (
        run["poses_sha256"] != poses_sha
        or camera["inputs"] != inputs
        or camera["lost_frames"]
    ):
        raise ValueError(f"Expected a complete bound T_C_H estimate: {tracking}")
    source = reconstruction_source(work)
    with TemporaryDirectory() as directory:
        regenerated = Path(directory)
        replay(
            work,
            camera,
            regenerated,
            lift_frame=camera["lift_frame"],
            mesh_path=source / FULL_MESH,
        )
        observed = replay_digests(tracking, camera)
        expected = replay_digests(regenerated, camera)
        if expected != observed:
            bad = sorted(name for name in expected if expected[name] != observed[name])
            raise ValueError(f"Replay differs from regenerated evidence: {bad}")

    output = work / "tracking_checks" / f"{tracking.name}.json"
    record = {
        "method": "re-rendered_and_compared",
        "poses_sha256": poses_sha,
        "replay_sha256": expected,
        "renderer_sha256": sha256(REPO / "dextoolbench/pose_review.py"),
    }
    if output.exists():
        if read_json(output) != record:
            raise ValueError(f"Different replay attestation exists: {output}")
    else:
        write_new_json(output, record)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracking", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.tracking:
        print(attest(path))


if __name__ == "__main__":
    main()
