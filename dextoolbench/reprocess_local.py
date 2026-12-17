"""Process one sealed ZED 2i recording independently under C/derived."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from dextoolbench.data_paths import REPO, check_output
from dextoolbench.local_recordings import validate_recording
from dextoolbench.prepare_sources import sha256


def prepare_local(
    recording: Path, version: str, *, require_existing: bool = False
) -> Path:
    """Make an independent PNG-only working copy for the visual pipeline."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise ValueError("Expected a single version directory name")
    report = validate_recording(recording)
    recording = recording.resolve()
    work = recording.parents[4] / "derived" / report["task"] / version
    check_output(work, recording)
    if work.resolve() != work or any(
        p.name == "derived" and p.parent.name in ("B", "C") for p in recording.parents
    ):
        raise ValueError(f"Linked or nested derived output: {work}")
    capture = report["capture"]
    files = {
        name: digest
        for name, digest in report["sha256"].items()
        if name == "cam_K.txt"
        or (name.startswith(("rgb/", "depth/")) and name.endswith(".png"))
    }
    source = {
        **{
            k: report[k]
            for k in (
                "task",
                "recording_id",
                "frame_count",
                "first_frame",
                "last_frame",
                "size_wh",
                "depth_unit",
                "K",
                "timebase",
                "timestamps_s",
                "calibration",
            )
        },
        **{
            k: capture[k] for k in ("source_type", "batch_id", "tool", "task_direction")
        },
        "stage": "C",
        "diagnostic_only": bool(capture.get("diagnostic_only", False)),
        "version": version,
        "source": str(recording),
        "recording_manifest_sha256": sha256(recording / "manifest.json"),
        "output": str(work),
        "sha256": files,
    }
    if work.exists():
        for path in work.rglob("*"):
            if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
                raise ValueError(f"Linked derived input: {path}")
        if (work / "mesh_source.json").exists():
            raise ValueError("Reconstruct the full tool separately for each recording")
        demo = work / "demo"
        for stream in ("rgb", "depth"):
            for path in (demo / stream).iterdir():
                if path.relative_to(demo).as_posix() not in files:
                    raise ValueError(f"Unexpected working frame: {path}")
        record = work / "sources.json"
        if not record.is_file() or json.loads(record.read_text()) != source:
            raise FileExistsError(f"Different or incomplete local recording at {work}")
        for name, digest in files.items():
            target = work / "demo" / name
            if not target.is_file() or sha256(target) != digest:
                raise ValueError(f"Missing or modified copy: {target}")
        return work
    if require_existing:
        raise FileNotFoundError(f"Missing local version: {work}")
    work.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work.parent) as tmp:
        staged = Path(tmp) / "work"
        for name, digest in files.items():
            target = staged / "demo" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(recording / name, target)
            if sha256(target) != digest:
                raise ValueError(f"Recording changed while copying: {name}")
        (staged / "sources.json").write_text(
            json.dumps(source, indent=2, allow_nan=False) + "\n"
        )
        staged.rename(work)
    return work


def local_prompts(work: Path, path: Path, *, parts: bool = False) -> dict:
    """Bind annotation pixels to this recording, independent of B assets."""
    source = json.loads((work / "sources.json").read_text())
    prompts = json.loads(path.read_text())
    for key, expected in {
        "task": source["task"],
        "recording_manifest_sha256": source["recording_manifest_sha256"],
        "first_rgb_sha256": source["sha256"]["rgb/frame_0000.png"],
    }.items():
        if prompts.get(key) != expected:
            raise ValueError(f"Expected prompts for {key}={expected}")
    if prompts.get("align_to_official"):
        raise ValueError("Do not use align_to_official for local recordings")
    if parts:
        from dextoolbench.reconstruct_mesh import verify_object

        if prompts.get("orbit_first_rgb_sha256") != sha256(
            work / "orbit/rgb/frame_0000.png"
        ):
            raise ValueError("Part prompts have a different orbit_first_rgb_sha256")
        if verify_object(work / "demo")["points_xy_label"] != prompts["object"]:
            raise ValueError("Object prompts changed. Select a new version.")
        for part in ("handle", "head"):
            if part not in prompts:
                raise ValueError(f"Missing {part} prompts")
    return prompts


def process_recording(
    recording: Path,
    version: str,
    stage: str,
    *,
    prompts: Path | None = None,
    bake_view_size: int = 1024,
    lift_frame: int | None = None,
    render_batch_size: int | None = None,
    registration_frame: int = 0,
    registration_candidates: int = 1,
    tracking_iterations: int = 2,
) -> Path:
    """Run one offline processing stage on a named local version."""
    work = prepare_local(
        recording, version, require_existing=stage not in ("prepare", "vision")
    )
    if stage == "verify":
        from dextoolbench.local_review import verify_local

        return verify_local(work)
    if stage == "export":
        from dextoolbench.local_review import export_local

        return export_local(work)
    if stage == "prepare":
        return work
    if stage in ("vision", "parts") and prompts is None:
        raise ValueError("Select --prompts for this recording")
    if stage == "parts":
        local_prompts(work, prompts, parts=True)
        if (work / "mesh").exists():
            raise FileExistsError("Existing mesh. Select a new version.")
        subprocess.run(
            [
                REPO / "scripts/mesh.sh",
                "parts",
                "--recording",
                recording.resolve(),
                "--version",
                version,
                "--prompts",
                prompts.resolve(),
            ],
            check=True,
        )
        return work
    if stage == "vision":
        from dextoolbench.reconstruct_mesh import check_orbit, verify_object

        requested = local_prompts(work, prompts)
        for step, folder in (
            ("object", "demo/masks"),
            ("reconstruct", "reconstruction"),
            ("render", "orbit"),
        ):
            target = work / folder
            if not target.exists():
                subprocess.run(
                    [
                        REPO / "scripts/mesh.sh",
                        step,
                        "--recording",
                        recording.resolve(),
                        "--version",
                        version,
                        "--prompts",
                        prompts.resolve(),
                        "--bake-view-size",
                        str(bake_view_size),
                    ],
                    check=True,
                )
            if step == "object":
                if (
                    verify_object(work / "demo")["points_xy_label"]
                    != requested["object"]
                ):
                    raise ValueError("Object prompts changed. Select a new version.")
            elif step == "reconstruct":
                model = json.loads((target / "reconstruction.json").read_text())
                if (
                    model["bake_view_size_px"] != bake_view_size
                    or model["segmentation_sha256"]
                    != sha256(work / "demo/masks/segment.json")
                    or model["mesh_sha256"] != sha256(target / "mesh/mesh.obj")
                ):
                    raise ValueError(
                        "Reconstruction inputs changed. Select a new version."
                    )
            else:
                check_orbit(target)
                if (
                    json.loads((target / "orbit.json").read_text())["mesh_sha256"]
                    != model["mesh_sha256"]
                ):
                    raise ValueError("Orbit and reconstruction use different meshes")
        return work
    if stage == "track":
        source = json.loads((work / "sources.json").read_text())
        if lift_frame is None or not 0 < lift_frame < source["frame_count"] - 1:
            raise ValueError(
                "Use --lift-frame to select a lifted frame between the first and last"
            )
        if (work / "tracking/fp-01").exists():
            raise FileExistsError("Existing tracking run. Select a new version.")
        options = (
            ["--render-batch-size", str(render_batch_size)] if render_batch_size else []
        )
        subprocess.run(
            [
                REPO / "scripts/track_poses.sh",
                "--recording",
                recording.resolve(),
                "--version",
                version,
                "--run",
                "fp-01",
                "--lift-frame",
                str(lift_frame),
                "--registration-frame",
                str(registration_frame),
                "--registration-candidates",
                str(registration_candidates),
                "--tracking-iterations",
                str(tracking_iterations),
                *options,
            ],
            check=True,
        )
        return work
    raise ValueError(f"Unknown processing stage: {stage}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "vision", "parts", "track", "export", "verify")
    )
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--bake-view-size", type=int, choices=(512, 1024), default=1024)
    parser.add_argument("--lift-frame", type=int)
    parser.add_argument("--render-batch-size", type=int, choices=(32, 64, 128))
    parser.add_argument("--registration-frame", type=int, default=0)
    parser.add_argument(
        "--registration-candidates", type=int, choices=(1, 12, 24), default=1
    )
    parser.add_argument("--tracking-iterations", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    try:
        print(process_recording(**vars(args)))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
