"""Exercise the real Isaac Lab 3 evaluator with original and diagnostic inputs."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from numpy._core import multiarray

from dextoolbench.data_paths import (
    OFFICIAL_DATA,
    OFFICIAL_POLICY,
    OFFICIAL_TRAJECTORIES,
    REPO,
    WORK_ROOT,
)
from dextoolbench.prepare_sources import sha256

TASK = "hammer/claw_hammer/swing_down"
MESH = WORK_ROOT / "B/derived" / TASK / "v1/mesh"
ASSET = MESH / "mesh_handle_frame/mesh_handle_frame_decomposed.urdf"
BOX = MESH / "grasp_box.json"
ORIGINAL = (
    REPO / "assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer_decomposed.urdf"
)


def originals():
    return {
        str(path.relative_to(REPO)): (sha256(path), path.stat().st_mtime_ns)
        for root in (
            OFFICIAL_POLICY,
            OFFICIAL_DATA,
            OFFICIAL_TRAJECTORIES,
            REPO / "assets/urdf/dextoolbench",
            REPO / "assets/urdf/kuka_sharpa_description",
            MESH,
        )
        for path in root.rglob("*")
        if path.is_file()
    }


def verify_reset(report):
    inputs = report["inputs"]
    actual = report["reset"]
    assert actual["object_urdf"] == inputs["object_urdf"]["path"]
    assert actual["collision_shapes"] == len(inputs["collision_meshes"])
    for key in ("policy_scale", "start_pose", "first_goal"):
        np.testing.assert_allclose(actual[key], inputs[key], atol=1e-6)
    print("Verify reset", json.dumps(actual))
    for trial in report["trials"]:
        assert trial["scope"] == "regression"
        assert trial["checkpoint"] == "sha256:" + inputs["checkpoint"]["sha256"]
        assert trial["trajectory"] == "sha256:" + inputs["trajectory"]["sha256"]
        assert trial["threshold_m"] == 0.015 and trial["comparison"] == "<="
        print("Trial", json.dumps(trial))


def run(folder: Path, name: str, *options: str):
    destination = folder / name
    cmd = [
        "scripts/isaac3.sh",
        "dextoolbench/eval_isaacsim.py",
        "--object_category",
        "hammer",
        "--object_name",
        "claw_hammer",
        "--task_name",
        "swing_down",
        "--output_dir",
        str(destination),
        "--viz",
        "none",
        *options,
    ]
    print("$", " ".join(cmd), flush=True)
    with (folder / f"{name}.log").open("x") as log:
        subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = json.loads((destination / "eval.json").read_text())
    inputs = report["inputs"]
    metadata = report["run"]
    assert metadata["output_dir"] == str(destination)
    assert (
        metadata["git_commit"]
        and metadata["code_sha256"]["dextoolbench/eval_isaacsim.py"]
    )
    assert metadata["num_episodes"] == len(report["trials"])
    assert inputs["table_urdf"]["path"] == str(REPO / "assets/urdf/table_narrow.urdf")
    print("Run metadata", json.dumps(metadata))
    print("platform", inputs["platform"], "frame", inputs["tool_frame"])
    print("tool", inputs["object_urdf"]["path"], inputs["object_urdf"]["sha256"])
    print("trajectory", inputs["trajectory"]["sha256"], "goals", inputs["goal_count"])
    print("policy scale", inputs["policy_scale"], "source", inputs["scale_source"])
    print(
        "lengths", report["episode_lengths"], "progress %", report["episode_goal_pcts"]
    )
    for source in [
        "config",
        "checkpoint",
        "object_urdf",
        "table_urdf",
        "visual_mesh",
        "trajectory",
        "grasp_box",
    ]:
        assert inputs[source]["sha256"] == sha256(Path(inputs[source]["path"]))
    for part in inputs["collision_meshes"]:
        assert part["sha256"] == sha256(Path(part["path"]))
    verify_reset(report)
    return report


def diagnostic_files(folder: Path):
    # Store only the original actor. Its file hash is different from the training checkpoint.
    with torch.serialization.safe_globals(
        [
            (multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            np.dtypes.Float64DType,
            np.dtypes.Float32DType,
            np.dtypes.Int64DType,
            np.dtypes.Int32DType,
        ]
    ):
        saved = torch.load(
            OFFICIAL_POLICY / "model.pth", weights_only=True, map_location="cpu"
        )[0]
    checkpoint = folder / "actor.pth"
    torch.save({"model": saved["model"]}, checkpoint)
    config = folder / "diagnostic.yaml"
    config.write_text("# diagnostic\n" + (OFFICIAL_POLICY / "config.yaml").read_text())
    trajectory = folder / "diagnostic.json"
    data = {
        "task": TASK,
        "tool_frame": "H",
        "position_unit": "m",
        "frame": "world",
        "quaternion_order": "xyzw",
        "mesh_sha256": sha256(MESH / "mesh_handle_frame/mesh_handle_frame.obj"),
        "start_pose": [0.09, 0.08, 0.60, 0, 0, 0, 1],
        "goals": [[0.09, 0.08, z, 0, 0, 0, 1] for z in (0.63, 0.62)],
    }
    trajectory.write_text(json.dumps(data, indent=2))
    return [
        "--platform",
        "kuka-sharpa",
        "--checkpoint_path",
        str(checkpoint),
        "--config_path",
        str(config),
        "--object_urdf",
        str(ASSET),
        "--grasp_box",
        str(BOX),
        "--trajectory_path",
        str(trajectory),
    ]


def main():
    base = WORK_ROOT / "runs/kuka-sharpa"
    base.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="issue07-", dir=base))
    print("Run", folder, flush=True)
    before = originals()
    (folder / "before.json").write_text(json.dumps(before, indent=2))
    options = diagnostic_files(folder)
    diagnostic = run(folder, "diagnostic", *options, "--num_episodes", "2")
    chosen = diagnostic["inputs"]
    assert chosen["object_urdf"]["path"] == str(ASSET)
    assert chosen["trajectory"]["path"] == str(folder / "diagnostic.json")
    assert chosen["checkpoint"]["path"] == str(folder / "actor.pth")
    assert chosen["config"]["path"] == str(folder / "diagnostic.yaml")
    assert len(chosen["collision_meshes"]) == 4
    np.testing.assert_allclose(
        chosen["policy_scale"], [2.910522, 0.846341, 0.532458], atol=1e-6
    )
    assert diagnostic["episode_lengths"] == [1, 1]
    assert diagnostic["episode_goal_pcts"] == [100, 100]
    assert [trial["trial"] for trial in diagnostic["trials"]] == [1, 2]

    original = run(folder, "default")
    official = original["inputs"]
    assert official["object_urdf"]["path"] == str(ORIGINAL)
    assert official["trajectory"]["path"] == str(OFFICIAL_TRAJECTORIES / f"{TASK}.json")
    assert official["checkpoint"]["path"] == str(OFFICIAL_POLICY / "model.pth")
    assert len(official["collision_meshes"]) == 5
    assert official["policy_scale"] == [2.5, 0.5625, 0.375]
    assert official["goal_count"] == 37
    assert official["checkpoint"]["sha256"] != chosen["checkpoint"]["sha256"]
    assert original["trials"][0]["total_goals"] == 37
    after = originals()
    (folder / "after.json").write_text(json.dumps(after, indent=2))
    assert before == after
    print(len(before), "original and B files unchanged (sha256, mtime_ns)")


if __name__ == "__main__":
    main()
