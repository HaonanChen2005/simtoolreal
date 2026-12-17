"""Run the independently processed claw hammer and its official regression."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from dextoolbench.data_paths import OFFICIAL_POLICY, REPO, WORK_ROOT
from dextoolbench.prepare_sources import sha256
from simtoolreal_shared.task_progress import SIMULATION

TASK = "hammer/claw_hammer/swing_down"
DERIVED = WORK_ROOT / "B/derived" / TASK / "v1"
MESH = DERIVED / "mesh"
TRAJECTORY = DERIVED / "trajectories/world-01.json"
COMMAND = [
    str(REPO / "scripts/isaac3.sh"), "-m", "dextoolbench.eval_isaacsim",
    "--object_category", "hammer", "--object_name", "claw_hammer", "--task_name", "swing_down",
    "--platform", "kuka-sharpa", "--scope", "regression", "--num_episodes", "1",
    "--config_path", str(OFFICIAL_POLICY / "config.yaml"),
    "--checkpoint_path", str(OFFICIAL_POLICY / "model.pth"),
    "--z_offset", "0.03", "--downsample_factor", "1", "--trace_goals",
]
REPROCESSED = [
    "--object_urdf", str(MESH / "mesh_handle_frame/mesh_handle_frame_decomposed.urdf"),
    "--grasp_box", str(MESH / "grasp_box.json"),
    "--trajectory_path", str(TRAJECTORY),
]


def check_pose(actual: list[float], expected: list[float]) -> None:
    np.testing.assert_allclose(actual[:3], expected[:3], atol=1e-6, rtol=0)
    sign = 1 if np.dot(actual[3:], expected[3:]) >= 0 else -1
    np.testing.assert_allclose(actual[3:], np.asarray(expected[3:]) * sign, atol=1e-6, rtol=0)


def check_report(report: dict, manifest: dict) -> None:
    assert report["inputs"] == manifest
    reset = report["reset"]
    assert reset["object_urdf"] == manifest["object_urdf"]["path"]
    assert reset["collision_shapes"] == len(manifest["collision_meshes"])
    np.testing.assert_allclose(reset["policy_scale"], manifest["policy_scale"], atol=1e-6, rtol=0)
    check_pose(reset["start_pose"], manifest["start_pose"])

    trial, = report["trials"]
    goals = json.loads(Path(manifest["trajectory"]["path"]).read_text())["goals"]
    reached = trial["goals_reached"]
    assert len(goals) == trial["total_goals"] == manifest["goal_count"]
    assert trial["scope"] == "regression"
    assert trial["threshold_m"] == SIMULATION.threshold_m and trial["comparison"] == "<="
    assert trial["progress_pct"] == 100.0 * reached / len(goals)
    trace = report["goal_trace"]
    assert 1 <= len(trace) <= len(goals) and reached <= len(trace) <= reached + 1
    after = None
    for index, row in enumerate(trace):
        check_pose(row["pose"], goals[index])
        assert row["trial"] == 1 and row["goal_index"] == index + 1
        assert row["activated_after_policy_step"] == after
        after = row["arrival_policy_step"]
        distance = row["arrival_distance_m"]
        if index < reached:
            assert after is not None and distance is not None and SIMULATION.accepts(distance)
            assert row["minimum_distance_m"] <= distance
            assert (row["activated_after_policy_step"] is None
                    or after > row["activated_after_policy_step"])
        else:
            assert after is None and distance is None
            assert not SIMULATION.accepts(row["minimum_distance_m"])
    print(json.dumps(trial))
    print(f"Read back {len(trace)} goals in order, {reset['collision_shapes']} live collision shapes")


def input_files(manifest: dict) -> dict[Path, str]:
    records = [
        manifest[key] for key in (
            "object_urdf", "visual_mesh", "grasp_box", "trajectory",
            "checkpoint", "config", "table_urdf",
        )
    ] + manifest["collision_meshes"]
    return {Path(record["path"]): record["sha256"] for record in records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check_inputs", action="store_true")
    args = parser.parse_args()
    base = WORK_ROOT / "runs/kuka-sharpa"
    base.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="issue08-", dir=base))
    print(f"Run directory: {run.relative_to(REPO)}", flush=True)
    cases = (("official", []), ("reprocessed", REPROCESSED))
    manifests = {}
    files = {}
    for name, options in cases:
        command = [*COMMAND, *options, "--output_dir", str(run / name)]
        with (run / f"{name}-inputs.json").open("x") as output:
            subprocess.run([*command, "--check_inputs"], cwd=REPO, stdout=output, check=True)
        manifest = json.loads((run / f"{name}-inputs.json").read_text())
        manifests[name] = manifest
        files.update(input_files(manifest))
        print(f"{name}: {manifest['goal_count']} goals, {len(manifest['collision_meshes'])} collision parts")

    before = {path: path.stat().st_mtime_ns for path in files}
    if not args.check_inputs:
        for name, options in cases:
            command = [*COMMAND, *options, "--output_dir", str(run / name), "--capture_video"]
            print(shlex.join(command), flush=True)
            with (run / f"{name}.log").open("x") as log:
                subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
            report = json.loads((run / name / "eval.json").read_text())
            check_report(report, manifests[name])
            clip = run / name / "videos/clip_0000.mp4"
            subprocess.run([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames,duration",
                "-of", "json", str(clip),
            ], check=True)
    for path, expected in files.items():
        assert sha256(path) == expected and path.stat().st_mtime_ns == before[path], path
    print(f"Verified hashes and modification times of {len(files)} input files")


if __name__ == "__main__":
    main()
