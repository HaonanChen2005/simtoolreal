"""Verify warm-up and partial progress in the real single-tool evaluation entry point."""

import json
import subprocess
import tempfile
from pathlib import Path

from dextoolbench.data_paths import REPO, WORK_ROOT
from dextoolbench.prepare_sources import sha256

mesh = REPO / "assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer.obj"
base = WORK_ROOT / "runs/kuka-sharpa"
base.mkdir(parents=True, exist_ok=True)
root = Path(tempfile.mkdtemp(prefix="issue19-", dir=base))
print("Output", root, flush=True)
# First eight targets follow a short free fall with two 1/120 s substeps per
# policy interval. Two unreachable targets then force an incomplete trial.
prefix = [
    [0.09, -0.25, 0.81 - 9.81 * i * (2 * i + 1) / 120**2, 0, 0, 0, 1]
    for i in range(1, 9)
]
sequence = prefix + [[0.09, -0.25, 3.0, 0, 0, 0, 1]] * 2
for case, targets in [("warmup", prefix[:1]), ("partial", sequence)]:
    trajectory = root / f"{case}.json"
    trajectory.write_text(
        json.dumps(
            {
                "task": "hammer/claw_hammer/swing_down",
                "tool_frame": "H",
                "position_unit": "m",
                "frame": "world",
                "quaternion_order": "xyzw",
                "mesh_sha256": sha256(mesh),
                "start_pose": [0.09, -0.25, 0.78, 0, 0, 0, 1],
                "goals": targets,
            }
        )
    )
    cmd = [
        "scripts/isaac3.sh",
        "dextoolbench/eval_isaacsim.py",
        "--object_category",
        "hammer",
        "--object_name",
        "claw_hammer",
        "--task_name",
        "swing_down",
        "--num_episodes",
        "2",
        "--trajectory_path",
        str(trajectory),
        "--viz",
        "none",
        "--output_dir",
        str(root / case),
    ]
    print("$", " ".join(cmd), flush=True)
    with (root / f"{case}.log").open("x") as log:
        subprocess.run(cmd, cwd=REPO, check=True, stdout=log, stderr=subprocess.STDOUT)
    report = json.loads((root / case / "eval.json").read_text())
    trials = report["trials"]
    print("Policy steps", report["episode_lengths"], flush=True)
    for t in trials:
        print(json.dumps(t), flush=True)
    assert [t["trial"] for t in trials] == [1, 2]
    assert all(t["scope"] == "regression" for t in trials)
    for trial, steps, score in zip(
        trials, report["episode_lengths"], report["episode_goal_pcts"]
    ):
        assert trial["elapsed_sec"] == steps / 60
        assert trial["progress_pct"] == score
        assert trial["trajectory"] == "sha256:" + sha256(trajectory)
        assert trial["termination_reason"]
        assert trial["total_goals"] == len(targets)
        if case == "warmup":
            assert score == 100 and steps == 0 and trial["status"] == "completed"
            assert trial["termination_reason"] == "max_successes"
        else:
            assert (
                score == 80
                and trial["goals_reached"] == 8
                and trial["status"] == "failed"
                and trial["termination_reason"] == "fall"
            )
    print(case, "PASS", flush=True)
