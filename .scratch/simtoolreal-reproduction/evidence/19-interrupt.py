"""Exercise a controlled operator interruption between two real Isaac steps."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym

from dextoolbench.data_paths import REPO, WORK_ROOT
from dextoolbench.eval_isaacsim import main
from dextoolbench.prepare_sources import sha256


class InterruptSecondTrial(gym.Wrapper):
    """Let trial one finish. Stop trial two immediately after its eighth hit."""

    trial = 0
    reached = 0

    def reset(self, **kwargs):
        self.trial += 1
        self.reached = 0
        return super().reset(**kwargs)

    def step(self, action):
        if self.trial == 2 and self.reached == 8:
            raise KeyboardInterrupt
        transition = super().step(action)
        self.reached = int(transition[-1]["episode_final"]["successes"][0].item())
        return transition


def check():
    base = WORK_ROOT / "runs/kuka-sharpa"
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="issue19-interrupt-", dir=base))
    output = root / "evals"
    print("[test] run", root, flush=True)
    mesh = REPO / "assets/urdf/dextoolbench/hammer/claw_hammer/claw_hammer.obj"
    trajectory = root / "ten-goals.json"
    # All ten goals follow the test body's free fall. Each policy step contains
    # two semi-implicit 120 Hz physics steps, starting from zero velocity.
    trajectory.write_text(
        json.dumps(
            {
                "task": "hammer/claw_hammer/swing_down",
                "tool_frame": "H",
                "frame": "world",
                "position_unit": "m",
                "quaternion_order": "xyzw",
                "mesh_sha256": sha256(mesh),
                "start_pose": [0.09, -0.25, 0.78, 0, 0, 0, 1],
                "goals": [
                    [0.09, -0.25, 0.81 - 9.81 * i * (2 * i + 1) / 120**2, 0, 0, 0, 1]
                    for i in range(1, 11)
                ],
            }
        )
    )
    argv = [
        "dextoolbench/eval_isaacsim.py",
        "--object_category",
        "hammer",
        "--object_name",
        "claw_hammer",
        "--task_name",
        "swing_down",
        "--num_episodes",
        "3",
        "--trajectory_path",
        str(trajectory),
        "--viz",
        "none",
        "--output_dir",
        str(output),
    ]
    # Isaac Lab closes Kit with exit status 130 on KeyboardInterrupt.
    with (root / "interrupt.log").open("x") as log:
        process = subprocess.run(
            [sys.executable, "-u", __file__, "--child", *argv],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    assert process.returncode == 130, (process.returncode, root / "interrupt.log")
    print("[test] Interrupted Isaac process exited with status 130")
    report = json.loads((output / "eval.json").read_text())
    for row in report["trials"]:
        print("[test]", json.dumps(row))
    assert [r["status"] for r in report["trials"]] == [
        "completed",
        "aborted",
        "missing",
    ]
    assert [r["trial"] for r in report["trials"]] == [1, 2, 3]
    assert [r["progress_pct"] for r in report["trials"]] == [100.0, 80.0, None]
    assert [r["goals_reached"] for r in report["trials"]] == [10, 8, 0]
    assert report["trials"][2]["elapsed_sec"] is None
    assert report["episode_lengths"] == [9, 7]
    assert report["episode_goal_pcts"] == [100.0, 80.0]
    assert report["avg_goal_pct"] == 90.0
    print("[test] PASS. Missing trial excluded. Completed and aborted trials retained.")


if __name__ == "__main__" and sys.argv[1:2] == ["--child"]:
    original = gym.make

    def wrapped(*args, **kwargs):
        return InterruptSecondTrial(original(*args, **kwargs))

    with patch.object(gym, "make", wrapped), patch.object(sys, "argv", sys.argv[2:]):
        main()
elif __name__ == "__main__":
    check()
