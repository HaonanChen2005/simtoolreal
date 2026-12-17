"""Read only the #20 epoch-10 campaign. Recompute policy actions and keypoint distances on CPU."""

import argparse
from contextlib import redirect_stdout
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

from deployment.wuji_sapg import WujiSapgPlayer
from dextoolbench.eval_inputs import InputFile
from dextoolbench.eval_m6s import campaign_report
from dextoolbench.prepare_sources import TASKS, sha256
from simtoolreal_shared.robot_profile import load_robot_profile
from simtoolreal_shared.task_progress import SIMULATION, keypoint_distance

EVALUATION_COMMIT = "1f69a04493fdf0c8e881622107d860bcfc0ebcc3"
CHECKPOINT = "6ec31d6297f39b944e0e7fda4367a38e42c9a2c3585040095eb434fddabf1dc1"


def audit(path: Path) -> dict:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    plan_path = path.with_name("plan.json")
    plan = json.loads(plan_path.read_text())
    assert plan["scope"] == "checkpoint" and plan["run_id"] == "e000010"
    assert plan["trial_seeds"] == [42] and plan["inputs"]["checkpoint"]["sha256"] == CHECKPOINT
    report = campaign_report(plan)
    assert report == json.loads(path.read_text()) and report["overall"]["measured"] == 24
    inputs, policy = plan["inputs"], plan["policy"]
    profile = load_robot_profile("m6s-wuji", m6s_usd=inputs["m6s_usd"]["path"])
    with redirect_stdout(sys.stderr):
        player = WujiSapgPlayer(inputs["config"]["path"], inputs["checkpoint"]["path"],
                                profile=profile, group_id=0, device="cpu")
    assert player.has_optimizer_updates and player.lineage == policy["lineage"]
    assert player.epoch == 10 and player.frame == 3932160
    maximum_action_error = maximum_distance_error = 0.0
    decisions = 0
    results = {}
    for task in TASKS:
        row, = report["tasks"][task]["trials"]
        source = Path(row["source"])
        raw = json.loads(source.read_text())
        run = raw["run"]
        assert run["git_commit"] == EVALUATION_COMMIT and run["local_changes"] is False
        assert raw["resets"][0]["robot_joint_names"] == list(profile.joint_names)
        assert raw["resets"][0]["seed"] == 42 and row["trial"] == 1
        goals = json.loads(InputFile.verify(raw["inputs"]["trajectory"]).read_text())["goals"]
        trace = raw["goal_trace"]
        arrivals = [item["arrival_policy_step"] for item in trace if item["arrival_policy_step"] is not None]
        assert len(arrivals) == row["goals_reached"]
        assert [r["goal_index"] for r in trace] == list(range(1, len(trace) + 1))
        assert row["elapsed_sec"] == row["policy_steps"] / 60
        player.reset()
        active = 0
        with gzip.open(run["motion"]["path"], "rt") as stream:
            for step in range(row["policy_steps"]):
                frame = json.loads(next(stream))
                assert frame["step"] == step and frame["trial"] == 1
                assert len(frame["q_rad"]) == 27 and np.isfinite(frame["q_rad"]).all()
                assert frame["goal_index"] == active + 1
                distance = keypoint_distance(frame["object_pose"], goals[active])
                maximum_distance_error = max(maximum_distance_error, abs(distance - frame["distance_m"]))
                assert SIMULATION.accepts(frame["distance_m"]) == (trace[active]["arrival_policy_step"] == step)
                active += int(SIMULATION.accepts(frame["distance_m"]))
                assert frame["action_goal_index"] == active + 1
                action = player.get_normalized_action(torch.tensor([frame["actor"]]))[0].numpy()
                maximum_action_error = max(maximum_action_error, float(np.max(np.abs(action - frame["action"]))))
                decisions += 1
            assert next(stream, None) is None
        assert active + int(row["policy_steps"] in arrivals) == row["goals_reached"]
        results[task] = {
            "source_sha256": report["sources"][str(source)], "goal_count": len(goals),
            "reached": row["goals_reached"], "arrival_steps": arrivals,
            "min_first_goal_distance_m": trace[0]["minimum_distance_m"],
            "policy_steps": row["policy_steps"], "termination": row["termination_reason"],
        }
    assert maximum_action_error < 5e-5 and maximum_distance_error < 1e-5
    return {
        "scope": "checkpoint", "run_id": plan["run_id"], "evaluation_commit": EVALUATION_COMMIT,
        "sha256": {**{k: v["sha256"] for k, v in inputs.items()},
                   "plan": sha256(plan_path), "campaign": sha256(path)},
        "epoch_log": policy["training"]["epoch"], "group_id": player.group_id,
        "seed": 42, "overall": report["overall"], "decisions": decisions,
        "warmup_hits": sum(0 in item["arrival_steps"] for item in results.values()),
        "max_abs_action_error": maximum_action_error, "max_distance_error_m": maximum_distance_error,
        "tasks": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    print(json.dumps(audit(parser.parse_args().campaign), indent=2, allow_nan=False))
