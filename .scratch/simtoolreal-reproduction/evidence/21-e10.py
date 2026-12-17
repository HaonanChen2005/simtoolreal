"""Replay epoch 10 or another verified #20 checkpoint on CPU without running Isaac Sim."""

import argparse
from contextlib import redirect_stdout
import gzip
import json
import math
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
REVISED = "cbf260fa142afd413ba2cb061117c176632318dc"
CHECKPOINT = "6ec31d6297f39b944e0e7fda4367a38e42c9a2c3585040095eb434fddabf1dc1"


def audit(path: Path, verified: Path | None = None) -> dict:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    plan_path = path.with_name("plan.json")
    plan = json.loads(plan_path.read_text())
    epoch, digest = 10, CHECKPOINT
    if verified:
        proof = json.loads(verified.read_text())
        training = plan["policy"]["training"]
        epoch, digest = proof["epoch"], proof["sha256"]
        assert all(proof[k] == v for k, v in {**training["archive"], **training["epoch"]}.items())
        assert proof["config_sha256"] == training["resolved"]["sha256"]
        assert sha256(Path(proof["stored"])) == digest
    revised = "evaluator" in plan
    commit = REVISED if revised else EVALUATION_COMMIT
    assert plan["scope"] == "checkpoint" and plan["run_id"] == f"e{epoch:06d}" + ("-v2" if revised else "")
    assert plan["trial_seeds"] == [42] and plan["inputs"]["checkpoint"]["sha256"] == digest
    report = campaign_report(plan)
    assert report == json.loads(path.read_text()) and report["overall"]["measured"] == 24
    inputs, policy = plan["inputs"], plan["policy"]
    profile = load_robot_profile("m6s-wuji", m6s_usd=inputs["m6s_usd"]["path"])
    with redirect_stdout(sys.stderr):
        player = WujiSapgPlayer(inputs["config"]["path"], inputs["checkpoint"]["path"],
                                profile=profile, group_id=0, device="cpu")
    assert player.has_optimizer_updates and player.lineage == policy["lineage"]
    assert player.epoch == epoch and player.frame == epoch * 393216
    maximum_action_error = maximum_distance_error = 0.0
    decisions = 0
    results = {}
    for task in TASKS:
        row, = report["tasks"][task]["trials"]
        source = Path(row["source"])
        raw = json.loads(source.read_text())
        run = raw["run"]
        assert run["git_commit"] == commit and run["local_changes"] is False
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
        pads, heights = [], []
        reset_z = raw["resets"][0]["start_pose"][2]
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
                if verified:
                    # #14: the five pad positions use task axes, relative to the palm.
                    actor = np.asarray(frame["actor"])
                    assert actor.shape == (134,) and np.isfinite(actor).all()
                    points = actor[92:107].reshape(5, 3) + actor[81:84]
                    pads.append(min(math.dist(point, frame["object_pose"][:3]) for point in points))
                    if step > 0:
                        heights.append(frame["object_pose"][2] - reset_z)
                action = player.get_normalized_action(torch.tensor([frame["actor"]]))[0].numpy()
                assert np.isfinite(action).all() and np.isfinite(frame["action"]).all()
                maximum_action_error = max(maximum_action_error, float(np.max(np.abs(action - frame["action"]))))
                decisions += 1
            assert next(stream, None) is None
        if revised:
            final = row["terminal_frame"]
            assert final["step"] == row["policy_steps"] and final["goal_index"] == active + 1
            assert len(final["q_rad"]) == 27 and np.isfinite(final["q_rad"]).all()
            distance = keypoint_distance(final["object_pose"], goals[active])
            maximum_distance_error = max(maximum_distance_error, abs(distance - final["distance_m"]))
            active += int(SIMULATION.accepts(final["distance_m"]))
            assert active == row["goals_reached"]
            if verified and final["step"]:
                heights.append(final["object_pose"][2] - reset_z)
        else:
            assert active + int(row["policy_steps"] in arrivals) == row["goals_reached"]
        results[task] = {
            "source_sha256": report["sources"][str(source)], "goal_count": len(goals),
            "reached": row["goals_reached"], "arrival_steps": arrivals,
            "min_first_goal_distance_m": trace[0]["minimum_distance_m"],
            "policy_steps": row["policy_steps"], "termination": row["termination_reason"],
        }
        if verified:
            results[task].update(
                initial_pad_distance_m=pads[0] if pads else None,
                min_post_warmup_pad_distance_m=min(pads[1:], default=None),
                max_post_warmup_z_from_reset_m=max(heights, default=None),
            )
    assert maximum_action_error < 5e-5 and maximum_distance_error < 1e-5
    result = {
        "scope": "checkpoint", "run_id": plan["run_id"], "evaluation_commit": commit,
        **({"terminal_poses_verified": True} if revised else {}),
        "sha256": {**{k: v["sha256"] for k, v in inputs.items()},
                   "plan": sha256(plan_path), "campaign": sha256(path)},
        "epoch_log": policy["training"]["epoch"], "group_id": player.group_id,
        "seed": 42, "overall": report["overall"], "decisions": decisions,
        "warmup_hits": sum(0 in item["arrival_steps"] for item in results.values()),
        "max_abs_action_error": maximum_action_error, "max_distance_error_m": maximum_distance_error,
        "tasks": results,
    }
    if verified:
        result["post_warmup_hits"] = sum(row["reached"] for row in results.values()) - result["warmup_hits"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--verified", type=Path, help="The selected #17 archive's verified.json")
    args = parser.parse_args()
    print(json.dumps(audit(args.campaign, args.verified), indent=2, allow_nan=False))
