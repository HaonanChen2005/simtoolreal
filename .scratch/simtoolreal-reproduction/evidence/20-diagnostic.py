"""Recheck one untrained, regression-only M6S rollout. No training or hardware."""

import argparse
import gzip
import json
from pathlib import Path


def prepare(out, usd):
    from deployment.tests.test_wuji_sapg import untrained_archive

    out.mkdir()
    untrained_archive(out, str(usd.resolve(strict=True)), 1)


def audit(out, usd, dataset):
    import numpy as np
    import torch
    from deployment.wuji_sapg import WujiSapgPlayer
    from dextoolbench.prepare_sources import sha256
    from simtoolreal_shared.robot_profile import load_robot_profile
    from simtoolreal_shared.task_progress import keypoint_distance

    report = json.loads((out / "rollout/eval.json").read_text())
    run, selected = report["run"], report["inputs"]
    assert run["scope"] == "regression" and run["diagnostic_only"] is True
    assert run["group_id"] == 0 and run["policy"]["epoch"] == run["policy"]["frame"] == 0
    assert run["run_id"] and run["num_episodes"] == 2 and run["control_hz"] == 60
    assert selected["platform"] == "m6s-wuji" and selected["task"] == "hammer/claw_hammer/swing_down"
    assert selected["dataset"]["sha256"] == sha256(dataset)
    assert selected["m6s_usd"]["sha256"] == sha256(usd)
    assert selected["model"]["sha256"] == sha256(usd.with_name("model.json"))
    assert selected["checkpoint"]["sha256"] == sha256(out / "untrained.pth")
    assert selected["config"]["sha256"] == sha256(out / "config.yaml")
    files = json.loads(dataset.read_text())["tasks"][selected["task"]]["files"]
    for name, key in (("object_urdf", "tool"), ("grasp_box", "grasp_box"), ("trajectory", "trajectory")):
        assert selected[name]["sha256"] == files[key]["sha256"]
    goals = json.loads(Path(selected["trajectory"]["path"]).read_text())["goals"]
    assert len(goals) == selected["goal_count"] == 37
    motion = run["motion"]
    assert motion["sha256"] == sha256(Path(motion["path"]))
    with gzip.open(motion["path"], "rt") as f:
        frames = [json.loads(line) for line in f]
    profile = load_robot_profile("m6s-wuji", m6s_usd=usd)
    player = WujiSapgPlayer(out / "config.yaml", out / "untrained.pth", profile=profile, group_id=0)
    action_errors, distance_errors = [], []
    assert len(report["resets"]) == len(report["trials"]) == 2
    for i, (reset, trial) in enumerate(zip(report["resets"], report["trials"], strict=True)):
        assert reset["seed"] == run["eval_seed"] + i and trial["trial"] == i + 1
        assert reset["robot_joint_names"] == list(profile.joint_names)
        assert reset["collision_shapes"] == 4 and len(reset["robot_joint_pos"]) == 27
        assert trial["status"] in ("completed", "failed") and trial["termination_reason"]
        assert trial["progress_pct"] == 100 * trial["goals_reached"] / 37
        assert trial["elapsed_sec"] == trial["policy_steps"] / 60
        assert trial["threshold_m"] == 0.015 and trial["comparison"] == "<="
        rows = [f for f in frames if f["trial"] == i + 1]
        assert len(rows) == trial["policy_steps"] > 0
        player.reset()
        for step, frame in enumerate(rows):
            assert frame["step"] == step and len(frame["q_rad"]) == 27
            assert len(frame["actor"]) == 134 and len(frame["action"]) == 27
            assert np.isfinite(frame["q_rad"]).all() and np.isfinite(frame["object_pose"]).all()
            error = keypoint_distance(frame["object_pose"], goals[frame["goal_index"] - 1])
            distance_errors.append(abs(error - frame["distance_m"]))
            actual = player.get_normalized_action(torch.tensor([frame["actor"]]))[0].numpy()
            action_errors.append(float(np.max(np.abs(actual - frame["action"]))))
    assert max(action_errors) < 5e-5 and max(distance_errors) < 1e-5
    print(json.dumps(dict(
        diagnostic_only=True, trials=len(report["trials"]), decisions=len(frames),
        max_abs_action_error=max(action_errors), max_distance_error_m=max(distance_errors),
        trial_steps=[trial["policy_steps"] for trial in report["trials"]],
        termination=[trial["termination_reason"] for trial in report["trials"]],
        report_sha256=sha256(out / "rollout/eval.json"),
    ), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "audit"])
    parser.add_argument("out", type=Path)
    parser.add_argument("usd", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.out, args.usd)
    else:
        if not __debug__:
            raise RuntimeError("Run without Python optimization flags")
        audit(args.out, args.usd, args.dataset)
