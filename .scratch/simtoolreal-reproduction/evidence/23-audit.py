"""Read an isolated deployment record on CPU. Never start Kit or ROS."""

import argparse
import contextlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from deployment.wuji_sapg import WujiSapgPlayer
from dextoolbench.eval_inputs import InputFile
from dextoolbench.figure7 import read_frozen_policy
from dextoolbench.trial_report import summarize
from simtoolreal_shared.robot_profile import load_robot_profile

FAULTS = {
    "lost": ("tool", "tracking_lost"),
    "stale": ("tool", "stale"),
    "feedback_drop": ("feedback", "timeout"),
    "target_drop": ("target", "timeout"),
    "limit": ("target", "joint_limit"),
}


def verify_channels(report):
    isolation = report["isolation"]
    assert isolation["interfaces"] == ["lo"] and not isolation["routes"]
    assert isolation["localhost_only"] and isolation["rmw"] == "rmw_fastrtps_cpp"
    assert isolation["distro"] == "humble"
    for key in ("net", "ipc", "mnt", "shm"):
        assert isolation["parent"][key] != isolation["current"][key]
    assert len(report["process_checks"]) == 2
    assert all(not check["sdk_modules"] and not check["device_files"] for check in report["process_checks"])
    assert report["graph"] == report["final_graph"]
    assert report["graph"]["nodes"] == ["goal", "policy", "simulation"]
    namespace = report["namespace"]
    topics = report["graph"]["topics"]
    assert set(topics) == {namespace + "/" + name for name in ("tool", "feedback", "goal", "target")}
    assert topics[namespace + "/target"]["subscriptions"] == [namespace + "/simulation"]
    assert topics[namespace + "/target"]["publishers"] == [namespace + "/policy"]
    assert topics[namespace + "/feedback"]["publishers"] == [namespace + "/simulation"]
    assert topics[namespace + "/tool"]["publishers"] == [namespace + "/simulation"]


def verify_drives(report, profile):
    reset = report["reset"]
    assert reset["physics_dt"] == 1 / 120 and reset["step_dt"] == 1 / 60
    assert reset["warmup_steps"] == 2 and reset["max_periods"] == 600
    names, backend = report["sim_names"], report["physx"]["joint_names"]
    axes = list(profile.joint_names)
    assert len(set(names)) == len(names) == len(backend) == 27
    assert set(axes) == set(backend) == set(names)
    trace = report["physx"]["substeps"]
    assert len(trace) == 2 * len(report["accepted"]) == report["summary"]["physics_steps"]
    rows = [s for s in report["steps"] if "target" in s]
    error = []
    for i, (step, cmd) in enumerate(zip(rows, report["accepted"], strict=True)):
        assert step["physics_step"] == 2 * i
        assert step["stamp_ns"] == cmd["stamp_ns"] and cmd["name"] == axes
        assert step["start_ns"] <= cmd["received_ns"] <= step["applied_ns"] == trace[2 * i]["at_ns"]
        assert trace[2 * i + 1]["at_ns"] > step["applied_ns"]
        positions = dict(zip(cmd["name"], cmd["position"], strict=True))
        np.testing.assert_allclose(step["target"], [positions[k] for k in names], atol=1e-6, rtol=0)
        for j in (2 * i, 2 * i + 1):
            assert trace[j]["step"] == j + 1
            error.append(np.max(np.abs(np.array(trace[j]["target"]) - [positions[k] for k in backend])))
    assert error and max(error) < 1e-6
    return float(max(error))


def points(pose):
    # Independent implementation of ADR-0010, in metres and xyzw order.
    signs = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]])
    offsets = signs * [0.141, 0.03025, 0.0271] * 0.75
    return Rotation.from_quat(pose[3:]).apply(offsets) + pose[:3]


def verify_arrivals(report):
    assert not report["faults"] and not report["drops"]
    assert len(report["steps"]) == len(report["accepted"]) + 1
    assert len(report["accepted"]) == len(report["actions"])
    goals = report["sequence"]
    index, timer = 0, 1
    arrivals = []
    for i, (frame, goal) in enumerate(zip(report["steps"], report["goals"], strict=True)):
        assert frame["physics_step"] == i * 2 and frame["stamp_ns"] == goal["stamp_ns"]
        assert frame["goal_index"] == index + 1
        pose = np.array(frame["world_tool"])
        pose[:3] -= report["origin"]
        np.testing.assert_allclose(pose, frame["tool"], atol=1e-7, rtol=0)
        distance = np.max(np.linalg.norm(points(pose) - points(goals[index]), axis=1))
        assert abs(distance - frame["distance_m"]) < 1e-9
        if distance <= 0.015:
            index += 1
            arrivals.append(i)
            timer = 0
        assert goal["reached"] == index
        assert goal["pose"] == (goals[index] if index < len(goals) else None)
        if i + 1 < len(report["steps"]):
            assert index < len(goals) and timer < 600
            timer += 1
    assert report["summary"]["total_goals"] == len(goals)
    assert report["summary"]["goals_reached"] == index
    assert report["summary"]["progress_pct"] == 100 * index / len(goals)
    if report["termination"] == "timeout":
        assert timer == 600
    if report["termination"] == "completed":
        assert index == len(goals)
    return arrivals


def verify_timing(report):
    rows = report["steps"]
    starts = np.asarray([row["start_ns"] for row in rows], dtype=np.int64)
    accepted = np.asarray([row["received_ns"] for row in report["accepted"]], dtype=np.int64)
    applied = np.asarray([row["at_ns"] for row in report["physx"]["substeps"][::2]], dtype=np.int64)
    stats = report["summary"]
    assert np.all(np.diff(starts) > 0) and np.all(accepted >= starts[:-1])
    assert np.all(applied >= accepted) and np.all(applied < starts[1:])
    for name, times in (("source", starts), ("accepted", accepted), ("applied", applied)):
        if len(times) > 1:
            np.testing.assert_allclose(stats[name + "_hz"], 1e9 / np.mean(np.diff(times)), rtol=1e-9)
    for name, times in (("receive_latency_ms", accepted), ("latency_ms", applied)):
        ms = (times - starts[:-1]) / 1e6
        assert stats[name]["p50"] == np.median(ms)
        assert abs(stats[name]["p95"] - np.quantile(ms, 0.95)) < 1e-8
        assert stats[name]["maximum"] == np.max(ms)
    assert stats["over_one_period"] == (ms > 1000 / 60).sum()
    assert stats["sim_seconds"] == len(applied) / 60
    assert stats["wall_seconds"] == (report["end_ns"] - int(starts[0])) / 1e9
    assert stats["effective_hz"] == len(applied) / stats["wall_seconds"]
    return float(np.max(np.diff(starts)) / 1e6)


def verify_bounded_command(profile, action, cmd, q, previous, requested, last):
    """Recompute the sender interval, then check actual receiver timing separately."""
    assert cmd["stamp_ns"] == cmd["tool_ns"] == action["stamp_ns"]
    assert action["limited_ns"] <= action["sent_ns"] <= cmd["received_ns"]
    assert not action["infeasible"] and action["bounded"] == cmd["position"]
    actual = np.asarray(cmd["position"])
    proposal = np.array(action["requested"])
    assert proposal.shape == (27,) and np.isfinite(proposal).all()
    np.testing.assert_allclose(proposal, requested, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(actual, actual.astype(np.float32))
    reasons = {}
    bounded = []
    for i, (axis, speed) in enumerate(zip(profile.joint_names, profile.velocity, strict=True)):
        step = speed / 60
        limits = {
            "joint_limit": (profile.command_lower[i], profile.command_upper[i]),
            "target_step": (previous[i] - step, previous[i] + step),
        }
        if last is not None:
            source = action["stamp_ns"] - last["stamp_ns"]
            sent = action["limited_ns"] - last["sent_ns"]
            received = cmd["received_ns"] - last["received_ns"]
            assert min(source, sent, received) > 0
            change = speed * (min(source, sent) / 1e9)
            limits["target_rate"] = previous[i] - change, previous[i] + change
            assert abs(actual[i] - previous[i]) <= speed * (min(source, received) / 1e9)
        assert abs(actual[i] - q[i]) <= speed * 0.1
        assert abs(actual[i] - previous[i]) <= step
        lo = max(pair[0] for pair in limits.values())
        hi = min(pair[1] for pair in limits.values())
        assert lo <= actual[i] <= hi
        bounded.append(min(max(requested[i], lo), hi))
        if proposal[i] != actual[i]:
            # An adjacent float towards the request must already be unsafe.
            neighbour = float(np.nextafter(np.float32(actual[i]), np.float32(proposal[i])))
            assert not lo <= neighbour <= hi
            reasons[axis] = [key for key, (a, b) in limits.items() if not a <= proposal[i] <= b]
    assert reasons == action["limits"]
    return np.asarray(bounded)


def verified_feedback(report, profile, indices):
    """Pair all published feedback with the original simulator-order samples."""
    corrected = []
    events = []
    # A failed terminal pose is sent without a feedback packet.
    frames = report["steps"] if report["termination"] == "completed" else report["steps"][:-1]
    for frame in frames:
        q = np.asarray(frame["q"])[indices]
        assert np.isfinite(q).all()
        assert np.all(np.abs(np.asarray(frame["qd"])[indices]) <= profile.velocity)
        for axis in np.flatnonzero((q < profile.command_lower) | (q > profile.command_upper)):
            raw = float(q[axis])
            lower = raw < profile.command_lower[axis]
            stop = (profile.lower if lower else profile.upper)[axis]
            assert stop == (profile.command_lower if lower else profile.command_upper)[axis]
            assert raw == float(np.float32(raw)) and 0 < abs(raw - stop) <= 3e-7
            # Check distance by float bit pattern, independently of nextafter.
            assert abs(int(np.float32(raw).view("i4")) - int(np.float32(stop).view("i4"))) <= 2
            name = profile.joint_names[axis]
            events.append(dict(stamp_ns=frame["stamp_ns"], name=name, raw=raw, published=stop))
            q[axis] = stop
        corrected.append(q)
    by_axis = lambda event: (event["stamp_ns"], event["name"])
    assert sorted(events, key=by_axis) == sorted(report["feedback_roundoff"], key=by_axis)
    return corrected


def verify_policy(report, profile, inputs):
    player = WujiSapgPlayer(
        inputs["config"]["path"], inputs["checkpoint"]["path"], profile=profile, group_id=0
    )
    player.reset()
    lower, upper = np.asarray(profile.lower), np.asarray(profile.upper)
    indices = [report["sim_names"].index(name) for name in profile.joint_names]
    shaped = "feedback_roundoff" in report or any("requested" in a for a in report["actions"])
    feedback = verified_feedback(report, profile, indices) if shaped else None
    previous = feedback[0] if shaped else np.asarray(report["steps"][0]["q"])[indices]
    errors = []
    last = None
    samples = zip(report["steps"][:-1], report["actions"], report["accepted"], strict=True)
    for i, (step, action, cmd) in enumerate(samples):
        stamp = step["stamp_ns"]
        assert stamp == action["stamp_ns"] == action["tool_ns"]
        obs = np.asarray(action["observation"])
        q = feedback[i] if shaped else np.asarray(step["q"])[indices]
        qd = np.asarray(step["qd"])[indices]
        assert obs.shape == (134,) and np.isfinite(obs).all()
        np.testing.assert_allclose(obs[:27], 2 * (q - lower) / (upper - lower) - 1, atol=1e-6)
        np.testing.assert_allclose(obs[27:54], qd.clip(-10, 10), atol=1e-6)
        np.testing.assert_allclose(obs[54:81], previous, atol=1e-6)
        np.testing.assert_allclose(obs[131:], inputs["policy_scale"], atol=1e-6)
        assert abs(abs(np.dot(obs[88:92], step["tool"][3:])) - 1) < 1e-5
        palm_error = np.linalg.norm(obs[81:84] - step["palm"][:3])
        wrist_error = (
            Rotation.from_quat(obs[84:88]).inv() * Rotation.from_quat(step["palm"][3:])
        ).magnitude()
        # The normal CPU backend, independent of the ROS native-LSTM setting.
        actual = player.get_normalized_action(torch.tensor([action["observation"]]))[0].numpy()
        a = np.asarray(action["action"])
        assert a.shape == (27,)
        action_error = np.max(np.abs(actual - a))
        raw = lower + (a + 1) * (upper - lower) / 2
        raw[:7] = previous[:7] + 1.5 / 60 * a[:7]
        target = np.clip(0.9 * previous + 0.1 * np.clip(raw, lower, upper), lower, upper)
        if shaped:
            assert step["start_ns"] <= action["limited_ns"]
            target = verify_bounded_command(profile, action, cmd, q, previous, target, last)
            last = dict(stamp_ns=stamp, sent_ns=action["sent_ns"], received_ns=cmd["received_ns"])
        previous = np.array(cmd["position"])
        errors.append([palm_error, wrist_error, action_error, np.max(np.abs(target - previous))])
    peak = np.max(errors, axis=0)
    assert np.all(peak < [1e-5, 1e-5, 5e-5, 1e-6]), peak
    return dict(zip(("palm_m", "wrist_rad", "action", "absolute_target_rad"), peak.tolist(), strict=True))


def verify_fault(report, case):
    topic, reason = FAULTS[case]
    assert report["diagnostic_only"] and report["scenario"] == case
    assert report["termination"] == "fault_probe"
    faults = report["faults"]
    matched = [f for f in faults if (f["node"], f["stream"], f["reason"]) == ("simulation", topic, reason)]
    assert matched, (case, faults)
    assert report["probe"]["commands_during_fault"] == 0
    assert not any("target" in step for step in report["steps"][1:-1])
    if topic == "target":
        assert report["probe"]["inhibited"] and len(report["accepted"]) == 1
        assert any(f["reason"] == "inhibited" for f in faults)
    if case in ("lost", "stale"):
        assert len(report["accepted"]) == 2
        last = report["steps"][-1]
        assert report["accepted"][-1]["stamp_ns"] == last["stamp_ns"]
        order = [report["sim_names"].index(n) for n in report["accepted"][-1]["name"]]
        np.testing.assert_allclose(report["actions"][-1]["observation"][54:81], np.array(last["q"])[order])
    if reason == "timeout":
        assert len(report["drops"]) == 7
    return {
        "reason": reason,
        "commands": len(report["accepted"]),
        "dropped": len(report["drops"]),
        "inhibited": report["probe"]["inhibited"],
        "ms_from_last_good_sample": (matched[0]["received_ns"] - report["steps"][0]["start_ns"]) / 1e6,
    }


def audit(folder):
    files = {
        name: InputFile.read(folder / (name + ".json")) for name in ("selection", "task", "switch", *FAULTS)
    }
    run = files["selection"].json_object()
    assert run["scope"] == "sim2sim" and run["policy"]["group_id"] == 0
    if not run["diagnostic_only"]:
        frozen = read_frozen_policy(InputFile.verify(run["frozen_policy"]))
        assert frozen["run_id"] == run["selected_run"]
    inputs = run["inputs"]
    for key in (
        "checkpoint",
        "config",
        "m6s_usd",
        "model",
        "trajectory",
        "dataset",
        "grasp_box",
        "object_urdf",
        "visual_mesh",
        "table_urdf",
    ):
        InputFile.verify(inputs[key])
    for item in [run["urdf"], *run["local_ground"], *inputs["collision_meshes"]]:
        InputFile.verify(item)
    assert run["goals"] == json.loads(Path(inputs["trajectory"]["path"]).read_text())["goals"]
    profile = load_robot_profile("m6s-wuji", m6s_usd=inputs["m6s_usd"]["path"])
    episodes = {k: f.json_object() for k, f in files.items() if k != "selection"}
    physical_errors = []
    for name, row in episodes.items():
        assert row["scope"] == "sim2sim" and row["scenario"] == name
        assert row["selection"]["sha256"] == files["selection"].sha256 and row["trial"] == 1
        assert row["isolation"]["current"] == run["isolation"]["current"]
        verify_channels(row)
        physical_errors.append(verify_drives(row, profile))
    assert len({row["namespace"] for row in episodes.values()}) == len(episodes)
    task, switch = episodes["task"], episodes["switch"]
    assert task["sequence"] == run["goals"] and task["diagnostic_only"] == run["diagnostic_only"]
    assert task["termination"] in {"completed", "timeout", "fall", "hand_far"}
    assert switch["termination"] == "completed" and switch["diagnostic_only"]
    assert len(switch["sequence"]) == 2 and len(switch["accepted"]) >= 1
    poses = np.array([s["q"] for s in task["steps"]])
    assert np.all(np.ptp(poses, axis=0) > 1e-5)
    for scope, trials in (("checkpoint", 1), ("formal_sim", None)):
        try:
            summarize(
                [folder / "task.json"],
                scope=scope,
                dataset=Path(inputs["dataset"]["path"]),
                trials_per_task=trials,
            )
        except ValueError:
            continue
        raise AssertionError("A deployment file entered an evaluation report")
    return {
        "scope": "sim2sim",
        "diagnostic_only": run["diagnostic_only"],
        "task": inputs["task"],
        "runtime": run["runtime"],
        "source": {key: asdict(value) for key, value in files.items()},
        "policy": run["policy"],
        "isolation": task["isolation"],
        "graph": task["graph"],
        "sim_names": task["sim_names"],
        "physx_names": task["physx"]["joint_names"],
        "summary": task["summary"],
        "termination": task["termination"],
        "min_distance_m": min(row["distance_m"] for row in task["steps"]),
        "max_sampling_interval_ms": verify_timing(task),
        "arrival_steps": verify_arrivals(task),
        "controlled_switch_steps": verify_arrivals(switch),
        "joint_ranges_rad": np.ptp(poses, axis=0).tolist(),
        "max_drive_target_error_rad": max(physical_errors),
        "max_errors": verify_policy(task, profile, inputs),
        "faults": {name: verify_fault(episodes[name], name) for name in FAULTS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    with contextlib.redirect_stdout(sys.stderr):
        result = audit(args.folder)
    print(json.dumps(result, indent=2, allow_nan=False))
