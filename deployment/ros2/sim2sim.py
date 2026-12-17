"""Isolated M6S/Wuji Sim2Sim deployment. No hardware transport or task scoring."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
from rclpy.executors import SingleThreadedExecutor, TimeoutObject

from dextoolbench.eval_inputs import EvaluationInputs, InputFile, check_evaluation_output, resolve_inputs
from dextoolbench.figure7 import read_frozen_policy, training_binding
from dextoolbench.prepare_sources import run_metadata

from simtoolreal_shared.task_progress import SIMULATION, keypoint_distance

from .isolation import offline_session, verify_graph
from .nodes import GoalNode, PolicyNode, SimulationNode, WujiPolicy, new_report, pose_array
from .replay import ReplayPolicy, spin_until


@dataclass
class Selection:
    inputs: EvaluationInputs
    policy: WujiPolicy
    record: dict


def select_task(*, task: str, urdf: Path, frozen_policy=None, diagnostic=False,
                config=None, checkpoint=None, m6s_usd=None, dataset=None):
    """Bind a reviewed policy, or a marked single-checkpoint diagnostic, to one B task."""
    if not diagnostic and not frozen_policy:
        raise ValueError("Supply a frozen policy or request a diagnostic explicitly")
    paths = dict(config=config, checkpoint=checkpoint, m6s_usd=m6s_usd, dataset=dataset)
    if frozen_policy:
        if diagnostic or any(paths.values()):
            raise ValueError("Cannot override a frozen policy")
        frozen = read_frozen_policy(frozen_policy)
        paths = {k: Path(frozen["inputs"][k]["path"]) for k in paths}
    elif not all(paths.values()):
        raise ValueError("Diagnostic needs config, checkpoint, m6s_usd and dataset")
    inputs = resolve_inputs(
        task, platform="m6s-wuji", config_path=paths["config"], checkpoint_path=paths["checkpoint"],
        m6s_usd=paths["m6s_usd"], dataset=paths["dataset"],
    )
    policy = WujiPolicy(
        config=inputs.config.path, checkpoint=inputs.checkpoint.path, urdf=urdf, group_id=0,
        box_size_m=inputs.grasp_box.json_object()["size_m"],
    )
    player = policy.player
    if not player.has_optimizer_updates or not player.lineage or player.epoch <= 0:
        raise ValueError("Expected a trained M6S SAPG archive")
    identity = dict(
        epoch=player.epoch, frame=player.frame, group_id=player.group_id,
        lineage=player.lineage, actions=player.num_actions, actor=player.num_observations,
        critic=player.num_states,
    )
    manifest = inputs.manifest()
    record = dict(
        scope="sim2sim", diagnostic_only=diagnostic, inputs=manifest, policy=identity,
        urdf=asdict(InputFile.read(urdf)), base_pose=policy.base_pose, goals=inputs.goals,
    )
    if frozen_policy:
        if any(manifest[k] != v for k, v in frozen["inputs"].items()) or any(
            frozen["policy"][k] != v for k, v in identity.items()
        ):
            raise ValueError("Sim2Sim inputs differ from the frozen selection")
        record.update(frozen_policy=asdict(InputFile.read(frozen_policy)), selected_run=frozen["run_id"])
    else:
        identity["training"] = training_binding(manifest, dict(identity, diagnostic_only=False))
    return Selection(inputs, policy, record)


ENDPOINTS = {
    "tool": ("geometry_msgs/msg/PoseArray", "simulation", ("goal", "policy", "simulation")),
    "goal": ("geometry_msgs/msg/PoseArray", "goal", ("policy", "simulation")),
    "feedback": ("sensor_msgs/msg/JointState", "simulation", ("policy", "simulation")),
    "target": ("sensor_msgs/msg/JointState", "policy", ("simulation",)),
}


FAULTS = ("lost", "stale", "limit", "feedback_drop", "target_drop")


def run_episode(plant, policy, goals, *, fault=None):
    """One private Humble graph and recurrent state per deployment episode."""
    if fault is not None and fault not in FAULTS:
        raise ValueError("Unknown fault injection")
    policy.reset()
    with offline_session() as session:
        report = new_report(session)
        report.update(steps=[], fault=fault, sequence=goals, sim_names=plant.joint_names, origin=plant.origin)
        executor = SingleThreadedExecutor(context=session.context)
        goal = GoalNode(session, report, goals)
        sim = SimulationNode(session, report, policy.profile, plant.joint_names)
        policy_type = ReplayPolicy if fault in ("limit", "target_drop") else PolicyNode
        actor = policy_type(session, report, policy, synchronized=True)
        nodes = (goal, sim, actor)
        try:
            for node in nodes:
                executor.add_node(node)
            spin_until(executor, time.monotonic_ns() + 50_000_000)
            report["graph"] = verify_graph(sim, ENDPOINTS)
            report["termination"] = _drive(plant, executor, report, goal, sim, actor)
            report["end_ns"] = time.monotonic_ns()
            report["final_graph"] = verify_graph(sim, ENDPOINTS)
            report["summary"] = _summary(report, goal.progress)
        finally:
            executor.shutdown()
            for node in nodes:
                node.destroy_node()
    return report


def _drive(plant, executor, report, goal, sim, actor):
    wait = TimeoutObject(0.001)
    periods = 1  # The zero-action warm-up used the first policy period.
    due = time.monotonic_ns()
    while True:
        spin_until(executor, due, wait=wait)
        if report["fault"] and report["accepted"]:
            return _probe(plant, executor, report, sim, actor)
        started = time.monotonic_ns()
        due = started + round(1e9 / 60)
        stamp = sim.get_clock().now().nanoseconds
        row = dict(**plant.sample(), stamp_ns=stamp, start_ns=started)
        report["steps"].append(row)
        pose = np.array(row["world_tool"])
        pose[:3] -= plant.origin
        k = goal.progress.goals_reached
        distance = keypoint_distance(pose, goal.goals[k])
        row.update(tool=pose.tolist(), goal_index=k + 1, distance_m=distance)
        # The ROS goal node owns the ordered count. A last-tick hit extends
        # the timer. On failure deliver the final pose without a new decision.
        reason = None
        if pose[2] < 0.1:
            reason = "fall"
        elif row.get("hand_far"):
            reason = "hand_far"
        elif periods >= plant.max_periods and not SIMULATION.accepts(distance):
            reason = "timeout"
        if reason:
            sim.tool.publish(pose_array(stamp, [pose]))
            spin_until(executor, time.monotonic_ns() + 10_000_000)
            if not report["goals"] or report["goals"][-1]["stamp_ns"] != stamp:
                return "missing_terminal_pose"
            return reason
        sim.publish_step(stamp, row["q"], row["qd"], row["world_tool"], plant.origin)
        wait.timeout = 0.001
        while time.monotonic_ns() - started <= 100_000_000:
            executor.spin_once(timeout_sec=wait)
            if report["faults"]:
                return "interlock"
            if actor.finished and sim.finished:
                return "completed"
            command = sim.take_target()
            if command is not None:
                break
        else:
            return "timeout_waiting_for_target"
        periods = 1 if goal.progress.goals_reached > k else periods + 1
        source, target = command
        if source != stamp:
            raise RuntimeError("Target belongs to another frame")
        applied, readback = plant.apply(target)
        row.update(applied_ns=applied, target=readback)
        np.testing.assert_allclose(readback, target, rtol=0, atol=1e-6)


def _probe(plant, executor, report, sim, actor):
    """Pause physics on a missing target. Continue the two independent ROS watchdogs."""
    fault = report["fault"]
    initial = len(report["accepted"])
    count = 7 if fault in ("feedback_drop", "target_drop") else 1
    for index in range(count + 1):
        recovery = index == count
        start = time.monotonic_ns()
        stamp = sim.get_clock().now().nanoseconds
        row = dict(**plant.sample(), start_ns=start, stamp_ns=stamp, recovery=recovery)
        report["steps"].append(row)
        if recovery:
            report["probe"] = dict(commands_during_fault=len(report["accepted"]) - initial,
                                   recovery_stamp_ns=stamp, inhibited=sim.inhibited)
            sim.publish_step(stamp, row["q"], row["qd"], row["world_tool"], plant.origin)
        elif fault == "feedback_drop":
            tool = np.array(row["world_tool"])
            tool[:3] -= plant.origin
            sim.tool.publish(pose_array(stamp, [tool]))
            report["drops"].append(dict(stream="feedback", stamp_ns=stamp))
        else:
            if fault == "target_drop":
                actor.faults[stamp] = None
            elif fault == "limit":
                actor.faults[stamp] = {"position": [9.0] * 27}
            if fault == "stale":
                stamp -= 200_000_000
                row["stamp_ns"] = stamp
            tool = None if fault == "lost" else row["world_tool"]
            sim.publish_step(stamp, row["q"], row["qd"], tool, plant.origin)
        spin_until(executor, start + 20_000_000)
        command = sim.take_target()
        if command is not None:
            if not recovery or command[0] != stamp:
                raise RuntimeError("Unexpected fresh target during fault")
            row["applied_ns"], row["target"] = plant.apply(command[1])
    return "fault_probe"


def _summary(report, progress):
    applied = [step for step in report["steps"] if "applied_ns" in step]
    n = len(applied)
    latency = [(row["applied_ns"] - row["start_ns"]) / 1e6 for row in applied]
    duration = (report["end_ns"] - report["steps"][0]["start_ns"]) / 1e9
    return dict(
        goals_reached=progress.goals_reached, total_goals=progress.total_goals,
        progress_pct=progress.progress_pct, threshold_m=SIMULATION.threshold_m,
        commands=n, physics_steps=2 * n, sim_seconds=n / 60, wall_seconds=duration,
        effective_hz=n / duration,
        latency_ms=dict(p50=float(np.median(latency)), p95=float(np.percentile(latency, 95)),
                        maximum=max(latency)) if n else None,
    )

def _write(path, record):
    with path.open("x") as file:
        json.dump(record, file, allow_nan=False)
        file.write("\n")


def launch(selection, output):
    import gymnasium as gym
    from isaaclab.app import launch_simulation

    from .isaac import IsaacPlant, scene_config

    check_evaluation_output(output, capture_video=False)
    output.mkdir(parents=True)
    selection.record["run"] = run_metadata(output, [
        "scripts/ros2_offline.sh", "deployment/ros2/isaac.py", "deployment/ros2/sim2sim.py",
        "deployment/ros2/nodes.py", "deployment/ros2/isolation.py", "deployment/ros2/replay.py",
        "deployment/wuji_sapg.py", "simtoolreal_shared/policy_inputs.py", "simtoolreal_shared/robot_profile.py",
        "simtoolreal_shared/joint_control.py", "simtoolreal_shared/task_progress.py",
        "dextoolbench/eval_inputs.py", "dextoolbench/eval_isaacsim.py",
    ])
    _write(output / "selection.json", selection.record)
    cfg = scene_config(selection.inputs)
    options = dict(headless=True, visualizer=[], physics="isaacsim_physx")
    with launch_simulation(cfg, options), gym.make("Isaacsimenvs-SimToolReal-M6S-Direct-v0", cfg=cfg) as env:
        for scenario in ("task", "switch", *FAULTS):
            plant = IsaacPlant(env, selection)
            goals = selection.inputs.goals
            if scenario == "switch":
                # Controlled arrivals from free fall, never counted on the B task.
                first = selection.inputs.start_pose.copy()
                second = first.copy()
                second[2] -= 0.020
                goals = [first, second]
            report = run_episode(plant, selection.policy, goals,
                                 fault=scenario if scenario in FAULTS else None)
            report.update(reset=plant.reset, scope="sim2sim", scenario=scenario,
                          diagnostic_only=selection.record["diagnostic_only"] or scenario != "task")
            _write(output / (scenario + ".json"), report)
            print(scenario, report["termination"], report["summary"], report["faults"][:3])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task", required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--frozen-policy", type=Path)
    sources.add_argument("--diagnostic", action="store_true")
    for key in ("config", "checkpoint", "m6s-usd", "dataset"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args())
    check = args.pop("check_inputs")
    output = args.pop("output")
    if not check and output is None:
        parser.error("--output is required for deployment")
    # Check the private network before importing Kit. No ROS nodes here.
    with offline_session() as session:
        isolation = session.isolation
    selection = select_task(**args)
    selection.record["isolation"] = isolation
    if check:
        print(json.dumps(selection.record, allow_nan=False))
        return
    launch(selection, output)


if __name__ == "__main__":
    main()
