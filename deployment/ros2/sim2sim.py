"""Isolated M6S/Wuji Sim2Sim deployment. No hardware transport or task scoring."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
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


def select_task(
    *,
    task: str,
    urdf: Path,
    frozen_policy=None,
    diagnostic=False,
    config=None,
    checkpoint=None,
    m6s_usd=None,
    dataset=None,
):
    """Bind a reviewed policy, or a marked single-checkpoint diagnostic, to one B task."""
    if not diagnostic and not frozen_policy:
        raise ValueError("Supply a frozen policy or request a diagnostic explicitly")
    paths = {"config": config, "checkpoint": checkpoint, "m6s_usd": m6s_usd, "dataset": dataset}
    if frozen_policy:
        if diagnostic or any(paths.values()):
            raise ValueError("Cannot override a frozen policy")
        frozen = read_frozen_policy(frozen_policy)
        paths = {k: Path(frozen["inputs"][k]["path"]) for k in paths}
    elif not all(paths.values()):
        raise ValueError("Diagnostic needs config, checkpoint, m6s_usd and dataset")
    inputs = resolve_inputs(
        task,
        platform="m6s-wuji",
        config_path=paths["config"],
        checkpoint_path=paths["checkpoint"],
        m6s_usd=paths["m6s_usd"],
        dataset=paths["dataset"],
    )
    config_env = OmegaConf.load(inputs.config.path).env
    if not math.isclose(config_env.sim.dt, 1 / 120) or config_env.decimation != 2:
        raise ValueError("Deployment requires the 120 Hz simulation and 60 Hz policy timebase")
    if Path(config_env.assets.m6s_usd).resolve(strict=True) != Path(inputs.m6s_usd.path):
        raise ValueError("Deployment FK and PhysX require the same selected robot")
    policy = WujiPolicy(
        config=inputs.config.path,
        checkpoint=inputs.checkpoint.path,
        urdf=urdf,
        group_id=0,
        box_size_m=inputs.grasp_box.json_object()["size_m"],
    )
    player = policy.player
    if not player.has_optimizer_updates or not player.lineage or player.epoch <= 0:
        raise ValueError("Expected a trained M6S SAPG archive")
    identity = {
        "epoch": player.epoch,
        "frame": player.frame,
        "group_id": player.group_id,
        "lineage": player.lineage,
        "actions": player.num_actions,
        "actor": player.num_observations,
        "critic": player.num_states,
    }
    manifest = inputs.manifest()
    record = {
        "scope": "sim2sim",
        "runtime": {
            "python": sys.version.split()[0],
            "isaacsim": version("isaacsim"),
            "torch": version("torch"),
        },
        "diagnostic_only": diagnostic,
        "inputs": manifest,
        "policy": identity,
        "physics_hz": 120,
        "control_hz": 60,
        "urdf": asdict(InputFile.read(urdf)),
        "base_pose": policy.base_pose,
        "goals": inputs.goals,
    }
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
    "target": ("trajectory_msgs/msg/JointTrajectory", "policy", ("simulation",)),
}


FAULTS = ("lost", "stale", "limit", "feedback_drop", "target_drop")


def _process_check():
    """Inspect this process only. Never open a camera, a serial port or a hand SDK."""
    sdk_names = {"tianji_control", "ccs_m6_40", "wuji_sdk", "wujihand_driver", "pyzed"}
    loaded = sdk_names & {name.partition(".")[0] for name in tuple(sys.modules)}
    files = []
    for descriptor in Path("/proc/self/fd").iterdir():
        try:
            name = os.readlink(descriptor)
        except FileNotFoundError:
            continue  # A Kit worker closed its own descriptor.
        if name.startswith(("/dev/ttyUSB", "/dev/ttyACM", "/dev/hidraw", "/dev/video", "/dev/bus/usb/")):
            files.append(name)
    if files or loaded:
        raise RuntimeError(f"Unexpected device interface in simulation: {files}, {loaded}")
    return {"at_ns": time.monotonic_ns(), "sdk_modules": sorted(loaded), "device_files": files}


def run_episode(plant, policy, goals, *, fault=None):
    """One private Humble graph and recurrent state per deployment episode."""
    if fault is not None and fault not in FAULTS:
        raise ValueError("Unknown fault injection")
    policy.profile.sim_order(plant.joint_names)
    policy.reset()
    with offline_session() as session, ExitStack() as cleanup:
        report = new_report(session)
        report.update(steps=[], fault=fault, sequence=goals, sim_names=plant.joint_names, origin=plant.origin)
        goal = GoalNode(session, report, goals)
        cleanup.callback(goal.destroy_node)
        sim = SimulationNode(session, report, policy.profile, plant.joint_names)
        cleanup.callback(sim.destroy_node)
        policy_type = ReplayPolicy if fault in ("limit", "target_drop") else PolicyNode
        actor = policy_type(session, report, policy, synchronized=True)
        cleanup.callback(actor.destroy_node)
        executor = SingleThreadedExecutor(context=session.context)
        cleanup.callback(executor.shutdown)
        for node in (goal, sim, actor):
            executor.add_node(node)
        spin_until(executor, time.monotonic_ns() + 50_000_000)
        report["graph"] = verify_graph(sim, ENDPOINTS)
        report["process_checks"] = [_process_check()]
        report["termination"] = _drive(plant, executor, report, goal, sim, actor)
        report["end_ns"] = time.monotonic_ns()
        report["final_graph"] = verify_graph(sim, ENDPOINTS)
        report["process_checks"].append(_process_check())
        report["summary"] = _summary(report, goal.progress)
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
        if row["physics_step"] != 2 * len(report["accepted"]):
            return "physics_clock"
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
        if not _apply(plant, row, target):
            return "drive_target_mismatch"


def _apply(plant, row, target):
    applied, readback = plant.apply(target)
    row.update(applied_ns=applied, target=readback)
    return np.shape(readback) == (27,) and np.allclose(readback, target, rtol=0, atol=1e-6)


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
            report["probe"] = {
                "commands_during_fault": len(report["accepted"]) - initial,
                "recovery_stamp_ns": stamp,
                "inhibited": sim.inhibited,
            }
            sim.publish_step(stamp, row["q"], row["qd"], row["world_tool"], plant.origin)
        elif fault == "feedback_drop":
            tool = np.array(row["world_tool"])
            tool[:3] -= plant.origin
            sim.tool.publish(pose_array(stamp, [tool]))
            report["drops"].append({"stream": "feedback", "stamp_ns": stamp})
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
            if not _apply(plant, row, command[1]):
                return "drive_target_mismatch"
    return "fault_probe"


def _summary(report, progress):
    def frequency(timestamps):
        if len(timestamps) < 2:
            return None
        return (len(timestamps) - 1) * 1e9 / (timestamps[-1] - timestamps[0])

    def distribution(values):
        if not values:
            return None
        return {
            "p50": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "maximum": max(values),
        }

    applied = [step for step in report["steps"] if "applied_ns" in step]
    n = len(applied)
    received = {row["stamp_ns"]: row["received_ns"] for row in report["accepted"]}
    latency = [(row["applied_ns"] - row["start_ns"]) / 1e6 for row in applied]
    receive = [(received[row["stamp_ns"]] - row["start_ns"]) / 1e6 for row in applied]
    duration = (report["end_ns"] - report["steps"][0]["start_ns"]) / 1e9
    last = report["steps"][-1]
    physics_steps = last["physics_step"] + (2 if "applied_ns" in last else 0)
    status = {
        "completed": "completed",
        "fall": "failed",
        "hand_far": "failed",
        "timeout": "failed",
        "fault_probe": "probe",
    }.get(report["termination"], "aborted")
    return {
        "status": status,
        "goals_reached": progress.goals_reached,
        "total_goals": progress.total_goals,
        "progress_pct": progress.progress_pct,
        "threshold_m": SIMULATION.threshold_m,
        "physics_hz": 120,
        "control_hz": 60,
        "commands": n,
        "physics_steps": physics_steps,
        "sim_seconds": physics_steps / 120,
        "wall_seconds": duration,
        "effective_hz": n / duration,
        "source_hz": frequency([step["start_ns"] for step in report["steps"]]),
        "accepted_hz": frequency(list(received.values())),
        "applied_hz": frequency([step["applied_ns"] for step in applied]),
        "receive_latency_ms": distribution(receive),
        "latency_ms": distribution(latency),
        "over_one_period": sum(value > 1000 / 60 for value in latency),
    }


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
    selection.record["run"] = run_metadata(
        output,
        [
            "scripts/isaac3.sh",
            "scripts/ros2_offline.sh",
            "deployment/ros2/isaac.py",
            "deployment/ros2/sim2sim.py",
            "deployment/ros2/nodes.py",
            "deployment/ros2/isolation.py",
            "deployment/ros2/replay.py",
            "deployment/wuji_sapg.py",
            "simtoolreal_shared/policy_inputs.py",
            "simtoolreal_shared/robot_profile.py",
            "simtoolreal_shared/joint_control.py",
            "simtoolreal_shared/task_progress.py",
            "dextoolbench/eval_inputs.py",
            "dextoolbench/eval_isaacsim.py",
            "dextoolbench/figure7.py",
            "isaacsimenvs/cfg/task/SimToolRealM6S.yaml",
            "isaacsimenvs/tasks/simtoolreal/simtoolreal_env.py",
            "isaacsimenvs/tasks/simtoolreal/simtoolreal_env_cfg.py",
            "isaacsimenvs/tasks/simtoolreal/m6s/observation.py",
            "isaacsimenvs/tasks/simtoolreal/utils/scene_utils.py",
            "isaacsimenvs/tasks/simtoolreal/utils/reset_utils.py",
            "rl_games/rl_games/algos_torch/network_builder.py",
        ],
    )
    selection.record["run"]["run_id"] = output.resolve().name
    _write(output / "selection.json", selection.record)
    source = asdict(InputFile.read(output / "selection.json"))
    cfg = scene_config(selection.inputs)
    options = {"headless": True, "visualizer": []}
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
            report = run_episode(
                plant, selection.policy, goals, fault=scenario if scenario in FAULTS else None
            )
            report.update(
                reset=plant.reset,
                physx=plant.physx,
                scope="sim2sim",
                selection=source,
                trial=1,
                scenario=scenario,
                diagnostic_only=selection.record["diagnostic_only"] or scenario != "task",
            )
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
    root = Path(os.environ.get("ISAACSIM_ASSET_ROOT", ""))
    if not root.is_absolute():
        parser.error("Use --sim2sim in scripts/ros2_offline.sh to select a local Isaac Sim asset root")
    ground = root / "Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1"
    selection.record["local_ground"] = [
        asdict(InputFile.read(ground / name))
        for name in (
            "default_ground_plane.usda",
            "Materials/Textures/default_ground_plane_albedo.png",
            "Materials/Textures/default_ground_plane_roughness.png",
        )
    ]
    if check:
        print(json.dumps(selection.record, allow_nan=False))
        return
    launch(selection, output)


if __name__ == "__main__":
    main()
