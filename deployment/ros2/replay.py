"""Replay time-stamped M6S/Wuji samples through the four offline ROS 2 nodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from functools import partial
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from rclpy.executors import SingleThreadedExecutor, TimeoutException, TimeoutObject
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState

from dextoolbench.data_paths import check_report_output
from dextoolbench.mesh_geometry import is_rigid_transform

from .isolation import offline_session, verify_graph
from .nodes import (
    GoalNode,
    PerceptionNode,
    PolicyNode,
    RobotNode,
    WujiPolicy,
    check_goals,
    header,
    new_report,
    pose_array,
    source_stamp_ns,
    stamp_ns,
)


class ReplayPerception(PerceptionNode):
    """Publish corrupt test packets unchanged to exercise both independent receivers."""

    def publish_sample(self, stamp, poses, frame="task"):
        msg = pose_array(stamp, poses, frame)
        try:
            self.check("tool", msg)
            self.remember("tool", msg)
        except ValueError as exc:
            self.reject("tool", str(exc), stamp)
        self.tool.publish(msg)


class ReplayGoal(GoalNode):
    """Drop or alter the outgoing goal while keeping its source tool packet intact."""

    def __init__(self, session, report, goals):
        super().__init__(session, report, goals)
        self.faults = {}

    def send_goal(self, stamp, poses):
        fault = self.faults.pop(stamp, {})
        if fault is None:
            self.report["drops"].append({"stream": "goal", "stamp_ns": stamp})
            return
        stamp += round(fault.get("offset_ms", 0) * 1e6)
        super().send_goal(stamp, fault.get("poses", poses))


class ReplayPolicy(PolicyNode):
    """Corrupt selected outgoing packets only when a replay requests a fault."""

    def __init__(self, session, report, policy, *, synchronized=False):
        super().__init__(session, report, policy, synchronized=synchronized)
        self.faults = {}

    def send_target(self, msg):
        stamp = stamp_ns(msg)
        if stamp in self.faults:
            fault = self.faults.pop(stamp)
            if fault is None:
                self.report["drops"].append({"stream": "target", "stamp_ns": stamp})
                return
            patch = dict(fault)
            base = source_stamp_ns(msg) + round(patch.pop("offset_ms", 0) * 1e6)
            msg.header = header(base, patch.pop("frame", "task"))
            if "name" in patch:
                msg.joint_names = patch.pop("name")
            fields = {"position": "positions", "velocity": "velocities", "effort": "effort"}
            for field, values in patch.items():
                if field not in fields:
                    raise ValueError(f"Unsupported target fault {field}")
                setattr(msg.points[0], fields[field], values)
        return super().send_target(msg)


def spin_until(executor, deadline_ns, *, wait=None):
    # Humble restarts its ready-callback iterator when the timeout argument
    # changes. Keep that argument stable so busy nodes cannot starve later
    # subscribers. Update the actual wait on each pass, as rclpy does.
    if wait is None:
        wait = TimeoutObject(0.0)
    while (remaining := deadline_ns - time.monotonic_ns()) > 0:
        wait.timeout = remaining / 1e9
        executor.spin_once(timeout_sec=wait)


def _dispatch_ready(executor):
    # In Humble a zero-timeout wait set yields only callbacks already ready
    # at the poll, then raises TimeoutException. Never wait for a response.
    while True:
        try:
            callback, _, _ = executor.wait_for_ready_callbacks(timeout_sec=0.0)
        except TimeoutException:
            return
        callback()
        if callback.exception() is not None:
            raise callback.exception()


def run_replay(recording, *, config, checkpoint, urdf, group_id):
    check_goals(recording["goals"])
    if not recording["samples"] or not 0 < recording["tail_ms"] < math.inf:
        raise ValueError("Expected a non-empty recording and a positive drain interval")
    previous = -1
    for sample in recording["samples"]:
        if "tracking" in sample:
            if "tool" in sample or "goal_fault" in sample:
                raise ValueError("Tracking and raw tool/goal fault packets are separate replay modes")
            if type(sample["tracking"]["source_offset_ns"]) is not int:
                raise ValueError("Expected an integer tracking source offset in ns")
        at_ms = sample["at_ms"]
        if not 0 <= at_ms < math.inf or round(at_ms * 1e6) <= previous:
            raise ValueError("Sample delivery times must be finite, nonnegative and strictly increasing")
        previous = round(at_ms * 1e6)
    policy = WujiPolicy(
        config=config, checkpoint=checkpoint, urdf=urdf, group_id=group_id, box_size_m=recording["box_size_m"]
    )
    if "T_W_R" in recording:
        matrix = np.asarray(recording["T_W_R"], dtype=float)
        if (
            not is_rigid_transform(matrix)
            or not np.allclose(matrix[:3, 3], policy.base_pose[:3], atol=1e-6, rtol=0)
            or not np.allclose(
                Rotation.from_matrix(matrix[:3, :3]).as_matrix(),
                Rotation.from_quat(policy.base_pose[3:]).as_matrix(),
                atol=1e-6,
                rtol=0,
            )
        ):
            raise ValueError("T_W_R on the camera release differs from the policy base pose")
    with offline_session() as session:
        report = new_report(session)
        report["policy"] = {
            "profile": policy.profile.name,
            "cpu_lstm": "native",
            "group_id": policy.player.group_id,
            "epoch": int(policy.player.epoch),
            "frame": int(policy.player.frame),
            "base_pose": policy.base_pose,
            "box_size_m": policy.box_size_m,
        }
        executor = SingleThreadedExecutor(context=session.context)
        spin = partial(spin_until, executor, wait=TimeoutObject(0.0))
        perception = ReplayPerception(session, report)
        goal_type = ReplayGoal if any("goal_fault" in row for row in recording["samples"]) else GoalNode
        actor_type = (
            ReplayPolicy if any("target_fault" in row for row in recording["samples"]) else PolicyNode
        )
        goal = goal_type(session, report, recording["goals"])
        actor = actor_type(session, report, policy)
        robot = RobotNode(session, report, policy.profile)
        nodes = (perception, goal, actor, robot)
        try:
            for node in nodes:
                executor.add_node(node)
            spin(time.monotonic_ns() + 50_000_000)
            report["graph"] = verify_graph(
                perception,
                {
                    "tool": ("geometry_msgs/msg/PoseArray", "perception", ("goal", "policy", "robot")),
                    "goal": ("geometry_msgs/msg/PoseArray", "goal", ("policy", "robot")),
                    "feedback": ("sensor_msgs/msg/JointState", "robot", ("policy", "robot")),
                    "target": ("trajectory_msgs/msg/JointTrajectory", "policy", ("robot",)),
                },
            )
            start = time.monotonic_ns()
            epoch = perception.get_clock().now().nanoseconds
            report.update(epoch_ns=epoch, start_monotonic_ns=start, dispatches=[])

            def record_dispatch(stream, stamp, due):
                report["dispatches"].append(
                    dict(stream=stream, stamp_ns=stamp, due_ns=due, published_ns=time.monotonic_ns())
                )

            for sample in recording["samples"]:
                delta = round(sample["at_ms"] * 1e6)
                if "tool" in sample or "tracking" in sample:
                    spin(start + delta)
                    _dispatch_ready(executor)
                if "tracking" in sample:
                    tracking = sample["tracking"]
                    pose = tracking["pose"] if tracking.get("loss") is None else None
                    stamp = epoch + tracking["source_offset_ns"]
                    perception.publish_tracking(stamp, pose)
                    record_dispatch("tool", stamp, start + delta)
                if "tool" in sample:
                    tool = dict(sample["tool"])
                    stamp = epoch + delta + round(tool.pop("offset_ms", 0) * 1e6)
                    if isinstance(goal, ReplayGoal) and "goal_fault" in sample:
                        goal.faults[stamp] = sample["goal_fault"]
                    perception.publish_sample(stamp, **tool)
                    record_dispatch("tool", stamp, start + delta)
                if "feedback" in sample:
                    # Use a constant phase relative to each sample, including
                    # feedback-only frames between consecutive camera samples.
                    due = start + delta + 2_000_000
                    spin(due)
                    _dispatch_ready(executor)
                    feedback = dict(sample["feedback"])
                    stamp = epoch + delta + round(feedback.pop("offset_ms", 0) * 1e6)
                    if isinstance(actor, ReplayPolicy) and "target_fault" in sample:
                        actor.faults[stamp] = sample["target_fault"]
                    robot.feedback.publish(
                        JointState(header=header(stamp, feedback.pop("frame", "task")), **feedback)
                    )
                    record_dispatch("feedback", stamp, due)
            spin(time.monotonic_ns() + round(recording["tail_ms"] * 1e6))
            report["end_monotonic_ns"] = time.monotonic_ns()
        finally:
            executor.shutdown()
            for node in nodes:
                node.destroy_node()
        return report


def replay_file(source, output, *, config, checkpoint, urdf, group_id):
    """Keep the exact source file and the selected policy identity alongside the event trace."""
    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    check_report_output(output)
    usd = Path(OmegaConf.load(config).env.assets.m6s_usd).resolve(strict=True)

    def describe(path):
        path = Path(path).resolve(strict=True)
        with path.open("rb") as file:
            return {"path": str(path), "sha256": hashlib.file_digest(file, "sha256").hexdigest()}

    inputs = {
        "recording": source,
        "config": config,
        "checkpoint": checkpoint,
        "urdf": urdf,
        "usd": usd,
        "model": usd.with_name("model.json"),
    }
    sources = {key: describe(path) for key, path in inputs.items()}
    report = run_replay(
        json.loads(source.read_text()), config=config, checkpoint=checkpoint, urdf=urdf, group_id=group_id
    )
    report["sources"] = sources
    with output.open("x") as file:
        json.dump(report, file, allow_nan=False, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "output", "config", "checkpoint", "urdf"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--group-id", type=int, required=True)
    replay_file(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
