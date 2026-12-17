"""ROS 2 Humble nodes for a single M6S/Wuji task in the task coordinate frame."""

from __future__ import annotations

import time
from functools import partial

import numpy as np
import torch
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import Point, Pose, PoseArray, Quaternion
from omegaconf import OmegaConf
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from deployment.wuji_sapg import WujiSapgPlayer
from simtoolreal_shared.joint_control import joint_targets
from simtoolreal_shared.policy_inputs import WujiPolicyInputs
from simtoolreal_shared.task_progress import SIMULATION, TaskProgress

NS = 1_000_000_000
MAX_AGE_NS = 100_000_000
MAX_FUTURE_NS = 3_000_000
MAX_SKEW_NS = 40_000_000


def new_report(session):
    return {
        "isolation": session.isolation,
        "namespace": session.namespace,
        "goals": [],
        "actions": [],
        "accepted": [],
        "faults": [],
        "receipts": [],
        "drops": [],
    }


def check_pose(pose):
    values = np.asarray(pose, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("non_finite")
    if abs(np.linalg.norm(values[3:]) - 1.0) > 1e-4:
        raise ValueError("quaternion")


def check_goals(goals):
    if len(goals) == 0:
        raise ValueError("Expected at least one task-frame goal")
    for pose in goals:
        check_pose(pose)


def header(stamp_ns, frame="task"):
    sec, nanosec = divmod(stamp_ns, NS)
    return Header(stamp=Time(sec=sec, nanosec=nanosec), frame_id=frame)


def source_stamp_ns(msg):
    return msg.header.stamp.sec * NS + msg.header.stamp.nanosec


def stamp_ns(msg):
    """Feedback time for one-point joint targets, sample time for other messages."""
    stamp = source_stamp_ns(msg)
    if isinstance(msg, JointTrajectory) and len(msg.points) == 1:
        delta = msg.points[0].time_from_start
        stamp += delta.sec * NS + delta.nanosec
    return stamp


def joint_target(tool_stamp, feedback_stamp, names, positions):
    """The trajectory starts at the paired tool/goal sample. Its point uses the feedback time."""
    sec, nanosec = divmod(feedback_stamp - tool_stamp, NS)
    point = JointTrajectoryPoint(positions=positions, time_from_start=Duration(sec=sec, nanosec=nanosec))
    return JointTrajectory(header=header(tool_stamp), joint_names=list(names), points=[point])


def pose_array(stamp, poses, frame="task"):
    def pose(x, y, z, qx, qy, qz, qw):
        return Pose(position=Point(x=x, y=y, z=z), orientation=Quaternion(x=qx, y=qy, z=qz, w=qw))

    return PoseArray(header=header(stamp, frame), poses=[pose(*map(float, p)) for p in poses])


def pose_values(msg):
    p, q = msg.poses[0].position, msg.poses[0].orientation
    return [p.x, p.y, p.z, q.x, q.y, q.z, q.w]


def joint_data(profile, msg):
    try:
        order = list(profile.sim_order(msg.name).to_policy)
    except ValueError as exc:
        raise ValueError("joint_names") from exc
    if len(msg.position) != len(order) or len(msg.velocity) != len(order) or msg.effort:
        raise ValueError("joint_shape")
    q, qd = np.array(msg.position)[order], np.array(msg.velocity)[order]
    if not np.isfinite(q).all() or not np.isfinite(qd).all():
        raise ValueError("non_finite")
    if np.any(q < profile.command_lower) or np.any(q > profile.command_upper):
        raise ValueError("joint_limit")
    if np.any(np.abs(qd) > profile.velocity):
        raise ValueError("velocity")
    return q, qd


class TaskNode(Node):
    def __init__(self, session, name, report):
        super().__init__(
            name,
            namespace=session.namespace,
            context=session.context,
            use_global_arguments=False,
            enable_rosout=False,
            start_parameter_services=False,
        )
        self.report = report
        self.watermark = {}
        self.active = {}
        steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(0.005, self.expire, clock=steady)

    def remember(self, stream, msg):
        received = time.monotonic_ns()
        self.active[stream] = (stamp_ns(msg), received)
        self.report["receipts"].append(
            {"node": self.get_name(), "stream": stream, "stamp_ns": stamp_ns(msg), "received_ns": received}
        )
        return received

    def expire(self):
        wall = self.get_clock().now().nanoseconds
        monotonic = time.monotonic_ns()
        for stream, (stamp, received) in list(self.active.items()):
            if wall < stamp - MAX_FUTURE_NS:
                self.reject(stream, "clock_rollback", stamp)
            elif max(wall - stamp, monotonic - received) > MAX_AGE_NS:
                self.reject(stream, "timeout", stamp)

    def disarm(self):
        """Subclasses invalidate all dependent state on any bad or expired stream."""

    def check(self, stream, msg):
        self.expire()
        stamp = stamp_ns(msg)
        now = self.get_clock().now().nanoseconds
        if msg.header.frame_id != "task":
            raise ValueError("frame")
        if stamp <= 0 or msg.header.stamp.nanosec >= NS:
            raise ValueError("invalid_stamp")
        if now - stamp > MAX_AGE_NS:
            raise ValueError("stale")
        if stamp - now > MAX_FUTURE_NS:
            raise ValueError("future")
        if stamp <= self.watermark.get(stream, 0):
            raise ValueError("out_of_order")
        self.watermark[stream] = stamp
        if stream in ("tool", "goal"):
            if not msg.poses:
                if stream == "tool":
                    raise ValueError("tracking_lost")
                return
            if len(msg.poses) != 1:
                raise ValueError("pose_count")
            check_pose(pose_values(msg))

    def reject(self, stream, reason, stamp):
        self.active.pop(stream, None)
        self.disarm()
        self.report["faults"].append(
            {
                "node": self.get_name(),
                "stream": stream,
                "reason": reason,
                "stamp_ns": stamp,
                "received_ns": time.monotonic_ns(),
            }
        )


class PerceptionNode(TaskNode):
    """One task-frame pose per tool sample. An empty array means lost tracking."""

    def __init__(self, session, report):
        super().__init__(session, "perception", report)
        self.tool = self.create_publisher(PoseArray, "tool", 10)

    def publish_tracking(self, stamp, pose):
        """Pass xyz+xyzw in task coordinates, or None if the camera lost the tool."""
        try:
            if pose is not None:
                check_pose(pose)
            msg = pose_array(stamp, [] if pose is None else [pose])
            self.check("tool", msg)
        except (TypeError, ValueError) as exc:
            self.reject("tool", str(exc), stamp)
            msg = pose_array(stamp, [])
        else:
            self.remember("tool", msg)
        self.tool.publish(msg)


class GoalNode(TaskNode):
    """Update on each tracked sample. Repeat its timestamp for unambiguous pairing."""

    def __init__(self, session, report, goals, rule=SIMULATION):
        check_goals(goals)
        super().__init__(session, "goal", report)
        self.goals = goals
        self.progress = TaskProgress(goals, rule)
        self.goal = self.create_publisher(PoseArray, "goal", 10)
        self.create_subscription(PoseArray, "tool", self.observe, 10)

    def observe(self, msg):
        try:
            self.check("tool", msg)
            self.remember("tool", msg)
        except ValueError as exc:
            return self.reject("tool", str(exc), stamp_ns(msg))
        self.progress.observe(pose_values(msg))
        reached = self.progress.goals_reached
        next_goal = self.goals[reached] if reached < len(self.goals) else None
        self.report["goals"].append({"stamp_ns": stamp_ns(msg), "reached": reached, "pose": next_goal})
        self.send_goal(stamp_ns(msg), [] if next_goal is None else [next_goal])

    def send_goal(self, stamp, poses):
        self.goal.publish(pose_array(stamp, poses))


class WujiPolicy:
    """Load a selected run, including its task-from-base transform and action settings."""

    def __init__(self, *, config, checkpoint, urdf, group_id, box_size_m):
        env = OmegaConf.load(config).env
        base = list(env.assets.m6s_base_pos) + list(env.assets.m6s_base_quat_xyzw)
        check_pose(base)
        box = np.asarray(box_size_m, dtype=float)
        if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
            raise ValueError("Expected three positive full grasp-box lengths in metres")
        self.base_pose = base
        self.inputs = WujiPolicyInputs(env.assets.m6s_usd, urdf, base_pose=base)
        self.profile = self.inputs.profile
        self.player = WujiSapgPlayer(config, checkpoint, profile=self.profile, group_id=group_id)
        self.box_size_m = box_size_m
        self.control = partial(
            joint_targets,
            lower=torch.tensor(self.profile.lower),
            upper=torch.tensor(self.profile.upper),
            arm_count=len(self.profile.arm_names),
            dt=env.sim.dt * env.decimation,
            dof_speed_scale=env.action.dof_speed_scale,
            arm_moving_average=env.action.arm_moving_average,
            hand_moving_average=env.action.hand_moving_average,
        )
        self.reset()
        # Load CPU kernels and FK caches before starting a timed recording.
        # The warm-up never emits a packet and must leave no recurrent state.
        zero = np.zeros(len(self.profile.joint_names))
        identity = [0.0] * 6 + [1.0]
        self.step(zero, zero, identity, identity)
        self.reset()

    def reset(self):
        self.player.reset()
        self.previous = None

    def step(self, q, qd, tool, goal, *, stamp=None, last_sent=None):
        previous = q if self.previous is None else self.previous
        obs = self.inputs.actor(
            q=q, qd=qd, previous=previous, object_pose=tool, goal_pose=goal, box_size_m=self.box_size_m
        )
        # In this single-threaded deployment process the native CPU LSTM
        # takes less time for one sample. Restore the caller's backend flag.
        with torch.backends.mkldnn.flags(enabled=False, allow_tf32=None):
            action = self.player.get_normalized_action(torch.from_numpy(obs[None]))
        requested = self.control(action, torch.as_tensor(previous[None], dtype=action.dtype))[0].numpy()
        speed = np.asarray(self.profile.velocity)
        step = speed / 60
        intervals = {
            "joint_limit": (self.profile.command_lower, self.profile.command_upper),
            "target_step": (previous - step, previous + step),
        }
        limited_ns = time.monotonic_ns()
        if last_sent is not None:
            position, source, sent = last_sent
            # On reacquisition the Actor starts at the new measurement,
            # but the previous command still constrains the next step.
            intervals["target_step"] = (
                np.maximum(previous, position) - step, np.minimum(previous, position) + step
            )
            # Sender timing is a local bound. The receiver independently uses
            # the actual arrival interval, which can be shorter under jitter.
            elapsed = min(stamp - source, limited_ns - sent)
            delta = speed * (elapsed / NS)
            intervals["target_rate"] = position - delta, position + delta
        low = np.maximum.reduce([bounds[0] for bounds in intervals.values()])
        high = np.minimum.reduce([bounds[1] for bounds in intervals.values()])
        target = np.clip(requested, low, high).astype(np.float32)
        # PhysX and the next Actor observation must see the exact ROS command.
        # If nearest float32 falls outside the interval, round inwards.
        target = np.where(target < low, np.nextafter(target, np.float32(np.inf)), target)
        target = np.where(target > high, np.nextafter(target, np.float32(-np.inf)), target)
        infeasible = np.flatnonzero((target < low) | (target > high))
        limits = {
            self.profile.joint_names[i]: [
                reason for reason, (lo, hi) in intervals.items() if not lo[i] <= requested[i] <= hi[i]
            ]
            for i in np.flatnonzero(target != requested)
        }
        if not infeasible.size:
            self.previous = target
        bounded = None if infeasible.size else target.tolist()
        return bounded, {
            "observation": obs.tolist(), "action": action[0].tolist(),
            "requested": requested.tolist(), "bounded": bounded, "limits": limits,
            "infeasible": [self.profile.joint_names[i] for i in infeasible], "limited_ns": limited_ns,
        }


class InputNode(TaskNode):
    """Validate each stream independently in the policy and the command receiver."""

    def __init__(self, session, name, report, profile, *, synchronized=False):
        super().__init__(session, name, report)
        self.synchronized = synchronized
        self.profile = profile
        self.latest = {}
        self.ready = False
        self.finished = False
        for topic in ("tool", "goal", "feedback"):
            msg_type = JointState if topic == "feedback" else PoseArray
            self.create_subscription(msg_type, topic, lambda msg, key=topic: self.receive(key, msg), 10)

    def disarm(self):
        self.latest.clear()
        self.active.clear()
        self.ready = False

    def receive(self, key, msg):
        if self.finished:
            return
        try:
            self.check(key, msg)
            if key == "feedback":
                q, qd = joint_data(self.profile, msg)
                if key in self.active:
                    interval = (stamp_ns(msg) - self.active[key][0]) / NS
                    if np.any(
                        np.abs(q - self.feedback_data[0]) > np.asarray(self.profile.velocity) * interval
                    ):
                        raise ValueError("feedback_rate")
                self.feedback_data = q, qd
        except ValueError as exc:
            return self.reject(key, str(exc), stamp_ns(msg))
        self.remember(key, msg)
        self.latest[key] = msg
        self.ready = False
        if len(self.latest) != 3:
            return
        tool, goal, state = (self.latest[k] for k in ("tool", "goal", "feedback"))
        if stamp_ns(tool) != stamp_ns(goal):
            return
        if not goal.poses:
            self.finished = True
            return self.disarm()
        skew = stamp_ns(state) - stamp_ns(tool)
        if skew < 0 or (self.synchronized and skew != 0):
            return  # Still waiting for feedback at or after the tracked pose.
        if skew > MAX_SKEW_NS:
            return self.reject("tool", "skew", stamp_ns(tool))
        self.ready = True
        self.on_frame(tool, goal, state, key)

    def on_frame(self, tool, goal, state, trigger):
        """A coherent set of three samples is available."""


class PolicyNode(InputNode):
    """One inference per joint-state sample with a matching tool and current goal."""

    def __init__(self, session, report, policy, *, synchronized=False):
        super().__init__(session, "policy", report, policy.profile, synchronized=synchronized)
        self.policy = policy
        self.last_state = None
        self.last_sent = None
        self.target = self.create_publisher(JointTrajectory, "target", 10)

    def disarm(self):
        super().disarm()
        self.policy.reset()

    def on_frame(self, tool, goal, state, trigger):
        # A delayed camera/goal pair must not start inference using an older
        # feedback sample. Sim2Sim's same-stamp callbacks may arrive in any order.
        # The robot independently assembles its current inputs in DDS arrival order.
        if not self.synchronized and trigger != "feedback":
            return
        stamp = stamp_ns(state)
        if stamp == self.last_state:
            return
        previous = self.policy.previous
        target, action = self.policy.step(
            *self.feedback_data, pose_values(tool), pose_values(goal), stamp=stamp, last_sent=self.last_sent
        )
        self.expire()
        if not self.ready:
            return
        self.last_state = stamp
        if target is None:
            self.report["actions"].append(dict(stamp_ns=stamp, tool_ns=stamp_ns(tool), sent_ns=None, **action))
            return self.reject("target", "no_feasible_target", stamp)
        sent = self.send_target(joint_target(stamp_ns(tool), stamp, self.profile.joint_names, target))
        if sent is not None:
            self.last_sent = np.asarray(target), stamp, sent
        else:
            self.policy.previous = previous  # A simulated pre-publication drop.
        self.report["actions"].append(dict(stamp_ns=stamp, tool_ns=stamp_ns(tool), sent_ns=sent, **action))

    def send_target(self, msg):
        self.target.publish(msg)
        return time.monotonic_ns()


class RobotNode(InputNode):
    """Replay joint feedback. Record converted commands in memory only."""

    def __init__(self, session, report, profile, *, simulation=False):
        super().__init__(
            session, "simulation" if simulation else "robot", report, profile, synchronized=simulation
        )
        self.feedback = self.create_publisher(JointState, "feedback", 10)
        self.inhibited = False
        self.last_accepted = None
        self.reacquiring = True
        self.create_subscription(JointTrajectory, "target", self.receive_target, 10)

    def disarm(self):
        super().disarm()
        # Loss of input invalidates readiness, never the command history.
        self.reacquiring = True

    def on_frame(self, tool, goal, state, trigger):
        # A missing first target must time out even while feedback is healthy.
        if not self.inhibited:
            self.active.setdefault("target", (stamp_ns(state), time.monotonic_ns()))

    def reject(self, stream, reason, stamp):
        if stream == "target":
            self.inhibited = True
        super().reject(stream, reason, stamp)

    def receive_target(self, msg):
        self.expire()
        if self.inhibited:
            return self.reject("target", "inhibited", stamp_ns(msg))
        try:
            self.check("target", msg)
            if not self.ready:
                raise ValueError("no_current_inputs")
            if len(msg.points) != 1:
                raise ValueError("joint_shape")
            point = msg.points[0]
            if point.time_from_start.sec != 0 or point.time_from_start.nanosec > MAX_SKEW_NS:
                raise ValueError("invalid_stamp")
            if stamp_ns(msg) != self.active["feedback"][0]:
                raise ValueError("feedback_stamp")
            if source_stamp_ns(msg) != self.active["tool"][0] or source_stamp_ns(msg) != self.active["goal"][0]:
                raise ValueError("tool_goal_stamp")
            if tuple(msg.joint_names) != self.profile.joint_names:
                raise ValueError("joint_names")
            if (len(point.positions) != len(msg.joint_names) or point.velocities
                    or point.accelerations or point.effort):
                raise ValueError("joint_shape")
            q = np.asarray(point.positions)
            if not np.isfinite(q).all():
                raise ValueError("non_finite")
            if np.any(q < self.profile.command_lower) or np.any(q > self.profile.command_upper):
                raise ValueError("joint_limit")
            # Offline envelopes use the URDF speeds, the policy period and the
            # freshness interval. These are not site-approved driver settings.
            measured = self.feedback_data[0]
            speed = np.asarray(self.profile.velocity)
            if self.reacquiring and np.any(np.abs(q - measured) > speed / 60):
                raise ValueError("target_step")
            if self.last_accepted is not None:
                previous, source, received = self.last_accepted
                step = np.abs(q - previous)
                if np.any(step > speed / 60):
                    raise ValueError("target_step")
                interval = min(stamp_ns(msg) - source, time.monotonic_ns() - received)
                if np.any(step > speed * (interval / NS)):
                    raise ValueError("target_rate")
            if np.any(np.abs(q - measured) > speed * (MAX_AGE_NS / NS)):
                raise ValueError("following_error")
            arm, hand = self.profile.to_device(q)
        except ValueError as exc:
            return self.reject("target", str(exc), stamp_ns(msg))
        received = self.remember("target", msg)
        self.last_accepted = (q.copy(), stamp_ns(msg), received)
        self.reacquiring = False
        self.report["accepted"].append(
            {
                "stamp_ns": stamp_ns(msg),
                "received_ns": received,
                "tool_ns": source_stamp_ns(msg),
                "name": list(msg.joint_names),
                "position": list(point.positions),
                "arm_deg": list(map(list, arm)),
                "hand_rad": list(map(list, hand)),
            }
        )
        self.on_target(stamp_ns(msg), q)

    def on_target(self, stamp, q):
        """Offline control records the conversion only."""


class SimulationNode(RobotNode):
    """Simulation side of the same interfaces, with one-shot absolute targets."""

    def __init__(self, session, report, profile, sim_names):
        super().__init__(session, report, profile, simulation=True)
        self.sim_names = list(sim_names)
        self.order = profile.sim_order(self.sim_names)
        self.report["feedback_roundoff"] = []
        # Only the nearest float32 representation of a URDF stop and up to
        # two outward neighbours are eligible. Never cross a tighter SDK limit.
        self.stop_values = {}
        for i, axis in enumerate(self.order.to_sim):
            for limits, commands, direction in (
                (profile.lower, profile.command_lower, -1),
                (profile.upper, profile.command_upper, 1),
            ):
                stop = limits[axis]
                if stop != commands[axis]:
                    continue
                raw = np.float32(stop)
                for _ in range(3):
                    if 0 < direction * (float(raw) - stop) <= 3e-7:
                        self.stop_values[i, float(raw)] = stop
                    raw = np.nextafter(raw, np.float32(direction * np.inf))
        self.tool = self.create_publisher(PoseArray, "tool", 10)
        self.pending = None

    def publish_step(self, stamp, q, qd, world_tool, env_origin):
        """Provide raw simulation order, radians, metres and world xyz+xyzw."""
        self.pending = None
        poses = []
        if world_tool is not None:
            pose = np.asarray(world_tool, dtype=float).copy()
            pose[:3] -= env_origin
            poses.append(pose)
        self.tool.publish(pose_array(stamp, poses))
        positions = list(map(float, q))
        for i, raw in enumerate(positions):
            if (i, raw) in self.stop_values:
                positions[i] = self.stop_values[i, raw]
                self.report["feedback_roundoff"].append(
                    dict(stamp_ns=stamp, name=self.sim_names[i], raw=raw, published=positions[i])
                )
        self.feedback.publish(
            JointState(
                header=header(stamp),
                name=self.sim_names,
                position=positions,
                velocity=list(map(float, qd)),
            )
        )

    def on_target(self, stamp, q):
        self.pending = stamp, q[list(self.order.to_sim)].tolist()

    def disarm(self):
        super().disarm()
        self.pending = None

    def take_target(self):
        """Consume at most once. A stalled executor must also respect expiry."""
        self.expire()
        target, self.pending = self.pending, None
        return target if self.ready and not self.inhibited else None
