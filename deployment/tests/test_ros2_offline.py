"""Public ROS 2 deployment checks. Run inside scripts/ros2_offline.sh only."""

import math
import os
import socket
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(os.getenv("STR_OFFLINE_PARENT"), "use scripts/ros2_offline.sh")
class TestOfflineReplay(unittest.TestCase):
    def test_humble_can_start_only_in_a_fresh_local_domain(self):
        from deployment.ros2.isolation import offline_session

        with offline_session() as session:
            self.assertTrue(session.context.ok())
            self.assertEqual(socket.if_nameindex(), [(1, "lo")])
            self.assertEqual(session.context.get_domain_id(), session.isolation["domain"])
            self.assertEqual(session.isolation["rmw"], "rmw_fastrtps_cpp")
            self.assertEqual(session.isolation["distro"], "humble")
            self.assertIn("/isaacsim.ros2.core/humble/", session.isolation["rclpy"])
            self.assertTrue(session.isolation["localhost_only"])
            self.assertEqual(session.isolation["routes"], [])
            self.assertRegex(session.namespace, r"^/simtoolreal_offline_[a-f0-9]{16}$")
            for key in ("net", "ipc", "mnt", "shm"):
                self.assertNotEqual(session.isolation["parent"][key], session.isolation["current"][key])
        self.assertFalse(session.context.ok())


# The task frame has a non-identity base transform. These points are on a
# synthetic path with a 90 degree rotation about Z.
A = [0.08, 0.02, 0.6, 0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]
B = [0.16, *A[1:]]


@unittest.skipUnless(
    os.getenv("STR_OFFLINE_PARENT") and os.getenv("M6S_USD") and os.getenv("M6S_URDF"),
    "use scripts/ros2_offline.sh and set M6S_USD and M6S_URDF",
)
class TestDeployment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from deployment.tests.test_wuji_sapg import untrained_archive
        from simtoolreal_shared.robot_profile import load_robot_profile

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        usd = os.environ["M6S_USD"]
        _, _, config, checkpoint = untrained_archive(Path(tmp.name), usd, 1)
        cls.run_args = {
            "config": config,
            "checkpoint": checkpoint,
            "urdf": os.environ["M6S_URDF"],
            "group_id": 0,
        }
        cls.profile = load_robot_profile("m6s-wuji", m6s_usd=usd)
        cls.q = [0.2, -0.4] + [0.0] * 24 + [0.12]
        cls.feedback = {
            "name": list(reversed(cls.profile.joint_names)),
            "position": cls.q[::-1],
            "velocity": [0.0] * 26 + [0.01],
        }

    def replay(self, *samples, goals=(A, B), tail_ms=20):
        from deployment.ros2.replay import run_replay

        return run_replay(
            {"box_size_m": [0.1, 0.0225, 0.015], "goals": goals, "samples": samples, "tail_ms": tail_ms},
            **self.run_args,
        )

    def test_four_humble_nodes_replay_an_ordered_task_to_labelled_joint_targets(self):
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
            {"at_ms": 35, "tool": {"poses": [A]}, "feedback": self.feedback},
            {"at_ms": 70, "tool": {"poses": [B]}, "feedback": self.feedback},
        )
        self.assertEqual(set(report["graph"]["nodes"]), {"perception", "goal", "policy", "robot"})
        self.assertEqual([x["reached"] for x in report["goals"]], [0, 1, 2])
        self.assertEqual([x["pose"] for x in report["goals"]], [A, B, None])
        self.assertEqual(len(report["accepted"]), 2)
        first, second = report["accepted"]
        self.assertEqual(first["name"], list(self.profile.joint_names))
        self.assertEqual(len(first["position"]), 27)
        self.assertFalse(np.allclose(first["position"], self.q))
        self.assertAlmostEqual(first["arm_deg"][0][1], math.degrees(first["position"][0]))
        self.assertEqual(first["hand_rad"][-1], [24, first["position"][-1]])
        self.assertEqual(second["stamp_ns"] - first["stamp_ns"], 35_000_000)
        obs = report["actions"][0]["observation"]
        self.assertEqual(len(obs), 134)
        self.assertAlmostEqual(obs[27], 0.01)
        np.testing.assert_allclose(obs[54:81], self.q, atol=1e-6)
        np.testing.assert_allclose(obs[88:92], A[3:], atol=1e-6)
        np.testing.assert_allclose(obs[119:131], [0.08, 0.0, 0.0] * 4, atol=1e-6)
        np.testing.assert_allclose(obs[131:], [2.5, 0.5625, 0.375], atol=1e-6)
        np.testing.assert_allclose(report["actions"][1]["observation"][54:81], first["position"])

    def test_target_has_exactly_one_offline_recipient(self):
        report = self.replay({"at_ms": 0, "tool": {"poses": [A]}, "feedback": self.feedback})
        ns = report["namespace"]
        topics = report["graph"]["topics"]
        self.assertEqual(set(topics), {ns + "/" + name for name in ("tool", "goal", "feedback", "target")})
        self.assertEqual(
            topics[ns + "/target"],
            {
                "type": "trajectory_msgs/msg/JointTrajectory",
                "publishers": [ns + "/policy"],
                "subscriptions": [ns + "/robot"],
            },
        )
        self.assertEqual(topics[ns + "/goal"]["publishers"], [ns + "/goal"])
        self.assertEqual(topics[ns + "/tool"]["publishers"], [ns + "/perception"])
        self.assertEqual(topics[ns + "/feedback"]["publishers"], [ns + "/robot"])

    def test_arm_requests_at_the_handover_stops_round_inwards_before_publication(self):
        for stop in (self.profile.command_lower, self.profile.command_upper):
            with self.subTest(stop=stop[0]):
                q = [*stop[:7], *self.q[7:]]
                report = self.replay({"at_ms": 0, "tool": {"poses": [B]},
                                      "feedback": dict(self.feedback, position=q[::-1])})
                self.assertEqual(report["faults"], [])
                sent, = report["accepted"]
                proposal, = report["actions"]
                self.assertIn(["joint_limit"], proposal["limits"].values())
                positions = np.asarray(sent["position"])
                self.assertTrue(np.all(positions >= self.profile.command_lower))
                self.assertTrue(np.all(positions <= self.profile.command_upper))
                np.testing.assert_array_equal(positions, positions.astype(np.float32))

    def test_policy_bounds_changes_at_the_feedback_source_rate(self):
        # The two samples were taken only 1 ms apart and delivered 35 ms apart.
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
            {"at_ms": 35, "tool": {"poses": [B], "offset_ms": -34},
             "feedback": dict(self.feedback, offset_ms=-34)},
            {"at_ms": 70, "tool": {"poses": [B]}, "feedback": self.feedback},
        )
        self.assertEqual(report["faults"], [])
        first, second, _ = report["accepted"]
        self.assertEqual(second["stamp_ns"] - first["stamp_ns"], 1_000_000)
        changes = np.abs(np.subtract(second["position"], first["position"]))
        self.assertTrue(np.all(changes <= np.array(self.profile.velocity) * 0.001))
        adjusted = report["actions"][1]
        self.assertIn(["target_rate"], adjusted["limits"].values())
        self.assertEqual(adjusted["bounded"], second["position"])
        np.testing.assert_array_equal(report["actions"][2]["observation"][54:81], second["position"])

    def test_policy_reacquires_only_if_both_step_intervals_overlap(self):
        def reacquire(offset):
            moved = [self.q[0] + offset, *self.q[1:]]
            return self.replay(
                {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
                {"at_ms": 35, "tool": {"poses": []}},
                {"at_ms": 70, "tool": {"poses": [B]},
                 "feedback": dict(self.feedback, position=moved[::-1])},
            )

        # Joint1_L can move 0.05236 rad per policy step. Both constraints
        # apply, even though the LSTM and previous-target observation reset.
        report = reacquire(0.08)
        self.assertEqual(len(report["accepted"]), 2, report["faults"])
        first, second = [cmd["position"][0] for cmd in report["accepted"]]
        self.assertLessEqual(abs(first - second), 0.05236)
        self.assertLessEqual(abs(0.28 - second), 0.05236)
        self.assertAlmostEqual(report["actions"][1]["observation"][54], 0.28)
        self.assertIn("target_step", report["actions"][1]["limits"]["Joint1_L"])
        blocked = reacquire(0.15)
        self.assertEqual(len(blocked["accepted"]), 1)
        self.assertEqual(
            [(f["node"], f["reason"]) for f in blocked["faults"] if f["stream"] == "target"],
            [("policy", "no_feasible_target")],
        )
        self.assertIsNone(blocked["actions"][-1]["sent_ns"])
        self.assertIsNone(blocked["actions"][-1]["bounded"])

    def test_an_unsent_target_is_not_the_next_actor_observation(self):
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
            {"at_ms": 33, "tool": {"poses": [B]}, "feedback": self.feedback, "target_fault": None},
            {"at_ms": 66, "tool": {"poses": [B]}, "feedback": self.feedback},
        )
        self.assertEqual(report["faults"], [])
        first, dropped, next_action = report["actions"]
        self.assertIsNone(dropped["sent_ns"])
        self.assertNotEqual(first["bounded"], dropped["bounded"])
        np.testing.assert_array_equal(next_action["observation"][54:81], report["accepted"][0]["position"])

    def test_reacquisition_checks_both_the_last_accepted_command_and_fresh_measurement(self):
        def target(offset):
            return {"position": [self.q[0] + offset * self.profile.velocity[0], *self.q[1:]]}

        # Deliver slowly but keep the original 0, 2 and 5 ms source timestamps.
        for first, second, expected in (
            (-0.012, 0.012, "target_step"),
            (-0.006, 0.006, "target_rate"),
            (0.015, 0.019, "target_step"),
        ):
            with self.subTest(reason=expected, first=first):
                report = self.replay(
                    {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback,
                     "target_fault": target(first)},
                    {"at_ms": 30, "tool": {"poses": [], "offset_ms": -28}},
                    {"at_ms": 60, "tool": {"poses": [B], "offset_ms": -55},
                     "feedback": dict(self.feedback, offset_ms=-55), "target_fault": target(second)},
                )
                self.assertEqual(len(report["actions"]), 2)
                self.assertEqual(len(report["accepted"]), 1)
                self.assertEqual([f["reason"] for f in report["faults"] if f["stream"] == "target"], [expected])

    def test_lost_tracking_clears_the_active_goal_and_restarts_from_measurement(self):
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
            {"at_ms": 35, "tool": {"poses": []}, "feedback": self.feedback},
            {"at_ms": 67, "feedback": self.feedback},
            {"at_ms": 98, "tool": {"poses": [B]}, "feedback": self.feedback},
        )
        self.assertEqual([g["reached"] for g in report["goals"]], [0, 0])
        self.assertEqual(len(report["accepted"]), 2)
        first, last = report["accepted"]
        self.assertEqual(last["stamp_ns"] - first["stamp_ns"], 98_000_000)
        np.testing.assert_allclose(first["position"], last["position"])
        self.assertIn(("policy", "tracking_lost"), {(f["node"], f["reason"]) for f in report["faults"]})

    def test_perception_stream_interlocks_on_occlusion_invalid_pose_and_expired_capture(
        self,
    ):
        bad = [*A[:3], 0.0, 0.0, 0.0, 0.0]
        report = self.replay(
            *(
                {
                    "at_ms": t,
                    "tracking": {"source_offset_ns": source * 1_000_000, "pose": pose, "loss": loss},
                    "feedback": self.feedback,
                }
                for t, source, pose, loss in (
                    (10, 0, B, None),
                    (45, 35, None, "insufficient_depth"),
                    (65, 55, A, "occluded"),  # Explicit loss overrides any cached pose.
                    (85, 75, bad, None),
                    (120, -5, A, None),
                    (155, 145, B, None),
                )
            )
        )
        self.assertEqual(
            [r["tool_ns"] - report["epoch_ns"] for r in report["actions"]],
            [0, 145_000_000],
        )
        self.assertEqual([r["reached"] for r in report["goals"]], [0, 0])
        self.assertEqual(len(report["accepted"]), 2)
        np.testing.assert_allclose(report["accepted"][0]["position"], report["accepted"][1]["position"])
        for node in ("goal", "policy", "robot"):
            reasons = [f["reason"] for f in report["faults"] if f["node"] == node and f["stream"] == "tool"]
            self.assertEqual(reasons, ["tracking_lost"] * 3 + ["stale"])

    def test_queued_command_is_dispatched_before_injecting_the_next_due_sample(self):
        # Compress the recorded 33/50 ms skew transition to 39/42 ms.
        # The second feedback deadline can expire during CPU inference.
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B], "offset_ms": -39}, "feedback": self.feedback},
            {"at_ms": 3, "feedback": self.feedback},
            {"at_ms": 40, "tool": {"poses": [B]}, "feedback": self.feedback},
        )
        epoch, start = report["epoch_ns"], report["start_monotonic_ns"]
        self.assertEqual([a["stamp_ns"] - epoch for a in report["accepted"]], [0, 40_000_000],
                         report["faults"])
        self.assertEqual(
            sorted(f["node"] for f in report["faults"] if f["reason"] == "skew"), ["policy", "robot"]
        )
        self.assertFalse([f for f in report["faults"] if f["stream"] == "target"])
        feedback = [d for d in report["dispatches"] if d["stream"] == "feedback"]
        self.assertEqual([d["stamp_ns"] - epoch for d in feedback], [0, 3_000_000, 40_000_000])
        self.assertEqual([d["due_ns"] - start for d in feedback], [2_000_000, 5_000_000, 42_000_000])
        self.assertTrue(all(d["published_ns"] >= d["due_ns"] for d in feedback))

    def test_delayed_30hz_tracking_waits_for_new_60hz_feedback_before_inference(self):
        # Measured FoundationPose delays rounded to milliseconds. The first
        # pose arrives shortly before the 50 ms feedback update.
        data = [{"at_ms": i * 1000 / 60, "feedback": self.feedback} for i in range(12)]
        for i, delay in enumerate((47, 38, 27, 24, 24)):
            data.append(
                {
                    "at_ms": i * 1000 / 30 + delay,
                    "tracking": {"source_offset_ns": round(i * 1e9 / 30), "pose": B},
                }
            )
        report = self.replay(*sorted(data, key=lambda sample: sample["at_ms"]))
        stamps = [round((x["stamp_ns"] - report["epoch_ns"]) / 1e6, 3) for x in report["actions"]]
        self.assertEqual(stamps, [100.0, 133.333, 166.667])
        self.assertEqual(
            [a["stamp_ns"] for a in report["actions"]],
            [a["stamp_ns"] for a in report["accepted"]],
        )
        self.assertFalse([f for f in report["faults"] if f["stream"] == "target"])

    def test_command_point_uses_relative_nanoseconds_and_matches_both_source_clocks(self):
        from sensor_msgs.msg import JointState
        from deployment.ros2.isolation import offline_session
        from deployment.ros2.nodes import RobotNode, header, joint_target, new_report, pose_array

        with offline_session() as session:
            for skew in (0, 40_000_000, -1, 40_000_001, 1_000_000_000):
                with self.subTest(skew=skew):
                    report = new_report(session)
                    robot = RobotNode(session, report, self.profile)
                    try:
                        feedback = robot.get_clock().now().nanoseconds
                        tool = feedback - min(40_000_000, max(0, skew))
                        robot.receive("tool", pose_array(tool, [B]))
                        robot.receive("goal", pose_array(tool, [A]))
                        robot.receive("feedback", JointState(header=header(feedback), **self.feedback))
                        msg = joint_target(feedback - skew, feedback, self.profile.joint_names, self.q)
                        delta = msg.points[0].time_from_start
                        self.assertEqual((delta.sec, delta.nanosec), divmod(skew, 1_000_000_000))
                        robot.receive_target(msg)
                        if 0 <= skew <= 40_000_000:
                            command, = report["accepted"]
                            self.assertEqual((command["tool_ns"], command["stamp_ns"]), (tool, feedback))
                        else:
                            self.assertFalse(report["accepted"])
                            self.assertEqual(report["faults"][-1]["reason"], "invalid_stamp")
                    finally:
                        robot.destroy_node()

    def test_robot_rejects_a_delayed_target_for_the_previous_tool_and_goal_pair(self):
        import time
        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import JointState

        from deployment.ros2.isolation import offline_session
        from deployment.ros2.nodes import PolicyNode, RobotNode, WujiPolicy, header, new_report, pose_array
        from deployment.ros2.replay import spin_until

        policy = WujiPolicy(**self.run_args, box_size_m=[0.1, 0.02, 0.03])
        with offline_session() as session:
            report = new_report(session)
            executor = SingleThreadedExecutor(context=session.context)
            actor = PolicyNode(session, report, policy)
            robot = RobotNode(session, report, policy.profile)
            try:
                executor.add_node(robot)
                spin_until(executor, time.monotonic_ns() + 50_000_000)
                stamp = robot.get_clock().now().nanoseconds
                for node in (robot, actor):
                    node.receive("tool", pose_array(stamp - 35_000_000, [B]))
                    node.receive("goal", pose_array(stamp - 35_000_000, [A]))
                    node.receive("feedback", JointState(header=header(stamp), **self.feedback))
                # A new goal overtakes the first command in DDS. Feedback is unchanged.
                robot.receive("tool", pose_array(stamp - 2_000_000, [A]))
                robot.receive("goal", pose_array(stamp - 2_000_000, [B]))
                spin_until(executor, time.monotonic_ns() + 15_000_000)
                self.assertEqual(len(report["actions"]), 1)
                self.assertEqual(len(report["accepted"]), 0)
                self.assertEqual([f["reason"] for f in report["faults"]], ["tool_goal_stamp"])
            finally:
                executor.shutdown()
                actor.destroy_node()
                robot.destroy_node()

    def test_robot_can_receive_the_current_goal_after_its_matching_feedback(self):
        # A single DDS publication need not be dispatched in the same order
        # relative to another topic at the policy node and at the robot.
        import time

        from rclpy.executors import SingleThreadedExecutor
        from sensor_msgs.msg import JointState

        from deployment.ros2.isolation import offline_session
        from deployment.ros2.nodes import (
            GoalNode,
            PerceptionNode,
            PolicyNode,
            RobotNode,
            WujiPolicy,
            header,
            joint_target,
            new_report,
        )
        from deployment.ros2.replay import spin_until

        policy = WujiPolicy(**self.run_args, box_size_m=[0.1, 0.02, 0.03])
        with offline_session() as session:
            report = new_report(session)
            executor = SingleThreadedExecutor(context=session.context)
            perception = PerceptionNode(session, report)
            goal = GoalNode(session, report, [A])
            actor = PolicyNode(session, report, policy)
            robot = RobotNode(session, report, policy.profile)
            try:
                # Drive only the receiver. Publish on the other three real endpoints.
                executor.add_node(robot)
                spin_until(executor, time.monotonic_ns() + 50_000_000)
                stamp = robot.get_clock().now().nanoseconds
                perception.publish_tracking(stamp, B)
                robot.feedback.publish(JointState(header=header(stamp), **self.feedback))
                spin_until(executor, time.monotonic_ns() + 10_000_000)
                goal.send_goal(stamp, [A])
                spin_until(executor, time.monotonic_ns() + 10_000_000)
                actor.send_target(joint_target(stamp, stamp, self.profile.joint_names, self.q))
                spin_until(executor, time.monotonic_ns() + 10_000_000)
                self.assertEqual(
                    [x["stamp_ns"] for x in report["accepted"]],
                    [stamp],
                    report["faults"],
                )
            finally:
                executor.shutdown()
                for node in (perception, goal, actor, robot):
                    node.destroy_node()

    def test_tracking_release_with_different_calibrated_robot_frame_is_rejected(self):
        from deployment.ros2.replay import run_replay

        # This policy fixture has a non-identity base pose in task space.
        recording = {
            "T_W_R": np.eye(4).tolist(),
            "goals": [A],
            "box_size_m": [0.1, 0.02, 0.03],
            "tail_ms": 20,
            "samples": [{"at_ms": 1, "tracking": {"source_offset_ns": 0, "pose": B}}],
        }
        with self.assertRaisesRegex(ValueError, "T_W_R"):
            run_replay(recording, **self.run_args)

    def test_rejected_tool_samples_cannot_advance_a_goal_or_refresh_the_policy(self):
        invalid = [
            ({"poses": [A], "frame": "zed_left"}, "frame"),
            ({"poses": [A, A]}, "pose_count"),
            ({"poses": [[*A[:3], 0.0, 0.0, 0.0, 2.0]]}, "quaternion"),
            ({"poses": [[float("nan"), *A[1:]]]}, "non_finite"),
            ({"poses": [A], "offset_ms": -500}, "stale"),
            ({"poses": [A], "offset_ms": 500}, "future"),
            ({"poses": [A], "offset_ms": -90}, "out_of_order"),
        ]
        # Resend the same first stamp after several corrupt packets.
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
            *(
                {"at_ms": 20 + i * 10, "tool": tool, "feedback": self.feedback}
                for i, (tool, _) in enumerate(invalid, start=1)
            ),
            {"at_ms": 115, "tool": {"poses": [A]}, "feedback": self.feedback},
        )
        self.assertEqual([x["reached"] for x in report["goals"]], [0, 1])
        self.assertEqual(len(report["accepted"]), 2)
        for node in ("goal", "policy"):
            self.assertEqual(
                [f["reason"] for f in report["faults"] if f["node"] == node and f["stream"] == "tool"],
                [reason for _, reason in invalid],
            )

    def test_physics_roundoff_is_still_out_of_bounds_on_a_robot_feedback_topic(self):
        position = list(self.feedback["position"])
        position[self.feedback["name"].index("l_thumb_ip")] = -1.0470002889633179
        report = self.replay({"at_ms": 0, "tool": {"poses": [B]},
                              "feedback": dict(self.feedback, position=position)})
        self.assertFalse(report["actions"])
        self.assertFalse(report["accepted"])
        self.assertEqual(
            {(r["node"], r["reason"]) for r in report["faults"]},
            {("policy", "joint_limit"), ("robot", "joint_limit")},
        )

    def test_both_receivers_reject_inconsistent_joint_feedback(self):
        bad_states = [
            ({"name": ["Joint1_L"] * 27}, "joint_names"),
            ({"position": [0.0] * 26}, "joint_shape"),
            ({"velocity": []}, "joint_shape"),
            ({"velocity": [float("nan")] * 27}, "non_finite"),
            ({"position": [0.0] * 26 + [3.02]}, "joint_limit"),
            ({"velocity": [0.0] * 26 + [-3.5]}, "velocity"),
            ({"offset_ms": -300}, "stale"),
            ({"offset_ms": 300}, "future"),
            ({"frame": "base_link"}, "frame"),
            ({"offset_ms": -50}, "out_of_order"),
        ]
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
            *(
                {"at_ms": 20 + i * 10, "tool": {"poses": [B]}, "feedback": dict(self.feedback, **bad)}
                for i, (bad, _) in enumerate(bad_states, start=1)
            ),
            {"at_ms": 140, "tool": {"poses": [B]}, "feedback": self.feedback},
        )
        self.assertEqual(len(report["accepted"]), 2)
        self.assertEqual(len(report["actions"]), 2)
        for node in ("policy", "robot"):
            self.assertEqual(
                [f["reason"] for f in report["faults"] if f["node"] == node and f["stream"] == "feedback"],
                [reason for _, reason in bad_states],
            )

    def test_silent_sources_expire_without_another_packet(self):
        report = self.replay({"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback}, tail_ms=165)
        self.assertEqual(len(report["accepted"]), 1)
        expired = {(f["node"], f["stream"]): f for f in report["faults"] if f["reason"] == "timeout"}
        for key in (
            ("perception", "tool"),
            ("goal", "tool"),
            ("policy", "feedback"),
            ("policy", "tool"),
            ("policy", "goal"),
            ("robot", "feedback"),
            ("robot", "target"),
        ):
            self.assertIn(key, expired)
        elapsed = expired["robot", "target"]["received_ns"] - report["accepted"][0]["received_ns"]
        self.assertGreater(elapsed, 0)
        self.assertLess(elapsed, 165_000_000)

    def test_robot_rejects_invalid_command_packets_and_stays_inhibited(self):
        def case(fault):
            return self.replay(
                {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
                {"at_ms": 25, "tool": {"poses": [B]}, "feedback": self.feedback, "target_fault": fault},
                {"at_ms": 50, "tool": {"poses": [B]}, "feedback": self.feedback},
            )

        for fault, reason in [
            ({"position": [3.0, *self.q[1:]]}, "joint_limit"),
            ({"position": [float("inf"), *self.q[1:]]}, "non_finite"),
            ({"name": self.feedback["name"]}, "joint_names"),
            ({"position": self.q[:-1]}, "joint_shape"),
            ({"velocity": [0.0] * 27}, "joint_shape"),
            ({"offset_ms": -200}, "stale"),
            ({"offset_ms": 200}, "future"),
            ({"offset_ms": -25}, "out_of_order"),
            ({"offset_ms": -10}, "feedback_stamp"),
        ]:
            with self.subTest(reason=reason):
                report = case(fault)
                self.assertEqual(len(report["actions"]), 3)
                self.assertEqual(len(report["accepted"]), 1)
                self.assertEqual(
                    [x["reason"] for x in report["faults"] if x["node"] == "robot"], [reason, "inhibited"]
                )

    def test_robot_checks_rate_step_and_following_error_separately(self):
        def fault(delta):
            return {"position": [self.q[0] + delta, *self.q[1:]]}

        for period_ms, offsets, expected in (
            (35, [0.0, 0.08], "target_step"),
            (10, [0.0, -0.04], "target_rate"),
            (25, [0.05 * n for n in range(8)], "following_error"),
        ):
            with self.subTest(reason=expected):
                # Deliver at 30 ms intervals or slower, preserving the source clock interval.
                delay = max(0, 30 - period_ms)
                report = self.replay(
                    *(
                        {
                            "at_ms": i * (period_ms + delay),
                            "tool": {"poses": [B], "offset_ms": -i * delay},
                            "feedback": dict(self.feedback, offset_ms=-i * delay),
                            "target_fault": fault(delta),
                        }
                        for i, delta in enumerate(offsets)
                    )
                )
                self.assertEqual(len(report["accepted"]), len(offsets) - 1)
                self.assertEqual(report["faults"][-1]["reason"], expected)

    def test_policy_and_controller_require_recent_tracking_for_each_command(self):
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
            {"at_ms": 32, "feedback": self.feedback},
            {"at_ms": 63, "feedback": self.feedback},
            {"at_ms": 95, "tool": {"poses": []}, "feedback": self.feedback},
            {"at_ms": 130, "tool": {"poses": [B]}, "feedback": self.feedback},
        )
        # A 30 Hz camera can serve more than one feedback packet. A missing
        # camera frame eventually exceeds the allowed cross-stream skew.
        start = report["goals"][0]["stamp_ns"]
        self.assertEqual([(x["stamp_ns"] - start) // 1_000_000 for x in report["accepted"]], [0, 32, 130])
        for node in ("policy", "robot"):
            reasons = [f["reason"] for f in report["faults"] if f["node"] == node]
            self.assertIn("skew", reasons)
            self.assertIn("tracking_lost", reasons)

    def test_feedback_cannot_keep_a_disconnected_target_stream_alive(self):
        for lose_first in (False, True):
            with self.subTest(lose_first=lose_first):
                data: list[dict] = [
                    {"at_ms": i * 33, "tool": {"poses": [B]}, "feedback": self.feedback} for i in range(7)
                ]
                for sample in data[0 if lose_first else 1 : -1]:
                    sample["target_fault"] = None
                report = self.replay(*data)
                self.assertEqual(len(report["accepted"]), 0 if lose_first else 1)
                self.assertEqual(
                    [x["reason"] for x in report["faults"] if x["stream"] == "target"],
                    ["timeout", "inhibited"],
                )

    def test_perception_reports_unusable_poses_as_tracking_loss(self):
        import time

        from rclpy.executors import SingleThreadedExecutor

        from deployment.ros2.isolation import offline_session
        from deployment.ros2.nodes import GoalNode, PerceptionNode, new_report
        from deployment.ros2.replay import spin_until

        with offline_session() as session:
            report = new_report(session)
            executor = SingleThreadedExecutor(context=session.context)
            perception = PerceptionNode(session, report)
            goal = GoalNode(session, report, [A, B])
            try:
                executor.add_node(perception)
                executor.add_node(goal)
                spin_until(executor, time.monotonic_ns() + 50_000_000)
                for pose in (B, None, [*A[:3], 0.0, 0.0, 0.0, 0.0], A):
                    perception.publish_tracking(perception.get_clock().now().nanoseconds, pose)
                    spin_until(executor, time.monotonic_ns() + 15_000_000)
                self.assertEqual([g["reached"] for g in report["goals"]], [0, 1])
                self.assertEqual(
                    [f["reason"] for f in report["faults"] if f["node"] == "goal"],
                    ["tracking_lost", "tracking_lost"],
                )
            finally:
                executor.shutdown()
                perception.destroy_node()
                goal.destroy_node()

    def test_simulation_replaces_only_the_sensors_and_command_receiver(self):
        import time

        from rclpy.executors import SingleThreadedExecutor

        from deployment.ros2.isolation import offline_session
        from deployment.ros2.nodes import (
            GoalNode,
            PolicyNode,
            SimulationNode,
            WujiPolicy,
            new_report,
        )
        from deployment.ros2.replay import spin_until

        with offline_session() as session:
            report = new_report(session)
            executor = SingleThreadedExecutor(context=session.context)
            policy = WujiPolicy(**self.run_args, box_size_m=[0.1, 0.0225, 0.015])
            goal = GoalNode(session, report, [A, B])
            actor = PolicyNode(session, report, policy, synchronized=True)
            simulator = SimulationNode(session, report, policy.profile, self.feedback["name"])
            nodes = (goal, actor, simulator)
            try:
                for node in nodes:
                    executor.add_node(node)
                spin_until(executor, time.monotonic_ns() + 50_000_000)
                self.assertEqual(set(simulator.get_node_names()), {"goal", "policy", "simulation"})
                for pose in (B, A, B):
                    stamp = simulator.get_clock().now().nanoseconds
                    simulator.publish_step(
                        stamp,
                        self.feedback["position"],
                        self.feedback["velocity"],
                        [pose[0] + 3, pose[1] - 1, *pose[2:]],
                        [3.0, -1.0, 0.0],
                    )
                    spin_until(executor, time.monotonic_ns() + 35_000_000)
                    if report["goals"][-1]["pose"] is not None:
                        target_stamp, sim_order = simulator.take_target()
                        self.assertEqual(target_stamp, stamp)
                        self.assertEqual(sim_order, report["accepted"][-1]["position"][::-1])
                    self.assertIsNone(simulator.take_target())
                self.assertEqual([g["reached"] for g in report["goals"]], [0, 1, 2])
                self.assertEqual(len(report["accepted"]), 2)
                self.assertFalse(report["faults"])
            finally:
                executor.shutdown()
                for node in nodes:
                    node.destroy_node()

    def test_replay_cannot_add_a_report_to_a_published_recording(self):
        import json
        from deployment.ros2.replay import replay_file

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.json"
            source.write_text(json.dumps({
                "box_size_m": [0.1, 0.0225, 0.015], "goals": [A, B], "tail_ms": 25,
                "samples": [{"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback}],
            }))
            recording = Path(tmp) / "C/raw/hammer/set"
            recording.mkdir(parents=True)
            alias = Path(tmp) / "alias"
            alias.symlink_to(recording)
            with self.assertRaisesRegex(ValueError, "protected"):
                replay_file(source, alias / "report.json", **self.run_args)
            self.assertEqual(list(recording.iterdir()), [])

    def test_a_saved_replay_identifies_its_sources_and_refuses_to_overwrite(self):
        import hashlib
        import json

        from deployment.ros2.replay import replay_file

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "samples.json"
            result = Path(tmp) / "result.json"
            source.write_text(
                json.dumps(
                    {
                        "box_size_m": [0.1, 0.0225, 0.015],
                        "goals": [A, B],
                        "tail_ms": 25,
                        "samples": [{"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback}],
                    }
                )
            )
            replay_file(source, result, **self.run_args)
            data = json.loads(result.read_text())
            self.assertEqual(
                data["sources"]["recording"]["sha256"], hashlib.sha256(source.read_bytes()).hexdigest()
            )
            self.assertEqual(
                set(data["sources"]), {"recording", "config", "checkpoint", "urdf", "usd", "model"}
            )
            self.assertEqual(data["policy"]["group_id"], 0)
            self.assertEqual(data["policy"]["epoch"], 0)
            self.assertEqual(data["policy"]["frame"], 0)
            self.assertEqual(data["policy"]["base_pose"][:3], [-0.102785696, 0.747333257, 0.0])
            self.assertEqual(len(data["accepted"]), 1)
            with self.assertRaises(FileExistsError):
                replay_file(source, source, **self.run_args)

    def test_a_position_jump_cannot_hide_behind_a_small_reported_velocity(self):
        jumped = dict(self.feedback, position=[*self.feedback["position"][:-1], -0.05])
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
            {"at_ms": 35, "tool": {"poses": [B]}, "feedback": jumped},
            {"at_ms": 70, "tool": {"poses": [B]}, "feedback": self.feedback},
        )
        self.assertEqual(
            [
                f["node"]
                for f in sorted(report["faults"], key=lambda f: f["node"])
                if f["reason"] == "feedback_rate"
            ],
            ["policy", "robot"],
        )
        self.assertEqual(len(report["accepted"]), 2)

    def test_invalid_task_inputs_stop_before_the_first_sample(self):
        from deployment.ros2.replay import run_replay

        sample = {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback}
        source = {"goals": [A, B], "box_size_m": [0.1, 0.02, 0.015], "samples": [sample], "tail_ms": 25}
        for patch in (
            {"goals": []},
            {"goals": [[*A[:3], 0.0, 0.0, 0.0, 0.8]]},
            {"box_size_m": [0.0, 0.02, 0.015]},
            {"samples": [sample, sample]},
            {"samples": []},
            {"tail_ms": -10},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                run_replay(dict(source, **patch), **self.run_args)

    def test_no_feedback_means_no_additional_commands_even_with_live_tracking(self):
        report = self.replay(
            {"at_ms": 0, "tool": {"poses": [B]}, "feedback": self.feedback},
            *({"at_ms": 32 * i, "tool": {"poses": [B]}} for i in range(1, 6)),
        )
        self.assertEqual(len(report["actions"]), 1)
        self.assertEqual(len(report["accepted"]), 1)
        self.assertEqual([g["reached"] for g in report["goals"]], [0] * 6)
        self.assertEqual(
            {f["node"] for f in report["faults"] if f["reason"] == "timeout" and f["stream"] == "feedback"},
            {"policy", "robot"},
        )

    def test_a_missing_or_stale_goal_never_pairs_with_a_new_tool_frame(self):
        data: list[dict] = [
            {"at_ms": i * 32, "tool": {"poses": [B]}, "feedback": self.feedback} for i in range(5)
        ]
        data[1]["goal_fault"] = None
        data[2]["goal_fault"] = {"offset_ms": -300}
        data[3]["goal_fault"] = {"poses": [[*A[:3], 0.0, 0.0, 0.0, 0.5]]}
        report = self.replay(*data)
        start = report["epoch_ns"]
        self.assertEqual([(x["stamp_ns"] - start) // 1_000_000 for x in report["accepted"]], [0, 128])
        for node in ("policy", "robot"):
            self.assertEqual(
                [x["reason"] for x in report["faults"] if x["node"] == node], ["stale", "quaternion"]
            )

    def test_cpu_replay_preserves_the_selected_sapg_group_and_lstm_history(self):
        import torch

        from deployment.wuji_sapg import WujiSapgPlayer

        before = torch.backends.mkldnn.enabled
        report = self.replay(
            *({"at_ms": i * 33, "tool": {"poses": [B]}, "feedback": self.feedback} for i in range(3))
        )
        self.assertEqual(torch.backends.mkldnn.enabled, before)
        self.assertEqual(report["policy"]["cpu_lstm"], "native")
        player = WujiSapgPlayer(
            str(self.run_args["config"]), str(self.run_args["checkpoint"]), profile=self.profile, group_id=0
        )
        player.reset()
        self.assertEqual(len(report["actions"]), 3)
        for sample in report["actions"]:
            expected = player.get_normalized_action(torch.tensor([sample["observation"]]))
            np.testing.assert_allclose(sample["action"], expected[0].numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
