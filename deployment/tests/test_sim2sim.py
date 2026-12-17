"""Isolated three-node deployment checks. Run with scripts/ros2_offline.sh."""

import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(os.getenv("STR_OFFLINE_PARENT"), "use scripts/ros2_offline.sh")
class TestSim2Sim(unittest.TestCase):
    def test_selection_requires_reviewed_policy_or_explicit_diagnostic(self):
        from deployment.ros2.sim2sim import select_task

        with self.assertRaisesRegex(ValueError, "frozen"):
            select_task(task="hammer/claw_hammer/swing_down", urdf=Path("missing.urdf"))


A = [0.08, 0.02, 0.6, 0.0, 0.0, 0.6, 0.8]
B = [0.12, *A[1:]]


class RecordedPlant:
    """Simulator boundary with a known pose sequence and reversed joint names."""

    origin = (1.0, -2.0, 0.25)
    max_periods = 20

    def __init__(self, policy, poses):
        self.poses = iter(poses)
        self.joint_names = list(reversed(policy.profile.joint_names))
        self.commands = []

    def sample(self):
        tool = np.array(next(self.poses))
        tool[:3] += self.origin
        return {
            "physics_step": 2 * len(self.commands),
            "world_tool": tool.tolist(),
            "q": [0.12] + [0.0] * 25 + [0.1],
            "qd": [0.0] * 27,
        }

    def apply(self, target):
        self.commands.append(target)
        return time.monotonic_ns(), target


@unittest.skipUnless(
    all(os.getenv(k) for k in ("STR_OFFLINE_PARENT", "M6S_USD", "M6S_URDF")),
    "set M6S_USD, M6S_URDF and run with scripts/ros2_offline.sh",
)
class TestThreeNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from deployment.ros2.nodes import WujiPolicy
        from deployment.tests.test_wuji_sapg import untrained_archive

        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        _, _, config, checkpoint = untrained_archive(Path(temp.name), os.environ["M6S_USD"], 1)
        cls.policy = WujiPolicy(
            config=config,
            checkpoint=checkpoint,
            group_id=0,
            urdf=os.environ["M6S_URDF"],
            box_size_m=[0.1, 0.0225, 0.015],
        )

    def test_ordered_arrivals_and_absolute_targets_reach_the_simulator_once(self):
        from deployment.ros2.sim2sim import run_episode

        plant = RecordedPlant(self.policy, [B, A, B])
        report = run_episode(plant, self.policy, [A, B])
        self.assertEqual(report["termination"], "completed")
        self.assertEqual([row["reached"] for row in report["goals"]], [0, 1, 2])
        self.assertEqual(len(plant.commands), 2)
        self.assertEqual(plant.commands, [row["position"][::-1] for row in report["accepted"]])
        self.assertEqual(report["graph"]["nodes"], ["goal", "policy", "simulation"])
        self.assertEqual(report["graph"], report["final_graph"])
        for snapshot in report["process_checks"]:
            self.assertEqual(snapshot["sdk_modules"], [])
            self.assertEqual(snapshot["device_files"], [])
        self.assertEqual(len(report["process_checks"]), 2)
        ns = report["namespace"]
        self.assertEqual(report["graph"]["topics"][ns + "/target"]["subscriptions"], [ns + "/simulation"])
        np.testing.assert_allclose(report["actions"][0]["observation"][119:131], [0.04, 0, 0] * 4, atol=1e-6)
        np.testing.assert_allclose(report["actions"][1]["observation"][54:81], plant.commands[0][::-1])
        self.assertEqual(report["faults"], [])
        self.assertEqual(report["summary"]["status"], "completed")
        self.assertEqual(report["summary"]["physics_hz"], 120)
        self.assertEqual(report["summary"]["control_hz"], 60)
        self.assertGreater(report["summary"]["source_hz"], 0)
        self.assertGreater(report["summary"]["accepted_hz"], 0)
        self.assertGreaterEqual(
            report["summary"]["latency_ms"]["p50"], report["summary"]["receive_latency_ms"]["p50"]
        )

    def test_a_drive_readback_mismatch_aborts_before_the_next_command(self):
        from deployment.ros2.sim2sim import run_episode

        class ReversedDrives(RecordedPlant):
            def apply(self, target):
                return super().apply(target[::-1])

        plant = ReversedDrives(self.policy, [B, B, A])
        report = run_episode(plant, self.policy, [A])
        self.assertEqual(report["termination"], "drive_target_mismatch")
        self.assertEqual(report["summary"]["status"], "aborted")
        self.assertEqual(len(plant.commands), 1)
        self.assertEqual(report["steps"][0]["target"], plant.commands[0])

    def test_invalid_articulation_names_never_leave_a_ros_endpoint_for_the_next_episode(self):
        from deployment.ros2.sim2sim import run_episode

        bad = RecordedPlant(self.policy, [B, A])
        bad.joint_names[-1] = bad.joint_names[0]
        with self.assertRaises(ValueError):
            run_episode(bad, self.policy, [A])
        self.assertFalse(bad.commands)
        report = run_episode(RecordedPlant(self.policy, [B, A]), self.policy, [A])
        self.assertEqual(report["termination"], "completed")
        self.assertEqual(report["graph"]["nodes"], ["goal", "policy", "simulation"])

    def test_no_new_command_when_the_physics_clock_stalls(self):
        from deployment.ros2.sim2sim import run_episode

        class StalledPhysics(RecordedPlant):
            def sample(self):
                return {**super().sample(), "physics_step": 0}

        plant = StalledPhysics(self.policy, [B, B, A])
        report = run_episode(plant, self.policy, [A])
        self.assertEqual(report["termination"], "physics_clock")
        self.assertEqual(len(report["accepted"]), 1)
        self.assertEqual(len(plant.commands), 1)

    def test_last_period_counts_an_arrival_before_timeout_and_never_dispatches_after_stop(self):
        from deployment.ros2.sim2sim import run_episode

        plant = RecordedPlant(self.policy, [B, A, A, A])
        plant.max_periods = 2  # Includes one warm-up before the first decision.
        report = run_episode(plant, self.policy, [A, B])
        self.assertEqual(report["termination"], "timeout")
        self.assertEqual([row["reached"] for row in report["goals"]], [0, 1, 1, 1])
        self.assertEqual(len(plant.commands), 3)
        self.assertEqual(len(report["actions"]), 3)
        self.assertEqual(report["summary"]["physics_steps"], 6)
        self.assertEqual(report["summary"]["status"], "failed")
        self.assertEqual(report["summary"]["progress_pct"], 50)
        self.assertAlmostEqual(report["summary"]["sim_seconds"], 3 / 60)
        self.assertGreater(report["summary"]["latency_ms"]["p95"], 0)
        self.assertAlmostEqual(report["steps"][-1]["distance_m"], 0.04)

    def test_only_representable_simulator_roundoff_at_a_model_stop_can_be_corrected(self):
        from deployment.ros2.sim2sim import run_episode

        class AtStop(RecordedPlant):
            def sample(self):
                row = super().sample()
                index = self.joint_names.index(name)
                row["q"][index], row["qd"][index] = position, velocity
                return row

        # The e200 hammer thumb was two float32 neighbours outside its stop.
        # Reject the next neighbour, arbitrary double precision offsets, the
        # stricter arm command stop, and any excessive velocity.
        for name, position, velocity, expected in (
            ("l_thumb_ip", -1.0470004081726074, 0.0, "joint_limit"),
            ("l_thumb_ip", -1.047000001, 0.0, "joint_limit"),
            ("Joint1_L", 2.967059850692749, 0.0, "joint_limit"),
            ("l_thumb_ip", -1.0470002889633179, 13.500001, "velocity"),
        ):
            with self.subTest(name=name, position=position, velocity=velocity):
                plant = AtStop(self.policy, [B, A])
                result = run_episode(plant, self.policy, [A])
                self.assertEqual(result["termination"], "interlock")
                self.assertEqual(result["faults"][0]["reason"], expected)
                self.assertFalse(plant.commands)
                self.assertFalse(result["accepted"])
                if expected == "joint_limit":
                    self.assertFalse(result["feedback_roundoff"])

    def test_faults_stop_new_physics_targets_until_the_receivers_allow_recovery(self):
        from deployment.ros2.sim2sim import run_episode

        for fault, stream, reason in (
            ("stale", "tool", "stale"),
            ("lost", "tool", "tracking_lost"),
            ("limit", "target", "joint_limit"),
            ("feedback_drop", "feedback", "timeout"),
            ("target_drop", "target", "timeout"),
        ):
            with self.subTest(fault=fault):
                plant = RecordedPlant(self.policy, [B] * 20)
                report = run_episode(plant, self.policy, [A], fault=fault)
                self.assertEqual(report["termination"], "fault_probe")
                self.assertIn(
                    ("simulation", stream, reason),
                    {(row["node"], row["stream"], row["reason"]) for row in report["faults"]},
                )
                self.assertEqual(report["probe"]["commands_during_fault"], 0)
                if fault in ("target_drop", "limit"):
                    self.assertTrue(report["probe"]["inhibited"])
                    self.assertEqual(len(plant.commands), 1)
                if fault in ("lost", "stale"):
                    self.assertEqual(len(plant.commands), 2)
                    np.testing.assert_allclose(
                        report["actions"][-1]["observation"][54:81], report["steps"][-1]["q"][::-1], atol=1e-6
                    )


if __name__ == "__main__":
    unittest.main()
