"""Isolated three-node deployment checks. Run with scripts/ros2_offline.sh."""

import os
import unittest
import tempfile
import time

import numpy as np
from pathlib import Path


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

    origin = [1.0, -2.0, 0.25]
    max_periods = 20

    def __init__(self, policy, poses):
        self.poses = iter(poses)
        self.joint_names = list(reversed(policy.profile.joint_names))
        self.commands = []

    def sample(self):
        tool = np.array(next(self.poses))
        tool[:3] += self.origin
        return dict(world_tool=tool.tolist(), q=[0.12] + [0.0] * 25 + [0.1], qd=[0.0] * 27)

    def apply(self, target):
        self.commands.append(target)
        return time.monotonic_ns(), target


@unittest.skipUnless(all(os.getenv(k) for k in ("STR_OFFLINE_PARENT", "M6S_USD", "M6S_URDF")),
                     "set M6S_USD, M6S_URDF and run with scripts/ros2_offline.sh")
class TestThreeNodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from deployment.tests.test_wuji_sapg import untrained_archive
        from deployment.ros2.nodes import WujiPolicy

        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        _, _, config, checkpoint = untrained_archive(Path(temp.name), os.environ["M6S_USD"], 1)
        cls.policy = WujiPolicy(config=config, checkpoint=checkpoint, group_id=0,
                                urdf=os.environ["M6S_URDF"], box_size_m=[0.1, 0.0225, 0.015])

    def test_ordered_arrivals_and_absolute_targets_reach_the_simulator_once(self):
        from deployment.ros2.sim2sim import run_episode

        plant = RecordedPlant(self.policy, [B, A, B])
        report = run_episode(plant, self.policy, [A, B])
        self.assertEqual(report["termination"], "completed")
        self.assertEqual([row["reached"] for row in report["goals"]], [0, 1, 2])
        self.assertEqual(len(plant.commands), 2)
        self.assertEqual(plant.commands, [row["position"][::-1] for row in report["accepted"]])
        self.assertEqual(report["graph"]["nodes"], ["goal", "policy", "simulation"])
        ns = report["namespace"]
        self.assertEqual(report["graph"]["topics"][ns + "/target"]["subscriptions"], [ns + "/simulation"])
        np.testing.assert_allclose(report["actions"][0]["observation"][119:131], [0.04, 0, 0] * 4, atol=1e-6)
        np.testing.assert_allclose(report["actions"][1]["observation"][54:81], plant.commands[0][::-1])
        self.assertEqual(report["faults"], [])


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
        self.assertEqual(report["summary"]["progress_pct"], 50)
        self.assertAlmostEqual(report["summary"]["sim_seconds"], 3 / 60)
        self.assertGreater(report["summary"]["latency_ms"]["p95"], 0)
        self.assertAlmostEqual(report["steps"][-1]["distance_m"], 0.04)


    def test_faults_stop_new_physics_targets_until_the_receivers_allow_recovery(self):
        from deployment.ros2.sim2sim import run_episode

        for fault, stream, reason in (
            ("stale", "tool", "stale"), ("lost", "tool", "tracking_lost"),
            ("limit", "target", "joint_limit"), ("feedback_drop", "feedback", "timeout"),
            ("target_drop", "target", "timeout"),
        ):
            with self.subTest(fault=fault):
                plant = RecordedPlant(self.policy, [B] * 20)
                report = run_episode(plant, self.policy, [A], fault=fault)
                self.assertEqual(report["termination"], "fault_probe")
                self.assertIn(("simulation", stream, reason), {
                    (row["node"], row["stream"], row["reason"]) for row in report["faults"]
                })
                self.assertEqual(report["probe"]["commands_during_fault"], 0)
                if fault in ("target_drop", "limit"):
                    self.assertTrue(report["probe"]["inhibited"])
                    self.assertEqual(len(plant.commands), 1)
                if fault in ("lost", "stale"):
                    self.assertEqual(len(plant.commands), 2)
                    np.testing.assert_allclose(report["actions"][-1]["observation"][54:81],
                                               report["steps"][-1]["q"][::-1], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
