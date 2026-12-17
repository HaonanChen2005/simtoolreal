"""Offline tests of named robot interfaces. No Kit, ROS or SDK connections."""

import json
import os
from pathlib import Path
import unittest

from simtoolreal_shared.robot_profile import load_robot_profile

M6S_USD = os.environ.get("M6S_USD")
ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(M6S_USD, "set M6S_USD to the installed assembly from issue 11")
class TestInstalledRobot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = load_robot_profile("m6s-wuji", m6s_usd=M6S_USD)

    def test_simulation_feedback_follows_policy_order(self):
        record = ROOT / ".scratch/simtoolreal-reproduction/evidence/11-runtime.json"
        actual = json.loads(record.read_text())["joints"]
        order = self.robot.sim_order(actual)
        self.assertEqual(len(order.to_policy), 27)
        self.assertEqual(order.to_policy[7:15], (7, 12, 17, 22, 8, 13, 18, 23))
        self.assertEqual(tuple(actual[i] for i in order.to_policy), self.robot.joint_names)
        self.assertEqual([self.robot.joint_names[i] for i in order.to_sim], actual)
        self.assertEqual(self.robot.arm_names[-1], "Joint7_L")
        self.assertEqual(self.robot.hand_names[-1], "l_pinky_dip")
        self.assertEqual(self.robot.lower[3], -2.5307)
        self.assertEqual(self.robot.upper[13], 2.094)

    def test_unexpected_or_duplicate_simulation_axes_cannot_drive_a_joint(self):
        names = self.robot.joint_names
        for bad in [names + names[:1], names[:-1], names[1:] + ("Joint1_R",)]:
            with self.subTest(names=bad), self.assertRaisesRegex(ValueError, "joint"):
                self.robot.sim_order(bad)

    def test_left_arm_degrees_and_wuji_motor_ids_follow_the_sdk(self):
        pose = [0.0, -0.25, 0.5, -1.5707963267948966, 0.0, 0.25, 0.125]
        pose += [(-1)**i * (i + 1) / 100 for i in range(20)]
        arm, hand = self.robot.to_device(pose)
        self.assertEqual([axis for axis, _ in arm], list(range(1, 8)))
        self.assertEqual(arm[3], (4, -90.0))
        self.assertEqual([nid for nid, _ in hand], [
            1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24,
        ])
        self.assertEqual(hand[4], (6, 0.05))
        self.assertEqual(hand[-1], (24, -0.2))
        for actual, expected in zip(self.robot.from_device(arm[::-1], hand[::-1]), pose, strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_invalid_device_samples_do_not_replace_measured_positions(self):
        arm, hand = self.robot.to_device([0.0] * 27)
        for bad in [hand[:-1], hand + hand[:1], hand[1:] + ((5, 0.1),), hand[1:] + ((1, float("nan")),)]:
            with self.subTest(hand=bad), self.assertRaises(ValueError):
                self.robot.from_device(arm, bad)
        # Preserve out-of-range feedback for fault detection.
        self.assertEqual(self.robot.from_device(arm, hand[1:] + ((1, 1.5),))[7], 1.5)

    def test_device_commands_must_be_finite_and_in_model_limits(self):
        for pose in [self.robot.command_lower, self.robot.command_upper]:
            self.robot.to_device(pose)
        for bad in ([0.0] * 26, [float("nan")] * 27, [0.0] * 3 + [1.05] + [0.0] * 23,
                    [0.0] * 26 + [-1.048]):
            with self.subTest(target=bad), self.assertRaises(ValueError):
                self.robot.to_device(bad)

    def test_mismatched_model_limits_cannot_silently_change_actions(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            asset = Path(tmp) / "m6s.usdc"
            asset.write_bytes(Path(M6S_USD).read_bytes())
            data = json.loads(Path(M6S_USD).with_name("model.json").read_text())
            data["joints"]["Joint4_L"]["lower"] = 1.1
            asset.with_name("model.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Joint4_L"):
                load_robot_profile("m6s-wuji", m6s_usd=asset)

    def test_known_actions_accumulate_arm_and_smooth_absolute_hand_targets(self):
        import torch
        from simtoolreal_shared.joint_control import joint_targets

        # The two episodes start at different arm poses. Thumb flexion has
        # midpoint 0.052 rad. Index abduction has endpoints ±0.698 rad.
        prev = torch.zeros((2, 27), dtype=torch.float64)
        prev[:, 0] = torch.tensor([0.25, -0.25])
        act = torch.zeros_like(prev)
        act[:, 0] = torch.tensor([1.0, -1.0])
        act[:, 12] = torch.tensor([-1.0, 1.0])
        for step in (1, 2):
            prev = joint_targets(
                act, prev, lower=torch.tensor(self.robot.lower, dtype=prev.dtype),
                upper=torch.tensor(self.robot.upper, dtype=prev.dtype), arm_count=7,
                dt=1 / 60, dof_speed_scale=1.5, arm_moving_average=0.1, hand_moving_average=0.5,
            )
            self.assertAlmostEqual(prev[0, 0].item(), [0.2525, 0.255][step - 1])
            self.assertAlmostEqual(prev[1, 0].item(), [-0.2525, -0.255][step - 1])
            self.assertAlmostEqual(prev[0, 7].item(), [0.026, 0.039][step - 1])
            self.assertAlmostEqual(prev[0, 12].item(), [-0.349, -0.5235][step - 1])
            self.assertAlmostEqual(prev[1, 12].item(), [0.349, 0.5235][step - 1])

    def test_arm_delta_is_limited_before_smoothing_and_both_outputs_are_bounded(self):
        import torch
        from simtoolreal_shared.joint_control import joint_targets

        prev = torch.zeros((1, 27), dtype=torch.float64)
        prev[0, 3] = 1.045
        prev[0, 4] = -3.106
        act = torch.zeros_like(prev)
        act[0, 3:5] = torch.tensor([1.0, -1.0])
        act[0, 7:9] = torch.tensor([5.0, -5.0])
        targets = joint_targets(
            act, prev, lower=torch.tensor(self.robot.lower, dtype=prev.dtype),
            upper=torch.tensor(self.robot.upper, dtype=prev.dtype), arm_count=7,
            dt=1 / 60, dof_speed_scale=1.5, arm_moving_average=0.5, hand_moving_average=0.5,
        )
        self.assertAlmostEqual(targets[0, 3].item(), 1.0461)
        self.assertAlmostEqual(targets[0, 4].item(), -3.10635)
        self.assertAlmostEqual(targets[0, 7].item(), 1.291)
        self.assertAlmostEqual(targets[0, 8].item(), -1.484)

    def test_policy_limits_include_the_source_velocity_for_each_joint(self):
        import xml.etree.ElementTree as ET

        source = Path(os.environ.get("M6S_URDF", "~/tianji-wuji-ik/models/derived/full/tianji_dual_wuji.urdf"))
        if not source.expanduser().is_file():
            self.skipTest("set M6S_URDF to the original assembly")
        urdf = ET.parse(source.expanduser())
        for index, joint in enumerate(self.robot.joint_names):
            limit = urdf.find(f"joint[@name='{joint}']/limit")
            self.assertEqual(self.robot.velocity[index], float(limit.get("velocity")), joint)
            self.assertEqual(self.robot.lower[index], float(limit.get("lower")), joint)
            self.assertEqual(self.robot.upper[index], float(limit.get("upper")), joint)

    def test_device_must_respect_both_handover_and_urdf_ranges(self):
        from math import radians

        # The handover reference is tighter than the URDF on arm 1 and
        # thumb abduction. On arm 4 the URDF has the tighter lower bound.
        for index, angle in [(0, radians(171.0)), (8, -1.484), (3, -2.53073)]:
            values = [0.0] * 27
            values[index] = angle
            with self.subTest(joint=index), self.assertRaisesRegex(ValueError, self.robot.joint_names[index]):
                self.robot.to_device(values)

    def test_simulation_limit_mismatch_is_rejected_by_name(self):
        source = ROOT / ".scratch/simtoolreal-reproduction/evidence/11-runtime.json"
        recorded = json.loads(source.read_text())
        limits = recorded["limits"]
        speed = recorded["drives"]["velocity"]
        self.robot.validate_sim_limits(recorded["joints"], limits, speed)
        index = recorded["joints"].index("l_index_finger_pip")
        limits[index][1] = 0.5
        with self.assertRaisesRegex(ValueError, "l_index_finger_pip"):
            self.robot.validate_sim_limits(recorded["joints"], limits, speed)

class TestOriginalRobot(unittest.TestCase):
    def test_kuka_and_sharpa_follow_original_policy_and_ros_commands(self):
        import ast

        def strings(path, key):
            for node in ast.walk(ast.parse((ROOT / path).read_text())):
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == key:
                    return tuple(ast.literal_eval(node.value))
            raise AssertionError(key)

        robot = load_robot_profile("kuka-sharpa")
        self.assertEqual(robot.joint_names, strings(
            "isaacgymenvs/utils/observation_action_utils_sharpa.py", "JOINT_NAMES_ISAACGYM"
        ))
        pose = [0.01 * i for i in range(1, 8)] + [0.02] * 22
        pose[8] = -0.2
        arm, hand = robot.to_device(pose)
        for group, values in [("iiwa_msg", arm), ("sharpa_msg", hand)]:
            keys = strings("deployment/rl_policy_node.py", f"{group}.name")
            self.assertEqual(tuple(axis for axis, _ in values), keys)
        self.assertEqual(arm[0], ("iiwa_joint_1", 0.01))
        self.assertEqual(hand[1], ("joint_1.0", -0.2))
        self.assertEqual(robot.from_device(arm, hand), tuple(pose))
        # The ROS driver reports human-readable names and converts the Sharpa
        # degree readback to radians before publishing.
        labels = strings("deployment/sharpa_node.py", "JOINT_NAMES")
        feedback = tuple(zip(labels, pose[7:], strict=True))
        self.assertEqual(robot.from_device(arm[::-1], feedback[::-1]), tuple(pose))

    def test_config_rejects_wrong_profile_and_missing_asset(self):
        for name, reason in [("m6s", "profile"), ("m6s-wuji", "m6s_usd")]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, reason):
                load_robot_profile(name)

    def test_incompatible_policy_cannot_drive_a_different_robot(self):
        import torch
        from simtoolreal_shared.joint_control import joint_targets

        prev = torch.zeros((2, 29))
        for bad in (torch.zeros(2, 27), torch.zeros(1, 29)):
            with self.subTest(shape=bad.shape), self.assertRaisesRegex(ValueError, "shape"):
                joint_targets(
                    bad, prev, lower=-torch.ones(29), upper=torch.ones(29), arm_count=7,
                    dt=1 / 60, dof_speed_scale=1.5, arm_moving_average=0.1, hand_moving_average=0.1,
                )

    def test_invalid_smoothing_or_timing_cannot_reverse_the_direction(self):
        import torch
        from simtoolreal_shared.joint_control import joint_targets

        settings = dict(
            lower=-torch.ones(29), upper=torch.ones(29), arm_count=7, dt=1 / 60,
            dof_speed_scale=1.5, arm_moving_average=0.1, hand_moving_average=0.1,
        )
        for key, bad in (("dt", 0), ("arm_count", 29), ("dof_speed_scale", -1),
                         ("arm_moving_average", 1.1), ("hand_moving_average", -0.1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                joint_targets(torch.ones(1, 29), torch.zeros(1, 29), **(settings | {key: bad}))


if __name__ == "__main__":
    unittest.main()
