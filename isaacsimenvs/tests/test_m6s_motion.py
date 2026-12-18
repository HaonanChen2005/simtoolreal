"""Exercise the training telemetry with known SI measurements before episode reset."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from isaacsimenvs.utils.m6s_motion import HullTableDepth, MotionWindow


def tensor(value):
    return SimpleNamespace(torch=torch.as_tensor(value, dtype=torch.float32))


class MotionTrial(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / "motion.jsonl"
        poses = torch.zeros(4, 7)
        poses[:, 6] = 1
        robot = SimpleNamespace(
            joint_names=["thumb", "pinky"],
            data=SimpleNamespace(
                joint_pos=tensor(torch.zeros(4, 2)),
                joint_vel=tensor(torch.zeros(4, 2)),
                joint_pos_limits=tensor([[[-1, 1], [-.698, .698]]] * 4),
                joint_vel_limits=tensor([[1, 2]] * 4),
                body_link_pose_w=tensor(poses.clone().unsqueeze(1)),
            ),
        )
        self.task = SimpleNamespace(
            robot=robot,
            object=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=tensor(poses.clone()),
                                                       root_com_vel_w=tensor(torch.zeros(4, 6)))),
            table=SimpleNamespace(data=SimpleNamespace(root_link_pose_w=tensor(poses.clone()))),
            _cur_targets=torch.zeros(4, 2),
            _frame_counter=450,
            _termination_reasons={"timeout": torch.tensor([False, False, True, True])},
            reset_buf=torch.tensor([True, False, True, True]),
            num_envs=4, step_dt=1 / 60,
        )
        self.depth = HullTableDepth(torch.tensor([0]), torch.tensor([[.1, 0, 0]]), torch.tensor([[.2, .1, .05]] * 4))

    def test_vertex_inside_rotated_table_and_outside_sides(self):
        links = self.task.robot.data.body_link_pose_w.torch
        table = self.task.table.data.root_link_pose_w.torch
        table[:, 0] = links[:, 0, 0] = 13.
        # First hull vertex is 4 mm inside the top. Second misses a side.
        links[:, 0, 2] = .046
        links[1:3, 0, 1] = .12
        # A 90-degree table yaw and link yaw move the same vertex off the short edge.
        table[2, 5:] = 2**-.5
        links[2, 0, 5:] = 2**-.5
        # With the translation reversed, that rotated vertex falls inside the box.
        table[3, 5:] = 2**-.5
        links[3, 0, 5:] = 2**-.5
        links[3, 0, 1] = -.12
        torch.testing.assert_close(self.depth(links, table), torch.tensor([.004, 0., 0., .004]), atol=1e-6, rtol=0.)

    def test_raw_limit_violation_survives_reset_and_group_reduction(self):
        motion = MotionWindow(self.log, self.task.robot, self.depth, block=2, horizon=2)
        self.task.robot.data.joint_pos.torch[3, 1] = -.6
        motion.begin_step(self.task, torch.zeros(4, 2))
        self.task.robot.data.joint_pos.torch[3, 1] = -1.565296
        self.task.robot.data.joint_vel.torch[3, 1] = -7.
        self.task._cur_targets[3, 1] = -.5778
        self.task.robot.data.joint_pos.torch[0, 0] = 1.0000005
        self.task._frame_counter += 1
        rng = torch.random.get_rng_state()
        motion.observe(self.task, torch.zeros(4))
        self.task.robot.data.joint_pos.torch.zero_()
        self.task.robot.data.joint_vel.torch.zero_()
        motion.begin_step(self.task, torch.zeros(4, 2))
        self.task.reset_buf.zero_()
        self.task._termination_reasons["timeout"].zero_()
        self.task._frame_counter += 1
        motion.observe(self.task, torch.zeros(4))
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        record = json.loads(self.log.read_text())
        self.assertEqual((record["epoch"], record["steps"], record["policy_steps"]), (226, 2, 452))
        first, last = record["groups"]
        self.assertEqual((first["joints_outside_1e-6"], first["resets"], first["timeouts"]), (0, 1, 0))
        self.assertEqual((last["joints_outside_1e-6"], last["resets"], last["timeouts"]), (1, 2, 2))
        self.assertEqual(last["world_steps_table_depth_over_1mm"], 4)
        self.assertEqual(last["targets_outside_1e-6"], 0)
        self.assertAlmostEqual(last["max_abs_qd_rad_s"], 7.)
        self.assertAlmostEqual(last["max_qd_excess_rad_s"], 5.)
        worst = last["worst_position"]
        self.assertEqual((worst["row"], worst["joint"], worst["policy_step"]), (3, "pinky", 451))
        self.assertAlmostEqual(worst["outside_rad"], .867296, places=6)
        self.assertAlmostEqual(worst["q_rad"], -1.565296, places=6)
        self.assertAlmostEqual(worst["target_rad"], -.5778, places=6)
        self.assertAlmostEqual(worst["qd_rad_s"], -7.)
        self.assertAlmostEqual(worst["delta_q_per_s"], (-1.565296 + .6) * 60, places=4)
        self.assertAlmostEqual(last["max_abs_delta_q_per_s"], (1.565296 - .6) * 60, places=4)
        self.assertEqual(last["worst_speed"]["joint"], "pinky")
        self.assertAlmostEqual(last["worst_speed"]["qd_rad_s"], -7.)
        self.assertAlmostEqual(last["worst_speed"]["delta_q_per_s"], (-1.565296 + .6) * 60, places=4)

    def test_nonfinite_state_is_recorded_without_serializing_nan(self):
        motion = MotionWindow(self.log, self.task.robot, self.depth, block=2, horizon=2)
        motion.begin_step(self.task, torch.zeros(4, 2))
        self.task.robot.data.joint_pos.torch[2, 1] = torch.nan
        self.task.object.data.root_com_vel_w.torch[0, 0] = torch.inf
        self.task._frame_counter += 1
        with self.assertRaisesRegex(FloatingPointError, "nonfinite"):
            motion.observe(self.task, torch.zeros(4))
        record = json.loads(self.log.read_text())
        self.assertEqual((record["complete"], record["steps"]), (False, 1))
        self.assertEqual(record["groups"][0]["invalid_tool"], 1)
        self.assertEqual(record["groups"][1]["invalid_q"], 1)
        self.assertNotIn("NaN", self.log.read_text())


if __name__ == "__main__":
    unittest.main()
