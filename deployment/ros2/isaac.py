"""Isaac Sim physics adapter. The ROS goal node owns the task sequence."""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from simtoolreal_shared.task_progress import SIMULATION

SEED = 42


def scene_config(inputs):
    from isaacsimenvs.tasks.simtoolreal import m6s_training_cfg

    def fixed_pose(p):
        # The reset config alone uses wxyz. PhysX readback and ROS use xyzw.
        return (*p[:3], p[6], *p[3:6])

    cfg = m6s_training_cfg()
    cfg.seed = SEED
    cfg.scene.num_envs = 1
    cfg.assets.m6s_usd = inputs.m6s_usd.path
    cfg.assets.object_urdf = inputs.object_urdf.path
    cfg.assets.object_scale = inputs.policy_scale
    cfg.assets.table_urdf = inputs.table_urdf.path
    reset = cfg.reset
    reset.reset_position_noise_x = reset.reset_position_noise_y = reset.reset_position_noise_z = 0.0
    reset.reset_dof_pos_random_interval_arm = reset.reset_dof_pos_random_interval_fingers = 0.0
    reset.reset_dof_vel_random_interval = reset.table_reset_z_range = 0.0
    reset.table_reset_z = 0.38
    reset.start_arm_higher = False
    reset.fixed_start_pose = fixed_pose(inputs.start_pose)
    reset.fixed_goal_pose = fixed_pose(inputs.goals[0])
    dr = cfg.domain_randomization
    dr.use_obs_delay = dr.use_action_delay = dr.use_object_state_delay_noise = False
    dr.object_scale_noise_multiplier_range = (1.0, 1.0)
    dr.joint_velocity_obs_noise_std = dr.force_scale = dr.torque_scale = 0.0
    cfg.reward.fixed_size_keypoint_reward = True
    cfg.termination.eval_success_tolerance = SIMULATION.tolerance_m
    cfg.termination.success_steps = 1
    cfg.termination.max_consecutive_successes = len(inputs.goals)
    return cfg


class IsaacPlant:
    """One PhysX scene. Apply an already smoothed simulator-order target for two substeps."""

    def __init__(self, env, selection):
        from dextoolbench.eval_isaacsim import _verify_reset
        from isaacsimenvs.tasks.simtoolreal.m6s.observation import hand_offsets

        self.task = task = env.unwrapped
        profile = selection.policy.profile
        self.joint_names = list(task.robot.joint_names)
        self.origin = task.scene.env_origins[0].tolist()
        self.max_periods = task.max_episode_length
        if (
            task.cfg.decimation != 2
            or not math.isclose(task.physics_dt, 1 / 120)
            or task.sim.physics_manager.handles_decimation()
            or task.robot_profile != profile
            or len(self.joint_names) != 27
        ):
            raise ValueError("Expected the selected 27-axis M6S at 120 Hz, two substeps per target")
        profile.sim_order(self.joint_names)
        backend = list(task.robot.root_view.shared_metatype.dof_names)
        profile.sim_order(backend)
        self.to_sim = [backend.index(name) for name in self.joint_names]
        self.physx = {"joint_names": backend, "substeps": []}
        obs, _ = env.reset(seed=SEED)
        self.reset = _verify_reset(task, obs, selection.inputs, trace_goals=True)
        self.reset.update(
            seed=SEED,
            device=str(task.device),
            physics_dt=task.physics_dt,
            step_dt=task.step_dt,
            backend=type(task.robot).__module__,
            max_periods=self.max_periods,
        )
        base = self.reset["robot_base_pose"]
        wanted = selection.policy.base_pose
        np.testing.assert_allclose(base[:3], wanted[:3], atol=1e-6, rtol=0)
        np.testing.assert_allclose(abs(np.dot(base[3:], wanted[3:])), 1, atol=1e-6, rtol=0)
        self.palm, self.wrist, _, self.tips = hand_offsets(profile, selection.inputs.m6s_usd.path)
        self.bodies = [
            task.robot.body_names.index(name) for name in (profile.palm_body, *profile.fingertip_bodies)
        ]
        # The one normalized warm-up matches the evaluation start. It is not a ROS action.
        before = task.sim.get_physics_step_count()
        _, _, terminated, truncated, _ = env.step(torch.zeros((1, 27), device=task.device))
        if terminated.item() or truncated.item():
            raise RuntimeError("Unexpected termination during warm-up")
        self.start_step = task.sim.get_physics_step_count()
        self.reset["warmup_steps"] = self.start_step - before
        if self.reset["warmup_steps"] != 2:
            raise RuntimeError("Expected exactly two warm-up substeps")

    def sample(self):
        data = self.task.robot.data
        tool = self.task.object.data
        world = tool.root_pos_w.torch[0].tolist() + tool.root_quat_w.torch[0].tolist()
        poses = data.body_link_pose_w.torch[0, self.bodies, :].cpu().numpy()
        rotations = Rotation.from_quat(poses[:, 3:])
        tips = poses[1:, :3] + rotations[1:].apply(self.tips)
        hand_far = bool(np.max(np.linalg.norm(tips - world[:3], axis=1)) > 1.5)
        palm = poses[0, :3] + rotations[0].apply(self.palm) - self.origin
        wrist = (rotations[0] * Rotation.from_quat(self.wrist)).as_quat(canonical=True)
        return {
            "physics_step": self.task.sim.get_physics_step_count() - self.start_step,
            "q": data.joint_pos.torch[0].tolist(),
            "qd": data.joint_vel.torch[0].tolist(),
            "world_tool": world,
            "palm": palm.tolist() + wrist.tolist(),
            "hand_far": hand_far,
        }

    def apply(self, target):
        task = self.task
        command = task.robot.actuators.target_command
        value = torch.tensor([target], dtype=torch.float32, device=task.device)
        command.set_position_index(value=value)
        for substep in range(task.cfg.decimation):
            task.scene.write_data_to_sim()
            task.sim.step(render=False)
            task.scene.update(dt=task.physics_dt)
            step = task.sim.get_physics_step_count() - self.start_step
            # Read the backend drive itself after each substep, independently
            # of the Lab actuator buffer. Warp copies to host synchronously.
            backend = task.robot.root_view.get_dof_position_targets().numpy()[0]
            now = time.monotonic_ns()
            self.physx["substeps"].append({"step": step, "at_ns": now, "target": backend.tolist()})
            if substep == 0 or not np.allclose(backend[self.to_sim], target, rtol=0, atol=1e-6):
                applied = now
                readback = backend[self.to_sim].tolist()
        return applied, readback
