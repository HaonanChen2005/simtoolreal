"""Bridge the SimToolReal tolerance curriculum to the trainer's IVecEnv."""

from __future__ import annotations

import torch
from isaaclab_rl.rl_games import RlGamesGpuEnv


class M6STrainingEnv(RlGamesGpuEnv):
    """Keep the curriculum while starting new episodes in the new scene."""

    resume_at_episode_boundary = True
    _resume_successes = None

    @property
    def success_tolerance(self):
        return self.env.unwrapped._current_success_tolerance

    def physics_usage(self):
        """Sample the latest completed solver step, without changing PhysX capacities."""
        scene = self.env.unwrapped.scene
        if not hasattr(scene, "stage_id"):
            return None
        import warp as wp
        from omni.physx import get_physx_statistics_interface
        from omni.physx.bindings._physx import PhysicsSceneStats
        from pxr import PhysicsSchemaTools

        stats = PhysicsSceneStats()
        path = PhysicsSchemaTools.sdfPathToInt(scene.physics_scene_path)
        if not get_physx_statistics_interface().get_physx_scene_statistics(scene.stage_id, path, stats):
            return None
        fields = (
            "gpu_mem_heap", "gpu_mem_heap_articulation", "gpu_mem_heap_broadphase",
            "gpu_mem_heap_narrowphase", "gpu_mem_heap_other", "gpu_mem_heap_simulation",
            "gpu_mem_heap_simulation_articulation", "gpu_mem_heap_solver", "gpu_mem_collision_stack_size",
            "gpu_mem_temp_buffer_capacity", "gpu_mem_rigid_contact_count", "gpu_mem_rigid_patch_count",
            "gpu_mem_found_lost_pairs", "gpu_mem_found_lost_aggregate_pairs", "gpu_mem_total_aggregate_pairs",
            "nb_aggregates", "nb_active_constraints", "nb_discrete_contact_pairs_with_contacts",
            "nb_articulations", "peak_constraint_memory", "required_contact_constraint_memory",
        )
        result = {name: getattr(stats, name) for name in fields}
        device = self.env.unwrapped.device
        if wp.is_mempool_enabled(device):
            result["pool_used"] = wp.get_mempool_used_mem_current(device)
            result["pool_used_high"] = wp.get_mempool_used_mem_high(device)
            result["pool_release_threshold"] = wp.get_mempool_release_threshold(device)
        return result

    def _curriculum_config(self):
        task = self.env.unwrapped
        term = task.cfg.termination
        return {
            "version": 1,
            "robot_profile": task.robot_profile.name,
            "num_envs": task.num_envs,
            "criteria": {name: getattr(term, name) for name in (
                "success_tolerance", "target_success_tolerance", "success_steps",
                "force_consecutive_near_goal_steps", "max_consecutive_successes",
                "tolerance_curriculum_interval", "tolerance_curriculum_increment",
                "tolerance_curriculum_success_threshold",
            )},
        }

    def get_env_state(self):
        task = self.env.unwrapped
        return {
            **self._curriculum_config(),
            "policy_steps": task._frame_counter,
            "last_update": task._last_curriculum_update,
            "success_tolerance": task._current_success_tolerance,
            "previous_successes": task._prev_episode_successes.detach().cpu().clone(),
        }

    def set_env_state(self, state):
        task = self.env.unwrapped
        term = task.cfg.termination
        if not isinstance(state, dict) or any(state.get(k) != v for k, v in self._curriculum_config().items()):
            raise ValueError("Missing or incompatible curriculum configuration")
        steps, last = state.get("policy_steps"), state.get("last_update")
        tol = state.get("success_tolerance")
        successes = state.get("previous_successes")
        if (
            type(steps) is not int or type(last) is not int or not 0 <= last <= steps
            or not isinstance(tol, float) or not term.target_success_tolerance <= tol <= term.success_tolerance
            or not isinstance(successes, torch.Tensor) or successes.dtype != torch.long
            or successes.shape != (task.num_envs,) or (successes < 0).any()
            or (term.max_consecutive_successes > 0 and (successes > term.max_consecutive_successes).any())
        ):
            raise ValueError("Invalid curriculum counters, tolerance or completed-episode successes")
        task._frame_counter, task._last_curriculum_update = steps, last
        task._current_success_tolerance = tol
        task._prev_episode_successes.copy_(successes)
        self._resume_successes = task._prev_episode_successes.clone()

    def reset(self):
        obs = super().reset()
        if self._resume_successes is not None:
            # Lab reset records the empty episode in the newly constructed scene.
            self.env.unwrapped._prev_episode_successes.copy_(self._resume_successes)
            self._resume_successes = None
        return obs
