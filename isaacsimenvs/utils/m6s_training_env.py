"""Bridge the SimToolReal tolerance curriculum to the trainer's IVecEnv."""

from __future__ import annotations

from isaaclab_rl.rl_games import RlGamesGpuEnv

from isaacsimenvs.tasks.simtoolreal.utils.curriculum import capture_curriculum, restore_curriculum


class M6STrainingEnv(RlGamesGpuEnv):
    """Keep the curriculum while starting new episodes in the new scene."""

    resume_at_episode_boundary = True
    _after_resume_reset = None

    @property
    def success_tolerance(self):
        return self.env.unwrapped.success_tolerance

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

    def get_env_state(self):
        return capture_curriculum(self.env.unwrapped)

    def set_env_state(self, state):
        self._after_resume_reset = restore_curriculum(self.env.unwrapped, state)

    def reset(self):
        obs = super().reset()
        if self._after_resume_reset is not None:
            self._after_resume_reset()
            self._after_resume_reset = None
        return obs
