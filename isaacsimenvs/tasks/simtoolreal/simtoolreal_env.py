"""Thin DirectRLEnv wrapper for SimToolReal.

The env owns Isaac Lab hook wiring and state buffers. Task math lives in the
utility modules called from each hook.
"""

from __future__ import annotations

from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
from isaaclab.envs import DirectRLEnv

from simtoolreal_shared.observation_layout import observation_layout
from simtoolreal_shared.robot_profile import load_robot_profile

from .simtoolreal_env_cfg import SimToolRealEnvCfg
from .utils.action_utils import apply_action_pipeline, apply_wrench_dr
from .utils.logging_utils import log_step_metrics
from .utils.obs_utils import (
    build_observations,
    build_student_observations,
    compute_intermediate_values,
)
from .utils.reset_utils import (
    allocate_state_buffers,
    reset_env_state,
    reset_goal_trackers,
)
from .utils.reward_utils import compute_rewards
from .utils.scene_utils import apply_physx_material_properties, setup_scene
from .utils.termination_utils import compute_terminations, update_tolerance_curriculum

if TYPE_CHECKING:
    from isaacsimenvs.utils.m6s_motion import MotionWindow

__all__ = ["SimToolRealEnv", "SimToolRealEnvCfg"]


class SimToolRealEnv(DirectRLEnv):
    cfg: SimToolRealEnvCfg
    training_motion: MotionWindow
    # Allocated once by allocate_state_buffers after the scene is available.
    _is_success: torch.Tensor
    _current_success_tolerance: float
    _frame_counter: int
    _last_curriculum_update: int

    def __init__(
        self, cfg: SimToolRealEnvCfg, render_mode: str | None = None, **kwargs
    ) -> None:
        # Override obs/state space from configured field lists before
        # DirectRLEnv / rl_games observes the configclass.
        self.robot_profile = load_robot_profile(
            cfg.assets.robot_profile, robot_urdf=cfg.assets.robot_urdf, m6s_usd=cfg.assets.m6s_usd
        )
        cfg.action_space = len(self.robot_profile.joint_names)
        self.observation_layout = observation_layout(self.robot_profile, cfg.obs.obs_list, cfg.obs.state_list)
        cfg.observation_space = sum(self.observation_layout.actor.values())
        cfg.state_space = sum(self.observation_layout.critic.values())

        super().__init__(cfg, render_mode, **kwargs)  # runs _setup_scene
        apply_physx_material_properties(self)
        allocate_state_buffers(self)

    def _setup_scene(self) -> None:
        self._assets_dir = TemporaryDirectory(prefix="simtoolreal_assets_")
        setup_scene(self, self._assets_dir.name)

    def close(self) -> None:
        super().close()
        if hasattr(self, "_assets_dir"):
            self._assets_dir.cleanup()

    def _reset_idx(self, env_ids) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        reset_env_state(
            self,
            torch.as_tensor(env_ids, device=self.device, dtype=torch.long),
        )

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if hasattr(self, "training_motion"):
            self.training_motion.begin_step(self, actions)
        apply_action_pipeline(self, actions)
        apply_wrench_dr(self)

    def _apply_action(self) -> None:
        # Called decimation times per policy step; idempotent.
        self.robot.actuators.target_command.set_position_index(value=self._cur_targets)

    @property
    def success_tolerance(self) -> float:
        """Active tolerance in metres, before keypoint scaling."""
        fixed = self.cfg.termination.eval_success_tolerance
        return self._current_success_tolerance if fixed is None else float(fixed)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        update_tolerance_curriculum(self)
        compute_intermediate_values(self)
        return compute_terminations(self)

    def _get_rewards(self) -> torch.Tensor:
        # Lab computes done flags before rewards. Score the old goal before
        # clearing its best distance. Preserve the published KUKA rollout's
        # reset-before-reward convention, including its terminal resampling.
        legacy = self.robot_profile.name == "kuka-sharpa"
        advance = self._is_success if legacy else self._is_success & ~self.reset_buf
        ids = advance.nonzero(as_tuple=False).squeeze(-1)
        if legacy and ids.numel():
            reset_goal_trackers(self, ids)
        reward = compute_rewards(self)
        if not legacy and ids.numel():
            reset_goal_trackers(self, ids)
        log_step_metrics(self)
        if hasattr(self, "training_motion"):
            self.training_motion.observe(self, reward)
        return reward

    def _get_observations(self) -> dict[str, torch.Tensor]:
        return build_observations(self)

    def get_student_obs(self) -> dict[str, torch.Tensor]:
        """Return opt-in student observations for distillation code."""
        return build_student_observations(self)
