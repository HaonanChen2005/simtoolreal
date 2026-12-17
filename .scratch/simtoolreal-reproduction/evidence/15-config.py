"""Read the effective SAPG environment configuration without launching training."""

from __future__ import annotations

import json
import os

import isaacsimenvs  # noqa: F401  Register the Gym task.
from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml

TASK = os.environ.get("SIMTOOLREAL_TASK", "Isaacsimenvs-SimToolReal-Direct-v0")


@hydra_task_config_with_yaml(TASK, "rl_games_sapg_cfg_entry_point")
def check(env_cfg, agent_cfg):
    assert env_cfg.assets.robot_profile == "m6s-wuji"
    print("[test]", TASK, env_cfg.assets.robot_profile, env_cfg.assets.m6s_usd)
    print("[test] reward", json.dumps(env_cfg.reward.to_dict(), sort_keys=True))
    print("[test] termination", json.dumps(env_cfg.termination.to_dict(), sort_keys=True))
    scale = agent_cfg["params"]["config"]["reward_shaper"]["scale_value"]
    assert scale == 0.01
    print("[test] SAPG scale for learning", scale)
    # Published coefficients (Table I) and the Lab training rule.
    r, t = env_cfg.reward, env_cfg.termination
    assert (r.kuka_actions_penalty_scale, r.hand_actions_penalty_scale) == (0.03, 0.003)
    assert (r.distance_delta_rew_scale, r.lifting_rew_scale, r.lifting_bonus) == (50, 20, 300)
    assert (r.keypoint_rew_scale, r.reach_goal_bonus) == (200, 1000)
    assert r.fixed_size_keypoint_reward and tuple(r.fixed_size) == (0.141, 0.03025, 0.0271)
    assert (r.keypoint_scale, r.lifting_bonus_threshold) == (1.5, 0.15)
    assert (t.success_steps, t.max_consecutive_successes, t.force_consecutive_near_goal_steps) == (10, 50, False)
    assert (t.success_tolerance, t.target_success_tolerance, t.eval_success_tolerance) == (0.075, 0.01, None)
    assert (t.tolerance_curriculum_increment, t.tolerance_curriculum_interval) == (0.9, 3000)
    assert t.tolerance_curriculum_success_threshold == 3


if __name__ == "__main__":
    check()
