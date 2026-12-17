"""Resolve the M6S training task through the same Hydra and Gym entries as train.py."""

from pathlib import Path

import yaml
from hydra.core.hydra_config import HydraConfig
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

from isaacsimenvs.tasks.simtoolreal import SimToolRealEnvCfg
from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml

TASK = "Isaacsimenvs-SimToolReal-M6S-Direct-v0"


@hydra_task_config_with_yaml(TASK, "rl_games_sapg_cfg_entry_point")
def check(cfg, agent):
    direct = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    assert isinstance(direct, SimToolRealEnvCfg)
    assert direct.assets.robot_profile == cfg.assets.robot_profile == "m6s-wuji"
    assert (cfg.action_space, cfg.observation_space, cfg.state_space) == (27, 134, 156)
    assert Path(cfg.assets.m6s_usd).is_file()
    assert not cfg.assets.object_urdf and not cfg.reset.fixed_trajectory_file
    assert cfg.reset.fixed_start_pose is cfg.reset.fixed_goal_pose is None
    assert cfg.scene.num_envs == agent["params"]["config"]["num_actors"] == 24576
    assert agent["params"]["config"]["expl_type"] == "mixed_expl_learn_param"
    shot = Path(HydraConfig.get().runtime.output_dir) / ".hydra" / "config.yaml"
    env = yaml.safe_load(shot.read_text())["env"]
    assert env["assets"]["m6s_usd"] == cfg.assets.m6s_usd
    assert env["assets"]["robot_profile"] == "m6s-wuji"
    assert env["domain_randomization"]["object_scale_noise_multiplier_range"] == [0.9, 1.1]
    assert tuple(direct.domain_randomization.object_scale_noise_multiplier_range) == (0.9, 1.1)
    base = load_cfg_from_registry("Isaacsimenvs-SimToolReal-Direct-v0", "env_cfg_entry_point")
    assert isinstance(base, SimToolRealEnvCfg)
    assert base.assets.robot_profile == "kuka-sharpa"
    # The dedicated M6S scene uses the native PhysX articulation iteration
    # counts. The original KUKA/Sharpa benchmark retains its previous solver.
    for scene, position, velocity in ((direct, 32, 1), (cfg, 32, 1), (base, 8, 0)):
        assert scene.sim.dt == 1 / 120 and scene.decimation == 2
        physics = scene.sim.physics
        assert physics.solver_type == 1 and not physics.solve_articulation_contact_last
        assert physics.min_position_iteration_count == physics.max_position_iteration_count == position
        assert physics.min_velocity_iteration_count == physics.max_velocity_iteration_count == velocity
    saved = env["sim"]["physics"]
    for key in ("min_position_iteration_count", "max_position_iteration_count",
                "min_velocity_iteration_count", "max_velocity_iteration_count"):
        assert saved[key] == getattr(direct.sim.physics, key)
    assert tuple(base.domain_randomization.object_scale_noise_multiplier_range) == (1.0, 1.0)
    dr = env["domain_randomization"]
    assert dr["delay_max_inclusive"] and not base.domain_randomization.delay_max_inclusive
    assert dr["action_delay_max"] == dr["obs_delay_max"] == 3
    assert dr["object_state_delay_max"] == 10
    assert dr["rotation_noise_gaussian"] and not base.domain_randomization.rotation_noise_gaussian
    assert dr["object_state_rotation_noise_degrees"] == 5.0
    assert dr["object_state_xyz_noise_std"] == 0.01
    assert dr["joint_velocity_obs_noise_std"] == 0.1
    assert (dr["force_scale"], dr["torque_scale"]) == (5.0, 0.5)
    assert not dr["wrench_scale_by_mass"] and base.domain_randomization.wrench_scale_by_mass
    assert (base.domain_randomization.force_scale, base.domain_randomization.torque_scale) == (20.0, 2.0)
    for kind in ("force", "torque"):
        assert dr[kind + "_only_when_lifted"] and dr[kind + "_decay"] == 0.0
        assert dr[kind + "_prob_range"] == [0.001, 0.1]
    reset = env["reset"]
    assert direct.reset.tool_pose_attempts == 64 and base.reset.tool_pose_attempts == 0
    assert reset["tool_pose_attempts"] == cfg.reset.tool_pose_attempts
    assert reset["reset_dof_pos_in_radians"] and not base.reset.reset_dof_pos_in_radians
    assert reset["reset_dof_pos_random_interval_arm"] == reset["reset_dof_pos_random_interval_fingers"] == 0.1
    assert reset["reset_position_noise_z"] == 0.0 and base.reset.reset_position_noise_z == 0.02
    assert reset["reset_position_noise_x"] == reset["reset_position_noise_y"] == 0.1
    assert reset["table_reset_z_range"] == 0.01
    assert reset["target_volume_mins"] == [-0.35, -0.1, 0.68]
    assert reset["target_volume_maxs"] == [0.35, 0.2, 1.05]
    assert reset["move_goals_with_table"] and reset["delta_goal_radial"]
    assert not base.reset.move_goals_with_table and not base.reset.delta_goal_radial
    print("[test] SAPG M6S and baseline tasks isolated. Config", shot)


if __name__ == "__main__":
    check()
