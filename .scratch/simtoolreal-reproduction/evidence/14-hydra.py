"""Read an actual Isaac Lab Hydra snapshot, without a trainer or a simulation."""

from pathlib import Path
from tempfile import TemporaryDirectory

from hydra.core.hydra_config import HydraConfig
import torch

import isaacsimenvs  # noqa: F401  Register the Gym entry points.
from deployment.tests.test_wuji_sapg import untrained_archive
from deployment.wuji_sapg import WujiSapgPlayer
from isaacsimenvs.utils.hydra_utils import hydra_task_config_with_yaml
from simtoolreal_shared.robot_profile import load_robot_profile


@hydra_task_config_with_yaml("Isaacsimenvs-SimToolReal-Direct-v0", "rl_games_sapg_cfg_entry_point")
def check(env_cfg, agent_cfg):
    usd = env_cfg.assets.m6s_usd
    run = Path(HydraConfig.get().runtime.output_dir)
    cfg = run / ".hydra/config.yaml"
    print("[test] real Hydra snapshot", cfg)
    print("[test] pre-Gym spaces", env_cfg.action_space, env_cfg.observation_space, env_cfg.state_space)
    print("[test] SAPG train actors", agent_cfg["params"]["config"]["num_actors"])
    with TemporaryDirectory(dir=run) as tmp:
        _, _, _, path = untrained_archive(Path(tmp), usd, 1)
        profile = load_robot_profile("m6s-wuji", m6s_usd=usd)
        player = WujiSapgPlayer(cfg, path, profile=profile, group_id=0)
        print("[test] verified spaces", player.num_actions, player.num_observations, player.num_states)
        action = player.get_normalized_action(torch.zeros(1, 134))
        assert action.shape == (1, 27) and action.isfinite().all()
        print("[test] Hydra config and untrained policy forward OK")


if __name__ == "__main__":
    check()
