"""SimToolReal task registration.

Registers ``Isaacsimenvs-SimToolReal-Direct-v0`` with the gymnasium registry
for the original task. The dedicated M6S training task loads its own
SimToolRealM6S.yaml profile through the registered configuration factory.

Entry points:
- ``env_cfg_entry_point``           → SimToolRealEnvCfg (typed defaults in code)
- ``env_cfg_yaml_entry_point``      → cfg/task/SimToolReal.yaml overlay
- ``rl_games_cfg_entry_point``      → cfg/train/SimToolRealPPO.yaml (baseline)
- ``rl_games_sapg_cfg_entry_point`` → cfg/train/SimToolRealSAPG.yaml (default)
"""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym

from .simtoolreal_env_cfg import SimToolRealEnvCfg

__all__ = ["SimToolRealEnv", "SimToolRealEnvCfg", "m6s_training_cfg"]


def __getattr__(name: str):
    # Config discovery precedes launch_simulation. Loading USD spawners here
    # would bind pxr to a different USD runtime before Kit starts.
    if name == "SimToolRealEnv":
        from .simtoolreal_env import SimToolRealEnv

        return SimToolRealEnv
    raise AttributeError(name)


_CFG_DIR = Path(__file__).resolve().parents[2] / "cfg"

gym.register(
    id="Isaacsimenvs-SimToolReal-Direct-v0",
    entry_point="isaacsimenvs.tasks.simtoolreal.simtoolreal_env:SimToolRealEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.simtoolreal.simtoolreal_env_cfg:SimToolRealEnvCfg",
        "env_cfg_yaml_entry_point": str(_CFG_DIR / "task" / "SimToolReal.yaml"),
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "SimToolRealPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "SimToolRealSAPG.yaml"),
    },
)


def m6s_training_cfg() -> SimToolRealEnvCfg:
    """Load the M6S overlay once, before Gym or the trainer applies overrides."""
    import yaml

    cfg = SimToolRealEnvCfg()
    cfg.from_dict(yaml.safe_load((_CFG_DIR / "task" / "SimToolRealM6S.yaml").read_text()))
    return cfg


gym.register(
    id="Isaacsimenvs-SimToolReal-M6S-Direct-v0",
    entry_point="isaacsimenvs.tasks.simtoolreal.simtoolreal_env:SimToolRealEnv",
    order_enforce=False,
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "isaacsimenvs.tasks.simtoolreal:m6s_training_cfg",
        "rl_games_cfg_entry_point": str(_CFG_DIR / "train" / "SimToolRealPPO.yaml"),
        "rl_games_sapg_cfg_entry_point": str(_CFG_DIR / "train" / "SimToolRealSAPG.yaml"),
    },
)
