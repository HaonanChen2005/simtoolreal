"""Import the verified Tianji + Wuji assembly without changing the source URDF."""

from __future__ import annotations

from pathlib import Path

from .asset import build_m6s_asset

__all__ = ["build_m6s_asset", "m6s_articulation_cfg"]


def m6s_articulation_cfg(usd_path: Path | str, *, prim_path: str = "/World/envs/env_.*/Robot"):
    """Spawn the fixed assembly with the USD position drives and the URDF zero pose."""
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim.spawners.from_files import UsdFileCfg

    return ArticulationCfg(
        prim_path=prim_path,
        spawn=UsdFileCfg(usd_path=str(Path(usd_path).resolve(strict=True))),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["Joint[1-7]_L"], stiffness=None, damping=None),
            "hand": ImplicitActuatorCfg(joint_names_expr=["l_.*"], stiffness=None, damping=None),
        },
    )
