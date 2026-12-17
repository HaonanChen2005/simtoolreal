"""Import the verified Tianji + Wuji assembly without changing the source URDF."""

from __future__ import annotations

from pathlib import Path

from .asset import build_m6s_asset

__all__ = ["build_m6s_asset", "m6s_articulation_cfg"]

# The nominal table approach is 210 mm above the grip centre. Keep the
# standalone asset's assembly reference at zero for import and drive checks.
# Spread the MCP abduction angles to clear adjacent fingers under reset noise.
_TASK_JOINT_POS = {
    "Joint1_L": -1.20859308,
    "Joint2_L": 1.55320253,
    "Joint3_L": -0.03822735,
    "Joint4_L": -1.85663569,
    "Joint5_L": 1.21415639,
    "Joint6_L": 0.07164255,
    "Joint7_L": -0.71639073,
    "l_thumb_cmc_flex": 1.18710946,
    "l_thumb_cmc_abd": -1.14409252,
    "l_thumb_mcp": 0.06353202,
    "l_thumb_ip": 0.91109299,
    "l_index_finger_mcp_flex": 0.60848997,
    "l_index_finger_mcp_abd": -0.20,
    "l_index_finger_pip": 1.09551281,
    "l_index_finger_dip": 0.16259713,
    "l_middle_finger_mcp_flex": 0.74198907,
    "l_middle_finger_mcp_abd": -0.05,
    "l_middle_finger_pip": 1.00985621,
    "l_middle_finger_dip": 0.06405448,
    "l_ring_finger_mcp_flex": 0.69221868,
    "l_ring_finger_mcp_abd": 0.09,
    "l_ring_finger_pip": 0.84807338,
    "l_ring_finger_dip": 0.07474564,
    "l_pinky_mcp_flex": 0.69117661,
    "l_pinky_mcp_abd": 0.26,
    "l_pinky_pip": 0.35097916,
    "l_pinky_dip": 0.63044253,
}


def _check_wrist(usd_path: Path) -> None:
    """The old three-piece forks overlap in the table approach."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    for link, count in (("Link5_L", 9), ("Link7_L", 16)):
        parts = stage.GetPrimAtPath(f"/Robot/{link}/collisions")
        enabled = sum(
            p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            for p in parts.GetChildren()
        ) if parts else 0
        if enabled != count:
            raise ValueError(
                f"Incompatible M6S wrist at {link} ({enabled} colliders, expected {count}). "
                "Rebuild the table approach asset with scripts/build_m6s.py (issue 13)."
            )


def m6s_articulation_cfg(
    usd_path: Path | str, *, prim_path: str = "/World/envs/env_.*/Robot", table_approach: bool = False
):
    """Use the URDF zero pose for import checks or the validated task approach."""
    usd_path = Path(usd_path).resolve(strict=True)
    if table_approach:
        _check_wrist(usd_path)

    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim.spawners.from_files import UsdFileCfg

    cfg = ArticulationCfg(
        prim_path=prim_path,
        spawn=UsdFileCfg(usd_path=str(usd_path)),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["Joint[1-7]_L"], stiffness=None, damping=None),
            "hand": ImplicitActuatorCfg(joint_names_expr=["l_.*"], stiffness=None, damping=None),
        },
    )
    if table_approach:
        cfg.init_state.joint_pos = _TASK_JOINT_POS.copy()
    return cfg
