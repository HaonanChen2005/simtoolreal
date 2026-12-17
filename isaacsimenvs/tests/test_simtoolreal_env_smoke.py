"""Lightweight env-creation smoke test for SimToolReal.

Build the scene through `gym.make`, check that each tool has a matching
goal, then reset and take zero-action steps with randomization enabled.

    python isaacsimenvs/tests/test_simtoolreal_env_smoke.py \\
      --num_envs 8 --num_assets_per_type 2 --steps 10
"""

from __future__ import annotations

import argparse

from isaacsimenvs.tests.simulation import run_sim_test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--num_assets_per_type", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    run_sim_test(parser, check)


def check(cfg, args) -> None:
    import gymnasium as gym
    import torch
    from isaaclab.sim.utils import find_matching_prim_paths
    from pxr import Usd, UsdGeom, UsdPhysics

    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    inner = env.unwrapped

    object_prims = find_matching_prim_paths("/World/envs/env_.*/Object")
    goal_prims = find_matching_prim_paths("/World/envs/env_.*/GoalViz")
    assert len(object_prims) == args.num_envs, (
        f"Object prims: {len(object_prims)}, expected {args.num_envs}"
    )
    assert len(goal_prims) == args.num_envs, (
        f"GoalViz prims: {len(goal_prims)}, expected {args.num_envs}"
    )
    print(
        f"[smoke] OK — {len(object_prims)} Object + {len(goal_prims)} GoalViz prims"
    )
    # The original importer replaced only collision cylinders with capsules.
    stage = inner.sim.stage
    for path in object_prims:
        prim = stage.GetPrimAtPath(path)
        colliders = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        assert colliders and all(not p.IsA(UsdGeom.Cylinder) for p in colliders), path

    # Diagnostic: all PhysX joint params that could dampen response —
    # stiffness, damping, armature (virtual inertia), friction, effort limit.
    from isaacsimenvs.tasks.simtoolreal.utils.scene_utils import JOINT_NAMES_CANONICAL
    stiffness = inner.robot.data.joint_stiffness.torch[0].cpu().numpy()
    damping = inner.robot.data.joint_damping.torch[0].cpu().numpy()
    armature = inner.robot.data.joint_armature.torch[0].cpu().numpy()
    friction = inner.robot.data.joint_friction_coeff.torch[0].cpu().numpy()
    effort_lim = inner.robot.data.joint_effort_limits.torch[0].cpu().numpy()
    perm = inner._perm_lab_to_canon.cpu().numpy()
    # Dump per-link masses / inertias Isaac Lab sees from the URDF.
    # URDF declares thumb chain masses around 1e-3 kg per link — if
    # PhysX 5 shows e.g. 1 kg per link we've found the inertia inflation
    # that explains the 100x slow PD response.
    masses = inner.robot.data.body_mass.torch[0].cpu().numpy()
    inertias = inner.robot.data.body_inertia.torch[0].cpu().numpy()
    body_names = inner.robot.data.body_names
    print(f"[smoke] Body masses / inertias (all {len(body_names)} bodies):")
    print(f"  {'idx':>3}  {'name':<25s}  {'mass (kg)':>10s}  {'Ixx':>10s}  {'Iyy':>10s}  {'Izz':>10s}")
    for i, name in enumerate(body_names):
        ixx = inertias[i, 0] if inertias.ndim == 2 else inertias[i]
        iyy = inertias[i, 4] if inertias.ndim == 2 and inertias.shape[1] >= 5 else 0
        izz = inertias[i, 8] if inertias.ndim == 2 and inertias.shape[1] >= 9 else 0
        print(f"  [{i:2d}] {name:<25s}  {masses[i]:>10.5f}  {ixx:>10.2e}  {iyy:>10.2e}  {izz:>10.2e}")
    print()
    print("[smoke] PhysX joint parameters (canonical order):")
    print(f"  {'idx':>3}  {'name':<22s}  {'K':>8s}  {'D':>8s}  {'armature':>8s}  {'friction':>8s}  {'effort':>8s}")
    for i in range(29):
        lab_j = perm[i]
        print(
            f"  [{i:2d}] {JOINT_NAMES_CANONICAL[i]:<22s}  "
            f"{stiffness[lab_j]:>8.4f}  {damping[lab_j]:>8.4f}  "
            f"{armature[lab_j]:>8.5f}  {friction[lab_j]:>8.5f}  {effort_lim[lab_j]:>8.4f}"
        )

    obs, _ = env.reset()
    assert obs["policy"].shape == (args.num_envs, 140)
    assert obs["critic"].shape == (args.num_envs, 162)
    assert all(torch.isfinite(t).all() for t in obs.values())
    print(
        f"[smoke] reset → policy obs {obs['policy'].shape}, "
        f"critic obs {obs['critic'].shape}"
    )

    assert inner.action_space.shape == (args.num_envs, 29)
    action = torch.zeros(inner.action_space.shape, device=inner.device)
    for step in range(args.steps):
        obs, reward, terminated, truncated, _ = env.step(action)
        assert all(torch.isfinite(t).all() for t in (*obs.values(), reward)), step
        if step == 0:
            assert not (terminated | truncated).any(), "immediate reset on the first step"
    print(f"[smoke] OK — steps={args.steps}, observations and rewards finite")

    env.close()


if __name__ == "__main__":
    main()
