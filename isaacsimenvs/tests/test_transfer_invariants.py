"""Tier-1 contract test: gym->sim transfer invariants survived the port.

Pins the conventions that make the pretrained Isaac Gym policy transferable
to Isaac Sim, against silent drift (e.g. an Isaac Lab upgrade changing
UrdfConverter or actuator behavior):

  1. Canonical joint order == isaacgymenvs JOINT_NAMES_ISAACGYM (joint
     reordering is the #1 transfer killer).
  2. lab<->canon permutations are mutually inverse bijections.
  3. Per-joint PD stiffness/damping (and hand armature) on the live
     articulation match the canonical tables in scene_utils.
  4. All joint limits match the gym-side Q_LOWER/UPPER_LIMITS tables
     (they parameterize action denormalization, not just clamping).
  5. Arm joints after a noise-free reset equal the training default pose.
  6. The policy sees xyzw rotations and the original 140 observation values.
  7. USD physics flags: contact_offset=0.002, robot gravity disabled,
     self-collisions enabled with adjacent links filtered.

    python isaacsimenvs/tests/test_transfer_invariants.py \\
      --num_envs 2 --num_assets_per_type 1
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from isaacsimenvs.tests.simulation import run_sim_test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=2)
    parser.add_argument("--num_assets_per_type", type=int, default=1)
    run_sim_test(parser, check)


def check(cfg, args) -> None:
    import gymnasium as gym
    import numpy as np
    import torch
    import warp as wp
    import yaml
    from yourdfpy import URDF

    # Gym-side ground truth (pure numpy module, importable without isaacgym).
    from isaacgymenvs.utils.observation_action_utils_sharpa import (
        JOINT_NAMES_ISAACGYM,
        Q_LOWER_LIMITS_np,
        Q_UPPER_LIMITS_np,
        compute_observation,
        unscale,
    )
    from isaacsimenvs.tasks.simtoolreal.utils import scene_utils

    # --- 1. Canonical order matches the gym-side policy order (static) ---
    assert tuple(scene_utils.JOINT_NAMES_CANONICAL) == tuple(JOINT_NAMES_ISAACGYM), (
        "JOINT_NAMES_CANONICAL diverged from isaacgymenvs JOINT_NAMES_ISAACGYM:\n"
        f"sim: {scene_utils.JOINT_NAMES_CANONICAL}\n"
        f"gym: {JOINT_NAMES_ISAACGYM}"
    )
    print("[test] 1. canonical joint order == JOINT_NAMES_ISAACGYM (29 joints)")

    # Noise-free reset so the default arm pose is observable exactly.
    rs = cfg.reset
    rs.reset_dof_pos_random_interval_arm = 0.0
    rs.reset_dof_pos_random_interval_fingers = 0.0
    rs.reset_dof_vel_random_interval = 0.0
    rs.fixed_start_pose = (0.01, -0.02, 0.67, 0.8, 0.2, -0.4, 0.4)
    repo = Path(__file__).resolve().parents[2]
    trajectory = repo / "isaacsimenvs/tasks/simtoolreal/data/simtoolreal_trajectories_n1000_k10_seed0.json"
    rs.fixed_trajectory_file = str(trajectory)
    rs.fixed_trajectory_count = 1
    # Clean obs so the quaternion convention check is exact.
    dr = cfg.domain_randomization
    dr.use_obs_delay = False
    dr.use_action_delay = False
    dr.use_object_state_delay_noise = False
    dr.joint_velocity_obs_noise_std = 0.0

    env = gym.make("Isaacsimenvs-SimToolReal-Direct-v0", cfg=cfg)
    inner = env.unwrapped

    # --- 2. Permutations are mutually inverse bijections ---
    p_c2l = inner._perm_canon_to_lab.cpu().numpy()
    p_l2c = inner._perm_lab_to_canon.cpu().numpy()
    assert sorted(p_c2l.tolist()) == list(range(29)), "canon_to_lab not a bijection"
    assert sorted(p_l2c.tolist()) == list(range(29)), "lab_to_canon not a bijection"
    assert (p_c2l[p_l2c] == np.arange(29)).all(), "permutations are not inverses"
    lab_names = list(inner.robot.data.joint_names)
    for lab_idx, name in enumerate(lab_names):
        assert scene_utils.JOINT_NAMES_CANONICAL[p_l2c.tolist().index(lab_idx)] == name
    print("[test] 2. lab<->canon permutations consistent with live joint names")
    print(f"[test] Lab indices in policy order: {p_l2c.tolist()}")

    # --- 3. PD gains / armature on the live articulation ---
    expected_stiffness = {**scene_utils.ARM_JOINT_STIFFNESS, **scene_utils.HAND_JOINT_STIFFNESS}
    expected_damping = {**scene_utils.ARM_JOINT_DAMPING, **scene_utils.HAND_JOINT_DAMPING}
    checked = 0
    for act_name, actuator in inner.robot.actuators.items():
        joint_names = actuator.joint_names
        stiff = actuator.stiffness[0].detach().cpu().numpy()
        damp = actuator.damping[0].detach().cpu().numpy()
        for j, jname in enumerate(joint_names):
            assert abs(stiff[j] - expected_stiffness[jname]) < 1e-3, (
                f"{act_name}/{jname}: stiffness {stiff[j]} != {expected_stiffness[jname]}"
            )
            assert abs(damp[j] - expected_damping[jname]) < 1e-3, (
                f"{act_name}/{jname}: damping {damp[j]} != {expected_damping[jname]}"
            )
            checked += 1
        if act_name == "hand":
            armature = getattr(actuator, "armature", None)
            if armature is not None:
                arm_np = armature[0].detach().cpu().numpy()
                for j, jname in enumerate(joint_names):
                    expected = scene_utils.HAND_JOINT_ARMATURE[jname]
                    assert abs(arm_np[j] - expected) < 1e-5, (
                        f"hand/{jname}: armature {arm_np[j]} != {expected}"
                    )
    assert checked == 29, f"only {checked}/29 joints covered by actuators"
    print("[test] 3. PD gains/armature match canonical tables on all 29 joints")

    # --- 4. Joint limits match the gym-side tables ---
    lower_canon = inner._joint_lower_canon.detach().cpu().numpy()
    upper_canon = inner._joint_upper_canon.detach().cpu().numpy()
    np.testing.assert_allclose(
        lower_canon, Q_LOWER_LIMITS_np, atol=1e-4,
        err_msg="lower limits diverge from gym Q_LOWER_LIMITS",
    )
    np.testing.assert_allclose(
        upper_canon, Q_UPPER_LIMITS_np, atol=1e-4,
        err_msg="upper limits diverge from gym Q_UPPER_LIMITS",
    )
    print("[test] 4. all joint limits match gym Q_LOWER/UPPER_LIMITS")

    # --- 5. Default arm pose after noise-free reset ---
    obs, _ = env.reset()
    arm_ids = inner._arm_joint_ids
    arm_pos = inner.robot.data.joint_pos.torch[:, arm_ids].cpu().numpy()
    arm_names = [lab_names[i] for i in (arm_ids.tolist() if hasattr(arm_ids, "tolist") else list(arm_ids))]
    expected_pose = np.array([scene_utils.ARM_DEFAULT_JOINT_POS[n] for n in arm_names])
    np.testing.assert_allclose(
        arm_pos, np.tile(expected_pose, (args.num_envs, 1)), atol=1e-3,
        err_msg="arm joints after reset != training default pose",
    )
    print(f"[test] 5. arm reset pose == training default ({expected_pose.round(3).tolist()})")

    # --- 6. Compare with the original task YAML and independent URDF FK. ---
    original = yaml.safe_load((repo / "isaacgymenvs/cfg/task/SimToolReal.yaml").read_text())["env"]
    assert list(cfg.obs.obs_list) == original["obsList"]
    assert list(cfg.obs.state_list) == original["stateList"]
    assert obs["critic"].shape == (args.num_envs, 162)
    start_xyzw = torch.tensor([0.2, -0.4, 0.4, 0.8], device=inner.device)
    torch.testing.assert_close(obs["policy"][:, 94:98], start_xyzw.expand(args.num_envs, -1))
    qw, qx, qy, qz = json.loads(trajectory.read_text())["quat_wxyz"][0][0]
    goal_xyzw = torch.tensor([qx, qy, qz, qw], device=inner.device)
    torch.testing.assert_close(inner.goal_viz.data.root_quat_w.torch, goal_xyzw.expand(args.num_envs, -1))

    urdf = URDF.load(str(repo / cfg.assets.robot_urdf), load_meshes=False)
    lower = np.array([joint.limit.lower for joint in urdf.actuated_joints])
    upper = np.array([joint.limit.upper for joint in urdf.actuated_joints])
    order = [lab_names.index(name) for name in JOINT_NAMES_ISAACGYM]
    for actual, field in (
        (inner.robot.data.joint_effort_limits, "effort"),
        (inner.robot.data.joint_vel_limits, "velocity"),
    ):
        limits = [getattr(joint.limit, field) for joint in urdf.actuated_joints]
        np.testing.assert_allclose(actual.torch[0, order].cpu().numpy(), limits, rtol=1e-5)
    print("[test] URDF effort and velocity limits match all 29 live joints")
    for phase in ("reset", "step"):
        if phase == "step":
            action = torch.linspace(-0.5, 0.5, 29, device=inner.device)
            obs, reward, terminated, truncated, _ = env.step(action.repeat(args.num_envs, 1))
            assert not (terminated | truncated).any()
        poses = []
        for asset in (inner.object, inner.goal_viz):
            pose = asset.data.root_link_pose_w.torch.clone()
            pose[:, :3] -= inner.scene.env_origins
            poses.append(pose.cpu().numpy())
        q = inner.robot.data.joint_pos.torch[:, order].cpu().numpy()
        reference = compute_observation(
            q=q,
            qd=inner.robot.data.joint_vel.torch[:, order].cpu().numpy(),
            prev_action_targets=inner.robot.actuators.target_command.position.torch[:, order].cpu().numpy(),
            object_pose=poses[0],
            goal_object_pose=poses[1],
            object_scales=inner._object_scale_per_env.cpu().numpy(),
            urdf=urdf,
            obs_list=original["obsList"],
        )
        policy = obs["policy"].cpu().numpy()
        # The deployment helper rounds limits to four decimals (e.g. 0.0349
        # vs 0.03491). Training uses the actual URDF limits for normalization.
        rounded_error = np.abs(policy[:, :29] - reference[:, :29]).max()
        reference[:, :29] = unscale(q, lower, upper)
        reference = np.clip(reference, -original["clampAbsObservations"], original["clampAbsObservations"])
        error = np.abs(policy - reference)
        print(
            f"[test] 6. {phase} actor (140), max |sim - gym| = {error.max():.3e}, "
            f"joint normalization with rounded limits = {rounded_error:.3e}"
        )
        np.testing.assert_allclose(policy, reference, atol=1e-4, rtol=0)

        # With delays and noise disabled both networks share the same fields.
        actor, critic = obs["policy"], obs["critic"]
        palm = inner.robot.body_names.index("iiwa14_link_7")
        torch.testing.assert_close(critic[:, :94], actor[:, :94])
        torch.testing.assert_close(critic[:, 94:100], inner.robot.data.body_com_vel_w.torch[:, palm].clamp(-10, 10))
        torch.testing.assert_close(critic[:, 100:104], actor[:, 94:98])
        torch.testing.assert_close(critic[:, 104:110], inner.object.data.root_com_vel_w.torch.clamp(-10, 10))
        torch.testing.assert_close(critic[:, 110:152], actor[:, 98:])
        if phase == "reset":
            assert (critic[:, 152:158] == -1).all()
            assert (critic[:, 158:] == 0).all()
        else:
            assert (critic[:, 152:158] >= 0).all()
            assert (critic[:, [158, 160]] == 0).all()
            torch.testing.assert_close(critic[:, 159], torch.full_like(reward, np.log1p(0.1)))
            torch.testing.assert_close(critic[:, 161], (reward * 0.01).clamp(-10, 10))
    print("[test] critic (162) matches original stateList at reset and after step")

    # --- 7. USD physics flags on the env_0 robot prim ---
    from isaaclab.sim.utils import find_matching_prim_paths, get_current_stage
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = get_current_stage()
    robot_paths = find_matching_prim_paths("/World/envs/env_0/Robot")
    assert robot_paths, "robot prim not found at /World/envs/env_0/Robot"
    robot_prim = stage.GetPrimAtPath(robot_paths[0])

    n_collision = n_rb = n_art = n_filtered = 0
    pads = set()
    xforms = UsdGeom.XformCache()
    for prim in Usd.PrimRange(robot_prim):
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            n_filtered += len(UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets())
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            if "elastomer" in prim.GetName():
                link = prim.GetParent()
                while link and not link.HasAPI(UsdPhysics.RigidBodyAPI):
                    link = link.GetParent()
                name = link.GetName()
                pad = name.removesuffix("_DP") + "_elastomer"
                actual, _ = xforms.ComputeRelativeTransform(prim, link)
                expected = urdf.get_transform(frame_to=pad, frame_from=name)
                np.testing.assert_allclose(np.asarray(actual).T, expected, atol=1e-6, err_msg=pad)
                pads.add(name)
            attr = prim.GetAttribute("physxCollision:contactOffset")
            assert attr and attr.IsValid(), f"no contactOffset on {prim.GetPath()}"
            val = attr.Get()
            assert abs(val - 0.002) < 1e-9, (
                f"{prim.GetPath()}: contactOffset {val} != 0.002"
            )
            n_collision += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            attr = prim.GetAttribute("physxRigidBody:disableGravity")
            assert attr and attr.Get() is True, (
                f"{prim.GetPath()}: robot gravity not disabled"
            )
            n_rb += 1
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            attr = prim.GetAttribute("physxArticulation:enabledSelfCollisions")
            assert attr and attr.Get() is True, (
                f"{prim.GetPath()}: self-collisions not enabled"
            )
            n_art += 1
    expected_shapes = len(ET.parse(repo / cfg.assets.robot_urdf).findall("link/collision"))
    assert pads == set(scene_utils.FINGERTIP_LINK_NAMES)
    assert n_collision == expected_shapes == inner.robot.root_view.max_shapes
    materials = wp.to_torch(inner.robot.root_view.get_material_properties())
    # Each distal phalanx has its own collider plus a fixed elastomer pad.
    fingertip = (materials[:, :, 0] == cfg.assets.finger_tip_friction)
    assert (fingertip.sum(dim=1) == 10).all()
    assert (materials[:, :, 0][~fingertip] == cfg.assets.robot_friction).all()
    torch.testing.assert_close(materials[:, :, 0], materials[:, :, 1])
    assert n_collision > 0 and n_rb > 0 and n_art == 1 and n_filtered > 0, (
        f"missing physics prims: collision={n_collision} rb={n_rb} art={n_art}"
    )
    print(
        f"[test] 7. contact_offset=0.002 on {n_collision} collision prims, "
        f"gravity off on {n_rb} bodies, self-collision on with {n_filtered} filtered targets, "
        "10 fingertip materials per robot"
    )

    print("[test] transfer invariants test OK")
    env.close()


if __name__ == "__main__":
    main()
