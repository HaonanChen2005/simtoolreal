"""Observation assembly and step-shared geometry caches for SimToolReal."""

from __future__ import annotations

import math

import torch
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul

from simtoolreal_shared.observation_layout import (
    NUM_FINGERTIPS,
    NUM_JOINTS,
    NUM_KEYPOINTS,
    OBS_FIELD_SIZES,
    field_sizes,
)
from simtoolreal_shared.task_progress import KEYPOINT_CORNERS

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------


# Original KUKA/Sharpa offsets. Wuji uses the installed geometry instead.
PALM_CENTER_OFFSET: tuple[float, float, float] = (-0.0, -0.02, 0.16)

# Shift fingertip body origins to the approximate pad centers.
FINGERTIP_OFFSET: tuple[float, float, float] = (0.02, 0.002, 0.0)


def compute_obs_dim(field_list, num_joints: int = NUM_JOINTS) -> int:
    """Return total tensor dimension for an ordered list of observation fields."""
    sizes = field_sizes(num_joints)
    return sum(sizes[f] for f in field_list)


def _stack_obs_dict(obs_dict: dict[str, torch.Tensor], fields: dict[str, int]) -> torch.Tensor:
    """Check column widths before concatenation. No GPU synchronization."""
    columns = []
    for name, width in fields.items():
        data = obs_dict[name].flatten(1)
        if data.shape[1] != width:
            raise ValueError(f"{name} requires {width} columns, received {data.shape[1]}")
        columns.append(data)
    return torch.cat(columns, dim=-1)


# ----------------------------------------------------------------------------
# Quaternion / keypoint helpers
# ----------------------------------------------------------------------------


def _perturb_quat(q_xyzw: torch.Tensor, degrees: float, gaussian: bool) -> torch.Tensor:
    """Apply random-axis rotation noise to xyzw quaternions."""
    n = q_xyzw.shape[0]
    axis = torch.nn.functional.normalize(
        torch.randn(n, 3, device=q_xyzw.device), dim=-1
    )
    angle = torch.empty(n, device=q_xyzw.device)
    if gaussian:
        angle.normal_(0.0, degrees)
    else:
        angle.uniform_(-degrees, degrees)
    angle *= math.pi / 180.0
    dq = quat_from_angle_axis(angle, axis)
    return quat_mul(dq, q_xyzw)


def _canonical_quat(q: torch.Tensor) -> torch.Tensor:
    """Match SciPy's canonical xyzw even for half turns with w = 0."""
    x, y, z, w = q.unbind(dim=-1)
    first = torch.where(w != 0, w, torch.where(x != 0, x, torch.where(y != 0, y, z)))
    return torch.where(first[:, None] < 0, -q, q)


def _apply_local_offset(
    pos_w: torch.Tensor,
    rot_xyzw: torch.Tensor,
    offset: torch.Tensor,
    batch_shape: tuple[int, ...],
) -> torch.Tensor:
    """Apply one local-frame offset to batched world poses."""
    offset_t = offset.expand(*batch_shape, 3)
    shifted = quat_apply(
        rot_xyzw.reshape(-1, 4), offset_t.reshape(-1, 3)
    ).reshape(*batch_shape, 3)
    return pos_w + shifted


def _rotated_offsets(
    center_rot: torch.Tensor,
    kp_offsets: torch.Tensor,
) -> torch.Tensor:
    """Pair each environment's rotation with all of its keypoints."""
    n_envs, k, _ = kp_offsets.shape
    rot_r = center_rot.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    offsets_r = kp_offsets.reshape(-1, 3)
    return quat_apply(rot_r, offsets_r).reshape(n_envs, k, 3)


def _keypoints_world(
    center_pos: torch.Tensor,    # (N, 3)
    center_rot: torch.Tensor,    # (N, 4) xyzw
    kp_offsets: torch.Tensor,    # (N, K, 3)
) -> torch.Tensor:
    """Rotate + translate object-frame keypoints."""
    return center_pos.unsqueeze(1) + _rotated_offsets(center_rot, kp_offsets)


def _episode_start(env) -> torch.Tensor:
    return (env.episode_length_buf == 0) & (env._successes == 0)


def _sample_delay(
    queue: torch.Tensor,
    values: torch.Tensor,
    env,
    flush: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Push current values into a rolling queue and sample per-env delay."""
    if flush is not None and flush.any():
        queue[flush] = values[flush].unsqueeze(1).expand(-1, queue.shape[1], -1)

    queue = torch.roll(queue, shifts=1, dims=1)
    queue[:, 0, :] = values
    idx = torch.randint(0, queue.shape[1], (env.num_envs,), device=env.device)
    delayed = queue[torch.arange(env.num_envs, device=env.device), idx]
    return queue, delayed


def _canonical_joint_obs(env) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return policy-order joint pos, vel, and previous targets."""
    perm = env._perm_lab_to_canon
    joint_pos_raw = env.robot.data.joint_pos.torch[:, perm]
    joint_pos = (
        2.0 * (joint_pos_raw - env._joint_lower_canon)
        / (env._joint_upper_canon - env._joint_lower_canon)
        - 1.0
    )
    return joint_pos, env.robot.data.joint_vel.torch[:, perm], env._prev_targets[:, perm]


# ----------------------------------------------------------------------------
# Step-shared intermediate values (feeds _get_dones + _get_rewards)
# ----------------------------------------------------------------------------


def compute_intermediate_values(env) -> None:
    """Update shared geometric state for rewards and terminations."""
    from .reward_utils import update_near_goal_steps  # local import to avoid cycle

    rew_cfg = env.cfg.reward
    term_cfg = env.cfg.termination
    env_origins = env.scene.env_origins

    obj_pos = env.object.data.root_pos_w.torch - env_origins
    obj_rot = env.object.data.root_quat_w.torch
    goal_pos = env.goal_viz.data.root_pos_w.torch - env_origins
    goal_rot = env.goal_viz.data.root_quat_w.torch

    ft_pose = env.robot.data.body_link_pose_w.torch[:, env._fingertip_body_ids, :]
    # The original Lab task measures distance from the Sharpa link origins.
    # Wuji has explicit tip frames, distinct from the observed pad surfaces.
    ft_pos = ft_pose[:, :, 0:3] - env_origins.unsqueeze(1)
    if env._tip_offsets is not None:
        ft_pos = _apply_local_offset(
            ft_pos, ft_pose[:, :, 3:7], env._tip_offsets, (env.num_envs, NUM_FINGERTIPS)
        )
    env._curr_fingertip_distances = torch.norm(
        ft_pos - obj_pos.unsqueeze(1), dim=-1
    )  # (N, 5)

    if rew_cfg.fixed_size_keypoint_reward:
        kp_offsets = env._keypoint_offsets_fixed
    else:
        kp_offsets = env._keypoint_offsets

    if term_cfg.eval_success_tolerance is not None:
        # Copy local xyz+xyzw before goal advancement or automatic environment reset.
        env._scored_poses = torch.cat((obj_pos, obj_rot, goal_pos, goal_rot), dim=-1)
        # Adding offsets before subtraction can round an exact 15 mm translation
        # above the inclusive evaluation threshold. Keep training math unchanged.
        offset_delta = _rotated_offsets(obj_rot, kp_offsets) - _rotated_offsets(
            goal_rot, kp_offsets
        )
        kp_delta = (obj_pos - goal_pos)[:, None] + offset_delta
    else:
        obj_kp = _keypoints_world(obj_pos, obj_rot, kp_offsets)
        goal_kp = _keypoints_world(goal_pos, goal_rot, kp_offsets)
        kp_delta = obj_kp - goal_kp
    env._keypoints_max_dist = torch.norm(kp_delta, dim=-1).max(dim=-1).values

    # Legacy -1 sentinel: first observed value becomes closest-so-far.
    sentinel = env._closest_keypoint_max_dist < 0.0
    env._closest_keypoint_max_dist = torch.where(
        sentinel, env._keypoints_max_dist, env._closest_keypoint_max_dist
    )
    sentinel_ft = env._closest_fingertip_dist < 0.0
    env._closest_fingertip_dist = torch.where(
        sentinel_ft, env._curr_fingertip_distances, env._closest_fingertip_dist
    )

    if hasattr(env, "_keypoint_success_tolerance_m"):
        tol = env._keypoint_success_tolerance_m()
    else:
        tol = env.success_tolerance * rew_cfg.keypoint_scale
    env._near_goal = env._keypoints_max_dist <= tol
    env._near_goal_steps = update_near_goal_steps(
        near_goal=env._near_goal,
        near_goal_steps=env._near_goal_steps,
        force_consecutive=term_cfg.force_consecutive_near_goal_steps,
    )
    env._is_success = env._near_goal_steps >= term_cfg.success_steps


# ----------------------------------------------------------------------------
# Observation builder (Phase D)
# ----------------------------------------------------------------------------


def _apply_object_state_dr(env, obj_pos, obj_rot, obj_vel):
    """Apply object-state delay and pose noise."""
    dr = env.cfg.domain_randomization
    state = torch.cat([obj_pos, obj_rot, obj_vel], dim=-1)
    env._object_state_queue, delayed = _sample_delay(
        env._object_state_queue, state, env, flush=_episode_start(env)
    )
    noisy_pos = delayed[:, 0:3] + torch.randn_like(delayed[:, 0:3]) * dr.object_state_xyz_noise_std
    noisy_rot = _perturb_quat(
        delayed[:, 3:7], dr.object_state_rotation_noise_degrees, dr.rotation_noise_gaussian
    )
    noisy_vel = delayed[:, 7:13]
    return noisy_pos, noisy_rot, noisy_vel


def _apply_obs_delay(env, policy_tensor: torch.Tensor) -> torch.Tensor:
    """Apply per-env policy-observation delay."""
    env._obs_queue, delayed = _sample_delay(
        env._obs_queue, policy_tensor, env, flush=_episode_start(env)
    )
    return delayed


def build_observations(env) -> dict[str, torch.Tensor]:
    """Assemble actor-critic observations with obs-side DR."""
    dr = env.cfg.domain_randomization
    env_origins = env.scene.env_origins

    joint_pos, joint_vel, prev_targets_canon = _canonical_joint_obs(env)

    palm_pose = env.robot.data.body_link_pose_w.torch[:, env._palm_body_id, :]
    palm_pos_w = palm_pose[:, 0:3]
    palm_rot = palm_pose[:, 3:7]  # xyzw (Isaac Lab convention)
    palm_vel = env.robot.data.body_com_vel_w.torch[:, env._palm_body_id, :]

    palm_center_pos_w = _apply_local_offset(
        palm_pos_w, palm_rot, env._palm_offset, (env.num_envs,)
    )
    palm_pos = palm_center_pos_w - env_origins
    if env._palm_rotation is not None:
        # The measured palm centre moves with Link7_L. Transport the
        # velocity from its centre of mass without rotating the task axes.
        com = env.robot.data.body_com_pose_b.torch[:, env._palm_body_id, :3]
        lever = quat_apply(palm_rot, env._palm_offset - com)
        omega = palm_vel[:, 3:]
        palm_vel = torch.cat((palm_vel[:, :3] + torch.linalg.cross(omega, lever), omega), dim=1)
        palm_rot = _canonical_quat(quat_mul(palm_rot, env._palm_rotation.expand_as(palm_rot)))

    ft_pose = env.robot.data.body_link_pose_w.torch[:, env._fingertip_body_ids, :]  # (N, 5, 7)
    ft_body_pos_w = ft_pose[:, :, 0:3]
    ft_body_rot_w = ft_pose[:, :, 3:7]  # xyzw

    ft_pos_w = _apply_local_offset(
        ft_body_pos_w,
        ft_body_rot_w,
        env._pad_offsets,
        (env.num_envs, NUM_FINGERTIPS),
    )

    obj_pos = env.object.data.root_pos_w.torch - env_origins
    obj_rot = env.object.data.root_quat_w.torch  # xyzw
    obj_vel = env.object.data.root_com_vel_w.torch

    goal_pos = env.goal_viz.data.root_pos_w.torch - env_origins
    goal_rot = env.goal_viz.data.root_quat_w.torch  # xyzw

    if dr.use_object_state_delay_noise:
        noisy_obj_pos, noisy_obj_rot, noisy_obj_vel = _apply_object_state_dr(
            env, obj_pos, obj_rot, obj_vel
        )
    else:
        noisy_obj_pos, noisy_obj_rot, noisy_obj_vel = obj_pos, obj_rot, obj_vel

    wuji = env.robot_profile.name == "m6s-wuji"
    if wuji:
        obj_rot = _canonical_quat(obj_rot)
        noisy_obj_rot = _canonical_quat(noisy_obj_rot)

    # Both observed poses use the same estimated box. The Wuji critic
    # sees the true box. Keep the original Sharpa critic's scale noise.
    observed_offsets = env._keypoint_offsets * env._object_scale_multiplier.unsqueeze(1)
    critic_offsets = env._keypoint_offsets if wuji else observed_offsets
    obj_kp = _keypoints_world(obj_pos, obj_rot, critic_offsets)
    goal_kp = _keypoints_world(goal_pos, goal_rot, critic_offsets)
    noisy_obj_kp = _keypoints_world(noisy_obj_pos, noisy_obj_rot, observed_offsets)

    # Optional per-env yaw noise on the observed goal (world +Z about goal_pos).
    goal_yaw_obs_noise = getattr(env, "goal_yaw_obs_noise", None)
    if goal_yaw_obs_noise is not None and torch.any(goal_yaw_obs_noise != 0):
        z_axis = torch.tensor(
            [0.0, 0.0, 1.0], device=goal_rot.device, dtype=goal_rot.dtype
        ).unsqueeze(0).expand(env.num_envs, -1)
        yaw_q = quat_from_angle_axis(goal_yaw_obs_noise, z_axis)
        noisy_goal_rot = quat_mul(yaw_q, goal_rot)
        noisy_goal_kp = _keypoints_world(goal_pos, noisy_goal_rot, observed_offsets)
    elif wuji:
        noisy_goal_kp = _keypoints_world(goal_pos, goal_rot, observed_offsets)
    else:
        noisy_goal_kp = goal_kp

    keypoints_rel_palm_clean = obj_kp - palm_pos.unsqueeze(1)
    keypoints_rel_palm_noisy = noisy_obj_kp - palm_pos.unsqueeze(1)
    keypoints_rel_goal_clean = obj_kp - goal_kp
    keypoints_rel_goal_noisy = noisy_obj_kp - noisy_goal_kp

    fingertip_pos_rel_palm = (
        (ft_pos_w - env_origins.unsqueeze(1)) - palm_pos.unsqueeze(1)
    )  # (N, 5, 3)

    object_scales_obs = env._object_scale_per_env * env._object_scale_multiplier

    obs_clean: dict[str, torch.Tensor] = {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "prev_action_targets": prev_targets_canon,
        "palm_pos": palm_pos,
        "palm_rot": palm_rot,
        "palm_vel": palm_vel,
        "object_rot": obj_rot,
        "object_vel": obj_vel,
        "fingertip_pos_rel_palm": fingertip_pos_rel_palm,
        "keypoints_rel_palm": keypoints_rel_palm_clean,
        "keypoints_rel_goal": keypoints_rel_goal_clean,
        "object_scales": env._object_scale_per_env if wuji else object_scales_obs,
        "closest_keypoint_max_dist": env._closest_keypoint_max_dist.unsqueeze(-1),
        "closest_fingertip_dist": env._closest_fingertip_dist,
        "lifted_object": env._lifted_object.float().unsqueeze(-1),
        "progress": torch.log(env.episode_length_buf.float() / 10.0 + 1.0).unsqueeze(-1),
        "successes": torch.log(env._successes.float() + 1.0).unsqueeze(-1),
        "reward": (env.reward_buf * 0.01).unsqueeze(-1),
    }

    obs_noisy = dict(obs_clean)
    obs_noisy["object_scales"] = object_scales_obs
    obs_noisy["object_rot"] = noisy_obj_rot
    obs_noisy["object_vel"] = noisy_obj_vel
    obs_noisy["keypoints_rel_palm"] = keypoints_rel_palm_noisy
    obs_noisy["keypoints_rel_goal"] = keypoints_rel_goal_noisy
    if dr.joint_velocity_obs_noise_std > 0:
        obs_noisy["joint_vel"] = (
            joint_vel + torch.randn_like(joint_vel) * dr.joint_velocity_obs_noise_std
        )

    state_tensor = _stack_obs_dict(obs_clean, env.observation_layout.critic)
    policy_tensor = _stack_obs_dict(obs_noisy, env.observation_layout.actor)

    if dr.use_obs_delay:
        policy_tensor = _apply_obs_delay(env, policy_tensor)

    clip = env.cfg.obs.clamp_abs_observations
    policy_tensor = policy_tensor.clamp(-clip, clip)
    state_tensor = state_tensor.clamp(-clip, clip)

    return {"policy": policy_tensor, "critic": state_tensor}


def _student_proprio_dict(env) -> dict[str, torch.Tensor]:
    joint_pos, joint_vel, prev_targets_canon = _canonical_joint_obs(env)
    return {
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "prev_action_targets": prev_targets_canon,
    }


def _apply_student_tensor_delay(
    env,
    values: torch.Tensor,
    *,
    queue_attr: str,
    delay_max: int,
    enabled: bool,
) -> torch.Tensor:
    if not enabled or delay_max <= 0:
        return values

    flat_values = values.reshape(env.num_envs, -1)
    queue_len = max(1, int(delay_max))
    queue = getattr(env, queue_attr, None)
    expected_shape = (env.num_envs, queue_len, flat_values.shape[-1])
    if (
        queue is None
        or tuple(queue.shape) != expected_shape
        or queue.device != flat_values.device
        or queue.dtype != flat_values.dtype
    ):
        queue = flat_values.unsqueeze(1).expand(-1, queue_len, -1).clone()

    queue, delayed = _sample_delay(
        queue,
        flat_values,
        env,
        flush=_episode_start(env),
    )
    setattr(env, queue_attr, queue)
    return delayed.reshape_as(values)


def _apply_student_bundle_delay(
    env,
    student_obs: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    cfg = env.cfg.student_obs
    if not cfg.use_student_obs_delay or cfg.student_obs_delay_max <= 0:
        return student_obs

    keys = [key for key in ("image", "proprio") if key in student_obs]
    flat_parts = [student_obs[key].reshape(env.num_envs, -1) for key in keys]
    sizes = [part.shape[-1] for part in flat_parts]
    packed = torch.cat(flat_parts, dim=-1)
    delayed = _apply_student_tensor_delay(
        env,
        packed,
        queue_attr="_student_obs_queue",
        delay_max=int(cfg.student_obs_delay_max),
        enabled=True,
    )

    out = dict(student_obs)
    offset = 0
    for key, size in zip(keys, sizes):
        tensor = student_obs[key]
        out[key] = delayed[:, offset : offset + size].reshape_as(tensor)
        offset += size
    return out


def build_student_observations(env) -> dict[str, torch.Tensor]:
    """Assemble optional image/proprio observations for distillation students."""
    cfg = env.cfg.student_obs
    if not cfg.enabled:
        raise RuntimeError(
            "cfg.student_obs.enabled is false; student observations are disabled."
        )

    proprio_fields = tuple(cfg.proprio_list)
    proprio_dict = _student_proprio_dict(env)
    unsupported = [field for field in proprio_fields if field not in proprio_dict]
    if unsupported:
        raise ValueError(
            f"Unsupported cfg.student_obs.proprio_list fields: {unsupported}. "
            f"Supported fields: {sorted(proprio_dict)}."
        )

    if proprio_fields:
        proprio = torch.cat(
            [proprio_dict[field].reshape(env.num_envs, -1) for field in proprio_fields],
            dim=-1,
        )
    else:
        proprio = torch.empty(env.num_envs, 0, device=env.device)

    student_obs = {"proprio": proprio}
    if cfg.image_enabled:
        from .scene_utils import read_student_camera_image

        image = read_student_camera_image(env)
        student_obs["image"] = _apply_student_tensor_delay(
            env,
            image,
            queue_attr="_student_camera_queue",
            delay_max=int(cfg.camera_delay_max),
            enabled=bool(cfg.use_camera_delay),
        )
    return _apply_student_bundle_delay(env, student_obs)


__all__ = [
    "KEYPOINT_CORNERS",
    "NUM_FINGERTIPS",
    "NUM_JOINTS",
    "NUM_KEYPOINTS",
    "OBS_FIELD_SIZES",
    "build_observations",
    "build_student_observations",
    "compute_intermediate_values",
    "compute_obs_dim",
]
