"""Policy-step control shared by Isaac Sim and offline deployment."""

from __future__ import annotations

import math

import torch


def joint_targets(
    actions: torch.Tensor,
    previous: torch.Tensor,
    *,
    lower: torch.Tensor,
    upper: torch.Tensor,
    arm_count: int,
    dt: float,
    dof_speed_scale: float,
    arm_moving_average: float,
    hand_moving_average: float,
) -> torch.Tensor:
    """Convert normalized actions to absolute positions in policy order, in radians.

    Supply (batch, joints) actions and previous targets, with (joints,) limits.
    dt is the interval between policy updates, in seconds.
    """
    if (
        actions.ndim != 2 or actions.shape != previous.shape
        or lower.shape != actions.shape[1:] or upper.shape != lower.shape
    ):
        raise ValueError("Expected matching (batch, joints) action and target shapes and (joints,) limits")
    if not 0 < arm_count < actions.shape[-1]:
        raise ValueError("Expected separate arm and hand joint groups")
    if not (0.0 < dt < math.inf and 0.0 <= dof_speed_scale < math.inf):
        raise ValueError("Expected a positive policy interval and a non-negative speed scale")
    if not (0.0 <= arm_moving_average <= 1.0 and 0.0 <= hand_moving_average <= 1.0):
        raise ValueError("Arm and hand moving averages must lie in [0, 1]")
    arm, hand = slice(None, arm_count), slice(arm_count, None)
    raw_arm = previous[:, arm] + dof_speed_scale * dt * actions[:, arm]
    raw_arm = torch.clamp(raw_arm, lower[arm], upper[arm])
    raw_hand = lower[hand] + 0.5 * (actions[:, hand] + 1.0) * (upper[hand] - lower[hand])
    return torch.cat((
        arm_moving_average * raw_arm + (1.0 - arm_moving_average) * previous[:, arm],
        hand_moving_average * raw_hand + (1.0 - hand_moving_average) * previous[:, hand],
    ), dim=-1).clamp(lower, upper)
