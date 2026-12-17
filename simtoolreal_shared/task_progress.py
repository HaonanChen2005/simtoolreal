"""DexToolBench Task Progress, independent of ROS and the simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

KEYPOINT_SCALE = 1.5
FIXED_SIZE_M = (0.141, 0.03025, 0.0271)
KEYPOINT_CORNERS = ((1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1))


def valid_pose(pose: ArrayLike) -> bool:
    """Return whether this xyz+xyzw sample defines a finite rigid pose."""
    values = np.asarray(pose, dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        return False
    norm = float(np.linalg.norm(values[3:]))
    return math.isfinite(norm) and norm > 0.0


def keypoint_distance(
    current: ArrayLike, goal: ArrayLike, *, size_m: ArrayLike = FIXED_SIZE_M
) -> float:
    """Maximum separation of the four corresponding keypoints for two xyz+xyzw poses."""
    from scipy.spatial.transform import Rotation

    poses = np.asarray([current, goal], dtype=np.float64)
    rotations = Rotation.from_quat(poses[:, 3:]).as_matrix()
    offsets = np.array(KEYPOINT_CORNERS) * np.asarray(size_m) * (0.5 * KEYPOINT_SCALE)
    delta = poses[0, :3] - poses[1, :3]
    displacement = delta + offsets @ (rotations[0] - rotations[1]).T
    return float(np.linalg.norm(displacement, axis=1).max())


@dataclass(frozen=True)
class ArrivalRule:
    """Configured tolerances are in metres, before the one evaluation scale."""

    tolerance_m: float
    inclusive: bool

    @property
    def threshold_m(self) -> float:
        return self.tolerance_m * KEYPOINT_SCALE

    def accepts(self, distance_m: float) -> bool:
        if self.inclusive:
            return distance_m <= self.threshold_m
        return distance_m < self.threshold_m


SIMULATION = ArrivalRule(0.01, inclusive=True)
REAL = ArrivalRule(0.02, inclusive=False)


class TaskProgress:
    """Advance by at most one goal for each observed tool pose."""

    def __init__(self, goals: ArrayLike, rule: ArrivalRule):
        self._goals = np.array(goals, dtype=np.float64)
        if self._goals.shape == (0,):
            self._goals = self._goals.reshape(0, 7)
        if self._goals.ndim != 2 or self._goals.shape[1] != 7:
            raise ValueError("Expected goals with shape (K, 7), in xyz+xyzw order")
        if not all(valid_pose(goal) for goal in self._goals):
            raise ValueError("Each goal must be finite with a nonzero quaternion")
        self.rule = rule
        self.goals_reached = 0

    def observe(self, pose: ArrayLike) -> bool:
        if self.goals_reached == len(self._goals) or not valid_pose(pose):
            return False
        distance_m = keypoint_distance(pose, self._goals[self.goals_reached])
        if not self.rule.accepts(distance_m):
            return False
        self.goals_reached += 1
        return True

    @property
    def total_goals(self) -> int:
        return len(self._goals)

    @property
    def progress_pct(self) -> float | None:
        return _progress_pct(self.goals_reached, self.total_goals)


def _progress_pct(goals_reached: int, total_goals: int) -> float | None:
    return 100.0 * goals_reached / total_goals if total_goals else None


def trial_record(
    *,
    scope: str,
    platform: str,
    checkpoint: str,
    trajectory: str,
    object_category: str,
    object_name: str,
    task_name: str,
    trial: int,
    goals_reached: int,
    total_goals: int,
    elapsed_sec: float | None,
    status: str,
    termination_reason: str,
) -> dict[str, object]:
    """Describe one trial using its final ordered count, before any reset."""
    if scope not in ("regression", "checkpoint", "formal_sim", "real"):
        raise ValueError(f"Unknown evaluation scope: {scope!r}")
    if status not in ("completed", "failed", "aborted", "missing"):
        raise ValueError(f"Unknown trial status: {status!r}")
    if type(trial) is not int or trial <= 0:
        raise ValueError("trial must be a positive integer")
    if type(goals_reached) is not int or type(total_goals) is not int:
        raise ValueError("Goal counts must be integers")
    if not 0 <= goals_reached <= total_goals:
        raise ValueError("Expected 0 <= goals_reached <= total_goals")
    if status == "missing":
        if goals_reached or elapsed_sec is not None:
            raise ValueError("A missing trial has no hits or elapsed time")
    else:
        if not total_goals or (goals_reached == total_goals) != (status == "completed"):
            raise ValueError(f"Goal counts disagree with status {status!r}")
        if (
            elapsed_sec is None
            or isinstance(elapsed_sec, bool)
            or not math.isfinite(elapsed_sec)
            or elapsed_sec < 0
        ):
            raise ValueError("elapsed_sec must be finite and nonnegative")

    identity = {
        "platform": platform,
        "checkpoint": checkpoint,
        "trajectory": trajectory,
        "object_category": object_category,
        "object_name": object_name,
        "task_name": task_name,
        "termination_reason": termination_reason,
    }
    for field, value in identity.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing {field}")

    rule = REAL if scope == "real" else SIMULATION
    return {
        "scope": scope,
        **identity,
        "trial": trial,
        "tolerance_m": rule.tolerance_m,
        "threshold_m": rule.threshold_m,
        "comparison": "<=" if rule.inclusive else "<",
        "keypoint_scale": KEYPOINT_SCALE,
        "goals_reached": goals_reached,
        "total_goals": total_goals,
        "progress_pct": None
        if status == "missing"
        else _progress_pct(goals_reached, total_goals),
        "elapsed_sec": float(elapsed_sec) if elapsed_sec is not None else None,
        "status": status,
    }
