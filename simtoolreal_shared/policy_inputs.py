"""Build deployment inputs in the task frame. No simulator or device imports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial.transform import Rotation

from .observation_layout import observation_layout
from .robot_profile import load_robot_profile
from .task_progress import KEYPOINT_CORNERS, KEYPOINT_SCALE, valid_pose

# Metres in l_wrist and each *_tip_sensor_frame respectively. Each point
# is on the palmar (-Y) face, at the midpoint of the collision mesh X/Z
# bounds. test_policy_inputs recasts the rays against the original meshes.
WUJI_PALM = (-0.005244264379, -0.011949740948, -0.037491810275)
_LONG_FINGER_PAD = (0.000000475440, -0.007279777896, -0.015413288726)
WUJI_PADS = {
    "l_index_finger_distal": _LONG_FINGER_PAD,
    "l_middle_finger_distal": _LONG_FINGER_PAD,
    "l_ring_finger_distal": _LONG_FINGER_PAD,
    "l_thumb_distal": (0.000000563450, -0.009594284832, -0.017434475478),
    "l_pinky_distal": (0.000000475440, -0.006939190317, -0.015438203467),
}


def _vector(values: ArrayLike, size: int, field: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"{field} requires {size} finite values")
    return values


class HandPose(NamedTuple):
    """Palm xyz+xyzw, five pad positions and five vendor tip positions, in metres."""

    palm: np.ndarray
    pads: np.ndarray
    tips: np.ndarray


class WujiPolicyInputs:
    """One M6S left arm with Wuji 2.2. Supply the task-from-base_link pose."""

    def __init__(self, m6s_usd: str | Path, urdf: str | Path, *, base_pose: ArrayLike):
        from yourdfpy import URDF

        self.profile = load_robot_profile("m6s-wuji", m6s_usd=m6s_usd)
        self.layout = observation_layout(self.profile)
        model = json.loads(Path(m6s_usd).resolve().with_name("model.json").read_text())
        if hashlib.sha256(Path(urdf).read_bytes()).hexdigest() != model["sources"]["urdf"]:
            raise ValueError("FK requires the assembly URDF used to build the selected USD")
        self._robot = URDF.load(str(urdf), load_meshes=False)
        if not valid_pose(base_pose):
            raise ValueError("Expected a finite task-from-base pose with a nonzero quaternion")
        self._base = np.eye(4)
        self._base[:3, 3] = base_pose[:3]
        self._base[:3, :3] = Rotation.from_quat(base_pose[3:]).as_matrix()

    def hand_pose(self, q: ArrayLike) -> HandPose:
        """Run URDF FK on one policy-order joint sample in radians."""
        q = _vector(q, len(self.profile.joint_names), "q")
        self._robot.update_cfg(dict(zip(self.profile.joint_names, q, strict=True)))

        def pose(frame):
            return self._base @ self._robot.get_transform(frame)

        wrist = pose("l_wrist")
        palm = np.r_[wrist[:3, :3] @ WUJI_PALM + wrist[:3, 3],
                     Rotation.from_matrix(wrist[:3, :3]).as_quat(canonical=True)]
        pads, tips = [], []
        for body in self.profile.fingertip_bodies:
            tip = body.removesuffix("_distal") + "_tip"
            pad = pose(tip + "_sensor_frame")
            pads.append(pad[:3, :3] @ WUJI_PADS[body] + pad[:3, 3])
            tips.append(pose(tip)[:3, 3])
        return HandPose(palm, np.stack(pads), np.stack(tips))

    def actor(
        self, *, q: ArrayLike, qd: ArrayLike, previous: ArrayLike, object_pose: ArrayLike,
        goal_pose: ArrayLike, box_size_m: ArrayLike,
    ) -> np.ndarray:
        """Return one float32 observation. All poses are task-frame xyz+xyzw.

        Use policy-order radians, radians/s and last absolute target radians.
        Supply the full lengths of the grasp box, centred on the object pose.
        """
        count = len(self.profile.joint_names)
        qd = _vector(qd, count, "qd")
        previous = _vector(previous, count, "previous")
        box_size_m = _vector(box_size_m, 3, "box_size_m")
        if np.any(box_size_m <= 0):
            raise ValueError("Grasp box lengths must be positive")
        if not valid_pose(object_pose) or not valid_pose(goal_pose):
            raise ValueError("Object and goal require finite xyz+xyzw with nonzero quaternions")
        hand = self.hand_pose(q)
        lower, upper = np.asarray(self.profile.lower), np.asarray(self.profile.upper)
        offsets = np.asarray(KEYPOINT_CORNERS) * box_size_m * (KEYPOINT_SCALE * 0.5)
        rotation = Rotation.from_quat(object_pose[3:])
        points = object_pose[:3] + rotation.apply(offsets)
        goal = goal_pose[:3] + Rotation.from_quat(goal_pose[3:]).apply(offsets)
        fields = {
            "joint_pos": 2 * (q - lower) / (upper - lower) - 1,
            "joint_vel": qd,
            "prev_action_targets": previous,
            "palm_pos": hand.palm[:3],
            "palm_rot": hand.palm[3:],
            "object_rot": rotation.as_quat(canonical=True),
            "fingertip_pos_rel_palm": hand.pads - hand.palm[:3],
            "keypoints_rel_palm": points - hand.palm[:3],
            "keypoints_rel_goal": points - goal,
            "object_scales": box_size_m / 0.04,
        }
        obs = np.concatenate([fields[name].reshape(width) for name, width in self.layout.actor.items()])
        if not np.isfinite(obs).all():
            raise ValueError("Non-finite actor observation")
        return obs.clip(-10, 10).astype(np.float32)
