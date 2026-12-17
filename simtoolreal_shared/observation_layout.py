"""Ordered environment columns shared by training and deployment, before the SAPG ID."""

from __future__ import annotations

from typing import NamedTuple, Sequence

from .robot_profile import KUKA_JOINTS, KUKA_TIPS, RobotProfile
from .task_progress import KEYPOINT_CORNERS

NUM_JOINTS = len(KUKA_JOINTS)  # default platform
NUM_FINGERTIPS = len(KUKA_TIPS)
NUM_KEYPOINTS = len(KEYPOINT_CORNERS)


def field_sizes(joints: int, fingers: int = NUM_FINGERTIPS) -> dict[str, int]:
    return {
        "joint_pos": joints,
        "joint_vel": joints,
        "prev_action_targets": joints,
        "palm_pos": 3,
        "palm_rot": 4,
        "palm_vel": 6,
        "object_rot": 4,
        "object_vel": 6,
        "fingertip_pos_rel_palm": 3 * fingers,
        "keypoints_rel_palm": 3 * NUM_KEYPOINTS,
        "keypoints_rel_goal": 3 * NUM_KEYPOINTS,
        "object_scales": 3,
        "closest_keypoint_max_dist": 1,
        "closest_fingertip_dist": fingers,
        "lifted_object": 1,
        "progress": 1,
        "successes": 1,
        "reward": 1,
    }


OBS_FIELD_SIZES = field_sizes(NUM_JOINTS)
CRITIC_FIELDS = tuple(OBS_FIELD_SIZES)
ACTOR_FIELDS = (
    "joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot", "object_rot",
    "fingertip_pos_rel_palm", "keypoints_rel_palm", "keypoints_rel_goal", "object_scales",
)


class ObservationLayout(NamedTuple):
    actor: dict[str, int]
    critic: dict[str, int]


def observation_layout(
    profile: RobotProfile,
    actor: Sequence[str] = ACTOR_FIELDS,
    critic: Sequence[str] = CRITIC_FIELDS,
) -> ObservationLayout:
    """Reject silent field changes even if the total number of columns agrees."""
    sizes = field_sizes(len(profile.joint_names), len(profile.fingertip_bodies))
    for role, fields, expected in (("Actor", actor, ACTOR_FIELDS), ("Critic", critic, CRITIC_FIELDS)):
        if profile.name == "m6s-wuji" and tuple(fields) != expected:
            raise ValueError(f"{role} must use {expected} in order, received {fields}")
        if len(set(fields)) != len(fields) or set(fields) - sizes.keys():
            raise ValueError(f"{role} has duplicate or unknown fields: {fields}")
    return ObservationLayout({f: sizes[f] for f in actor}, {f: sizes[f] for f in critic})
