"""Robot joint contracts shared by the policy, PhysX and offline deployment."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Sequence

KUKA_URDF = "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
KUKA_JOINTS: tuple[str, ...] = (
    "iiwa14_joint_1", "iiwa14_joint_2", "iiwa14_joint_3", "iiwa14_joint_4",
    "iiwa14_joint_5", "iiwa14_joint_6", "iiwa14_joint_7",
    "left_1_thumb_CMC_FE", "left_thumb_CMC_AA", "left_thumb_MCP_FE",
    "left_thumb_MCP_AA", "left_thumb_IP",
    "left_2_index_MCP_FE", "left_index_MCP_AA", "left_index_PIP", "left_index_DIP",
    "left_3_middle_MCP_FE", "left_middle_MCP_AA", "left_middle_PIP", "left_middle_DIP",
    "left_4_ring_MCP_FE", "left_ring_MCP_AA", "left_ring_PIP", "left_ring_DIP",
    "left_5_pinky_CMC", "left_pinky_MCP_FE", "left_pinky_MCP_AA",
    "left_pinky_PIP", "left_pinky_DIP",
)

KUKA_TIPS = (
    "left_index_DP", "left_middle_DP", "left_ring_DP", "left_thumb_DP", "left_pinky_DP",
)

# Labels published by deployment/sharpa_node.py in SDK order.
_SHARPA_FEEDBACK = (
    "Thumb CMC Flexion/Extension",
    "Thumb CMC Abduction/Adduction",
    "Thumb MCP Flexion/Extension",
    "Thumb MCP Abduction/Adduction",
    "Thumb DIP Flexion/Extension",
    "Index MCP Flexion/Extension",
    "Index MCP Abduction/Adduction",
    "Index PIP Flexion/Extension",
    "Index DIP Flexion/Extension",
    "Middle MCP Flexion/Extension",
    "Middle MCP Abduction/Adduction",
    "Middle PIP Flexion/Extension",
    "Middle DIP Flexion/Extension",
    "Ring MCP Flexion/Extension",
    "Ring MCP Abduction/Adduction",
    "Ring PIP Flexion/Extension",
    "Ring DIP Flexion/Extension",
    "Pinky CMC Flexion/Extension",
    "Pinky MCP Flexion/Extension",
    "Pinky MCP Abduction/Adduction",
    "Pinky PIP Flexion/Extension",
    "Pinky DIP Flexion/Extension",
)

_M6S_ARM = tuple(f"Joint{i}_L" for i in range(1, 8))
_WUJI_HAND = ("l_thumb_cmc_flex", "l_thumb_cmc_abd", "l_thumb_mcp", "l_thumb_ip") + tuple(
    f"l_{finger}_{joint}"
    for finger in ("index_finger", "middle_finger", "ring_finger", "pinky")
    for joint in ("mcp_flex", "mcp_abd", "pip", "dip")
)


# Offline handover references, in degrees. These are not site-approved limits.
# Tianji ccs_m6_40.MvKDCfg and Wuji hand2_control.DEGREE_LIMITS (see issue 12).
_M6S_REFERENCE = (
    (-170, 170), (-120, 120), (-170, 170), (-145, 60), (-170, 170), (-60, 60), (-90, 90),
    (-68, 74), (-85, 40), (-60, 90), (-60, 90),
) + ((-60, 90), (-40, 40), (-60, 120), (-60, 90)) * 4

DeviceAxis = int | str
DeviceValues = tuple[tuple[DeviceAxis, float], ...]


class JointOrder(NamedTuple):
    """Gather indices for the last dimension of a joint tensor."""

    to_policy: tuple[int, ...]
    to_sim: tuple[int, ...]


@dataclass(frozen=True)
class RobotProfile:
    """Policy order is arm first, then fingers from thumb to pinky. Angles are radians."""

    name: str
    arm_names: tuple[str, ...]
    hand_names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    velocity: tuple[float, ...]
    command_lower: tuple[float, ...]
    command_upper: tuple[float, ...]
    arm_ids: tuple[DeviceAxis, ...]
    hand_ids: tuple[DeviceAxis, ...]
    arm_unit: str
    palm_body: str
    fingertip_bodies: tuple[str, ...]

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.arm_names + self.hand_names

    def sim_order(self, names: Sequence[str]) -> JointOrder:
        policy = self.joint_names
        if len(names) != len(policy) or set(names) != set(policy):
            raise ValueError(f"{self.name} needs each joint exactly once. Received {names}")
        return JointOrder(
            tuple(names.index(name) for name in policy),
            tuple(policy.index(name) for name in names),
        )

    def validate_sim_limits(
        self, names: Sequence[str], limits: Sequence[Sequence[float]], speed: Sequence[float]
    ) -> JointOrder:
        """Check the loaded articulation in simulation order before the first action."""
        order = self.sim_order(names)
        for idx, name, (lo, hi), vel in zip(order.to_sim, names, limits, speed, strict=True):
            if not (
                math.isclose(lo, self.lower[idx], abs_tol=1e-6)
                and math.isclose(hi, self.upper[idx], abs_tol=1e-6)
                and math.isclose(vel, self.velocity[idx], abs_tol=1e-5)
            ):
                raise ValueError(f"Unexpected simulation limits on {name}: {lo}, {hi} rad, {vel} rad/s")
        return order

    def to_device(self, targets: Sequence[float]) -> tuple[DeviceValues, DeviceValues]:
        """Convert one policy-order position vector to labelled arm and hand commands."""
        targets = tuple(map(float, targets))
        for name, q, lo, hi in zip(self.joint_names, targets, self.command_lower, self.command_upper, strict=True):
            if not lo <= q <= hi:
                raise ValueError(f"{name}: target {q} outside command limits [{lo}, {hi}] rad")
        split = len(self.arm_names)
        arm = targets[:split]
        if self.arm_unit == "deg":
            arm = tuple(map(math.degrees, arm))
        return tuple(zip(self.arm_ids, arm, strict=True)), tuple(zip(self.hand_ids, targets[split:], strict=True))

    def from_device(self, arm: DeviceValues, hand: DeviceValues) -> tuple[float, ...]:
        """Convert labelled positions or velocities to policy order, in rad or rad/s."""
        a, h = dict(arm), dict(hand)
        if self.name == "kuka-sharpa" and set(h) == set(_SHARPA_FEEDBACK):
            h = {key: h[label] for key, label in zip(self.hand_ids, _SHARPA_FEEDBACK, strict=True)}
        for rows, data, ids in ((arm, a, self.arm_ids), (hand, h, self.hand_ids)):
            if len(rows) != len(ids) or set(data) != set(ids):
                raise ValueError(f"Expected one device sample for each joint in {ids}")
            if not all(map(math.isfinite, data.values())):
                raise ValueError("Non-finite device feedback")
        values = tuple(a[key] for key in self.arm_ids)
        if self.arm_unit == "deg":
            values = tuple(map(math.radians, values))
        return values + tuple(h[key] for key in self.hand_ids)


def load_robot_profile(
    name: str, *, robot_urdf: str | Path = KUKA_URDF, m6s_usd: str | Path = ""
) -> RobotProfile:
    if name == "m6s-wuji":
        if not m6s_usd or not Path(m6s_usd).is_file():
            raise ValueError(f"m6s_usd must point to the installed robot USD, got {m6s_usd!r}")
        arm, hand = _M6S_ARM, _WUJI_HAND
        model = Path(m6s_usd).resolve(strict=True).with_name("model.json")
        limits = json.loads(model.read_text())["joints"]
        # SDK A (left), then Wuji Hand 2 NIDs. Each fifth slot is reserved.
        arm_ids = tuple(range(1, 8))
        hand_ids = tuple(5 * finger + joint for finger in range(5) for joint in range(1, 5))
        arm_unit = "deg"
        palm_body = "Link7_L"
        fingertip_bodies = (
            "l_index_finger_distal", "l_middle_finger_distal", "l_ring_finger_distal",
            "l_thumb_distal", "l_pinky_distal",
        )
    elif name == "kuka-sharpa":
        arm, hand = KUKA_JOINTS[:7], KUKA_JOINTS[7:]
        source = Path(__file__).resolve().parents[1] / robot_urdf
        limits = {
            j.get("name"): j.find("limit").attrib
            for j in ET.parse(source).findall("joint[@type='revolute']")
        }
        # This boundary is the original ROS JointState interface, in radians.
        arm_ids = tuple(f"iiwa_joint_{i}" for i in range(1, 8))
        hand_ids = tuple(f"joint_{i}.0" for i in range(len(hand)))
        arm_unit = "rad"
        palm_body = "iiwa14_link_7"
        fingertip_bodies = KUKA_TIPS
    else:
        raise ValueError(f"Unsupported robot profile: {name}")
    if set(limits) != set(arm + hand):
        raise ValueError(f"{name} model has different joints: {set(limits) ^ set(arm + hand)}")
    for joint, row in limits.items():
        if not 0.0 < float(row["velocity"]) < math.inf:
            raise ValueError(f"Invalid velocity limit for {joint}")
        if not -math.inf < float(row["lower"]) < float(row["upper"]) < math.inf:
            raise ValueError(f"Invalid model limits for {joint}")
    lower = tuple(float(limits[j]["lower"]) for j in arm + hand)
    upper = tuple(float(limits[j]["upper"]) for j in arm + hand)
    command_lower, command_upper = lower, upper
    if name == "m6s-wuji":
        # Keep simulated targets in the URDF range. Only device commands must
        # additionally fit the local handover table.
        command_lower = tuple(max(lo, math.radians(a)) for lo, (a, _) in zip(lower, _M6S_REFERENCE, strict=True))
        command_upper = tuple(min(hi, math.radians(b)) for hi, (_, b) in zip(upper, _M6S_REFERENCE, strict=True))
    return RobotProfile(
        name, arm, hand, lower, upper,
        tuple(float(limits[j]["velocity"]) for j in arm + hand),
        command_lower, command_upper,
        arm_ids, hand_ids, arm_unit, palm_body, fingertip_bodies,
    )
