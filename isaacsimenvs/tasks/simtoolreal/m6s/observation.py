"""Locate the observed Wuji surfaces in the merged PhysX links."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simtoolreal_shared.policy_inputs import WUJI_PADS, WUJI_PALM
from simtoolreal_shared.robot_profile import RobotProfile


def hand_offsets(profile: RobotProfile, usd: str):
    """Apply each fixed joint once, at scene setup. Distances are metres."""
    frames = json.loads(Path(usd).resolve().with_name("model.json").read_text())["frames"]

    def transform(body, frame):
        if frames[frame]["body"] != body:
            raise ValueError(f"{frame} is not attached to {body}")
        return np.asarray(frames[frame]["body_from_frame"])

    wrist = transform(profile.palm_body, "l_wrist")
    palm = wrist[:3, :3] @ WUJI_PALM + wrist[:3, 3]
    rotation = Rotation.from_matrix(wrist[:3, :3]).as_quat()
    pads, tips = [], []
    for body in profile.fingertip_bodies:
        tip = body.removesuffix("_distal") + "_tip"
        tips.append(transform(body, tip)[:3, 3])
        sensor = transform(body, tip + "_sensor_frame")
        pads.append(sensor[:3, :3] @ WUJI_PADS[body] + sensor[:3, 3])
    return palm, rotation, np.stack(pads), np.stack(tips)
