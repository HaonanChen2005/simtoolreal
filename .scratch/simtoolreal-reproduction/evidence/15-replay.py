"""Check a Gym reward trace against the recorded motion and independent URDF FK."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from simtoolreal_shared.policy_inputs import WujiPolicyInputs
from simtoolreal_shared.task_progress import keypoint_distance


def progress(distances):
    best = np.minimum.accumulate(distances, axis=0)
    return best, -np.diff(best, axis=0, prepend=best[:1])


def verify(trace, reference, asset, urdf):
    fields = (
        "fingertip_delta_rew", "lifting_rew", "lift_bonus_rew", "keypoint_rew",
        "kuka_actions_penalty", "hand_actions_penalty", "bonus_rew",
    )
    combined = sum(trace[name] for name in fields)
    np.testing.assert_allclose(trace["gym_reward"], combined, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(trace["gym_reward"], trace["total_reward"])
    for name in ("phase", "action", "target", "joint", "velocity", "tool", "normal", "friction"):
        np.testing.assert_array_equal(trace[name], reference[name], err_msg=name)

    # Use the assembly URDF and measured joint angles instead of the USD's
    # merged distal links. Reconstruct both competing fingertip conventions.
    base = trace["bodies"][0, list(trace["body_names"]).index("base_link")]
    inputs = WujiPolicyInputs(asset, urdf, base_pose=base)
    np.testing.assert_array_equal(trace["joints"], inputs.profile.joint_names)
    hands = [inputs.hand_pose(q) for q in trace["joint"]]
    tip = np.stack([h.tips for h in hands])
    pad = np.stack([h.pads for h in hands])
    tool = trace["tool"]
    best_tip, tip_gain = progress(np.linalg.norm(tip - tool[:, None, :3], axis=-1))
    _, pad_gain = progress(np.linalg.norm(pad - tool[:, None, :3], axis=-1))
    errors = [keypoint_distance(t, g) for t, g in zip(tool, trace["goal"], strict=True)]
    best_kp, kp_gain = progress(errors)
    dz = tool[:, 2].astype(float) - trace["start_tool"][2]
    lift = np.flatnonzero(dz > 0.10)[0]
    lifted = np.arange(len(tool)) >= lift
    history = np.column_stack((best_kp, best_tip, lifted))
    np.testing.assert_allclose(trace["critic_history"], history, atol=2e-6, rtol=0)

    qd = trace["velocity"].astype(float)
    expected = {
        "fingertip_delta_rew": np.where(lifted, 0, 50 * tip_gain.sum(axis=1)),
        "lifting_rew": np.where(lifted, 0, 20 * np.maximum(0, dz + 0.05)),
        "lift_bonus_rew": 300 * (np.arange(len(tool)) == lift),
        "keypoint_rew": np.where(lifted, 200 * kp_gain, 0),
        "kuka_actions_penalty": -0.03 * np.linalg.norm(qd[:, :7], ord=1, axis=1),
        "hand_actions_penalty": -0.003 * np.linalg.norm(qd[:, 7:], ord=1, axis=1),
        "bonus_rew": np.zeros(len(tool)),
    }
    assert min(errors) > 0.1125
    print(f"samples={len(tool)}, lift index={lift}, z before/after={tool[lift-1:lift+1, 2]}, d_min={min(errors)}")
    for name, values in expected.items():
        actual = trace[name]
        np.testing.assert_allclose(actual, values, atol=2e-4, rtol=0, err_msg=name)
        print(f"{name} sum={actual.sum(dtype=float):.6f} max_abs_error={np.max(np.abs(actual - values)):.3g}")
    pads = np.where(lifted, 0, 50 * pad_gain.sum(axis=1))
    pad_error = np.max(np.abs(trace["fingertip_delta_rew"] - pads))
    assert pad_error > 0.005, pad_error
    print(f"pad alternative max_abs_error={pad_error:.6g}")
    force = np.linalg.norm(trace["normal"][:, 1:], axis=2).max(axis=1)
    last_contact = np.flatnonzero(force > 0)[-1]
    release = trace["phase"] == "release"
    free = release & (np.arange(len(tool)) > last_contact)
    points = trace["keypoint_rew"]
    print(f"last_robot_normal_index={last_contact} release_keypoint={points[release].sum(dtype=float):.6f} "
          f"after_contact={points[free].sum(dtype=float):.6f} nonzero_indices={np.flatnonzero(free & (points > 0))}")
    print("phase steps", *fields, "gym_reward")
    for name in dict.fromkeys(trace["phase"]):
        mask = trace["phase"] == name
        print(name, mask.sum(), *(f"{trace[key][mask].sum(dtype=float):.6f}" for key in (*fields, "gym_reward")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("trial", "reference", "asset", "urdf"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.trial / "replay.npz") as trace, np.load(args.reference / "replay.npz") as reference:
        verify(dict(trace), reference, args.asset, args.urdf)
