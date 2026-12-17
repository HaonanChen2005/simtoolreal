"""Cross-check public, offline conversions. Never instantiate an SDK client."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

from simtoolreal_shared.robot_profile import load_robot_profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m6s_usd", type=Path, required=True)
    parser.add_argument("--assembly", type=Path, default=Path.home() / "tianji-wuji-ik")
    parser.add_argument("--teleop", type=Path, default=Path.home() / "tianji_tele")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sdk = args.assembly / "tianji/control/src"
    sys.path.insert(0, str(sdk))
    from tianji_control import ArmState

    driver = args.teleop / "dex-teleop-tianji/src"
    hand_file = driver / "wujihandros2/wujihand_driver/wujihand_driver/hand2_control.py"
    hand = runpy.run_path(str(hand_file))  # pure SDK mapping helpers
    reference = json.loads(Path(__file__).with_name("11-runtime.json").read_text())
    for name, expected in reference["sha256"].items():
        assert hashlib.sha256(args.m6s_usd.with_name(name).read_bytes()).hexdigest() == expected
    arm_file = args.teleop / "handover/model_assets_wuji_tianji/tianji_dual_arm/ccs_m6_40.MvKDCfg"
    for path in (
        arm_file,
        sdk / "tianji_control/state.py", sdk / "tianji_control/_native.py",
        hand_file, driver / "teleop_local/teleop_local/gen2.py",
    ):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    robot = load_robot_profile("m6s-wuji", m6s_usd=args.m6s_usd)
    urdf = ET.parse(args.assembly / "models/derived/full/tianji_dual_wuji.urdf")
    names = tuple(
        j.get("name") for j in urdf.findall("joint[@type='revolute']")
        if j.get("name").endswith("_L") or j.get("name").startswith("l_")
    )
    assert robot.joint_names == names
    assert robot.hand_names == hand["names_for"]("left")
    assert [hand["nid_to_index"](nid) for nid in robot.hand_ids] == list(range(20))
    measured = np.array(reference["limits"])
    model = np.array([robot.lower, robot.upper]).T
    observed = measured[list(robot.sim_order(reference["joints"]).to_policy)]
    np.testing.assert_allclose(observed, model, atol=1e-6, rtol=0)
    arm_ranges = [[float(x) for x in line.split(",")[4:6]] for line in arm_file.read_text().splitlines()[1:8]]
    driver_limits = np.vstack([np.radians(arm_ranges), hand["LIMITS"]])
    np.testing.assert_allclose(robot.command_lower, np.maximum(model[:, 0], driver_limits[:, 0]), atol=1e-14)
    np.testing.assert_allclose(robot.command_upper, np.minimum(model[:, 1], driver_limits[:, 1]), atol=1e-14)
    zero = (0.0,) * 7
    maximum_error = 0.0
    for goal in (*np.eye(27) * 0.2, *np.eye(27) * -0.2, robot.command_lower, robot.command_upper):
        a, h = robot.to_device(goal)
        # Synthetic left-arm feedback, validated by the existing seven-axis type.
        vel = -0.5 * np.array(goal)
        state = ArmState(
            1, 0, 0, 0, tuple(q for _, q in a), tuple(np.degrees(vel[:7])), zero,
        ).checked_copy()
        np.testing.assert_allclose(state.position_degrees, np.degrees(goal[:7]))
        arm_data = tuple(enumerate(state.position_degrees, start=1))
        # Pass a reversed NID packet through both the local driver and shared policy interface.
        rows = [SimpleNamespace(nid=nid, position=q, velocity=-0.5 * q, effort=0) for nid, q in h[::-1]]
        np.testing.assert_allclose(hand["map_feedback"](rows)[:, 0], goal[7:])
        np.testing.assert_allclose(hand["map_feedback"](rows)[:, 1], vel[7:])
        speed = robot.from_device(
            tuple(enumerate(state.velocity_degrees_per_second, start=1)), tuple((j.nid, j.velocity) for j in rows),
        )
        np.testing.assert_allclose(speed, vel, rtol=0, atol=1e-14)
        sample = robot.from_device(arm_data, tuple((j.nid, j.position) for j in rows))
        maximum_error = max(maximum_error, float(np.abs(np.array(sample) - goal).max()))
    assert maximum_error < 1e-12
    print("Joint names", names)
    print("Arm axes (degrees)", robot.arm_ids)
    print("Hand NIDs (radians)", robot.hand_ids)
    print("Maximum round-trip error (rad)", maximum_error)
    print("Maximum PhysX vs model limit error (rad)", np.abs(model - observed).max())
    diff = np.abs(model[7:] - hand["LIMITS"])
    print("Max hand URDF vs driver limit difference (rad)", diff.max())
    for j, ends in enumerate(model[7:]):
        for k, sign in enumerate((-1, 1)):
            gap = (ends[k] - hand["LIMITS"][j, k]) * sign
            if gap > 0:
                print("Model exceeds local driver table (rad)", robot.hand_names[j], ("lower", "upper")[k], gap)
    print("No hardware or ROS sessions.")


if __name__ == "__main__":
    main()
