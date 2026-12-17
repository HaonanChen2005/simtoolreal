"""Replay issue 13 measurements with an untrained network. No simulator or drivers."""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from deployment.ros2.replay import replay_file
from deployment.tests.test_wuji_sapg import untrained_archive
from simtoolreal_shared.robot_profile import load_robot_profile


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")


def measured(data, tool):
    path = data / tool / "replay.npz"
    asset = path.with_name(tool + ".urdf")
    box = ET.parse(asset).find("link/collision/geometry/box")
    assert box is not None
    grip = box.attrib["size"]
    with np.load(path, allow_pickle=False) as archive:
        x = {key: archive[key] for key in archive.files}
    indices = list(range(1062, 1075))
    assert all(x["phase"][i] == "release" for i in indices)
    samples = []
    for i in indices:
        # Exercise name-based reordering with measured position and velocity.
        feedback = {
            "name": x["joints"][::-1].tolist(),
            "position": x["joint"][i, ::-1].tolist(),
            "velocity": x["velocity"][i, ::-1].tolist(),
        }
        frame = {"at_ms": (i - indices[0]) * float(x["step_dt"]) * 1000, "feedback": feedback}
        if i % 2 == 0:
            frame["tool"] = {"poses": [x["tool"][i].tolist()]}
        samples.append(frame)
    return x, {
        "box_size_m": list(map(float, grip.split())),
        "goals": x["tool"][indices[2::2]].tolist(),
        "samples": samples,
        "tail_ms": 30,
        "source_indices": indices,
        "source": str(path.resolve()),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tool_sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
    }


def audit(x, recording, report, profile, model):
    indices = recording["source_indices"]
    assert not report["faults"], report["faults"]
    assert [g["reached"] for g in report["goals"]] == list(range(7))
    assert report["goals"][-1]["pose"] is None
    errors = []
    wrist = model["frames"]["l_wrist"]
    wrist_body = list(x["body_names"]).index(wrist["body"])
    local = np.array(wrist["body_from_frame"])
    palm = np.array([-0.005244264379, -0.011949740948, -0.037491810275])
    lo, hi = np.asarray(profile.lower), np.asarray(profile.upper)
    previous = x["joint"][indices[0]]
    for i, action, command in zip(indices[:-1], report["actions"], report["accepted"], strict=True):
        assert action["stamp_ns"] == command["stamp_ns"]
        assert action["tool_ns"] - report["epoch_ns"] == round((i - i % 2 - indices[0]) / 60 * 1e9)
        assert command["stamp_ns"] - report["epoch_ns"] == round((i - indices[0]) / 60 * 1e9)
        obs = np.array(action["observation"])
        assert obs.shape == (134,)
        np.testing.assert_allclose(obs[27:54], x["velocity"][i], atol=1e-7)
        np.testing.assert_allclose(obs[54:81], previous, atol=1e-7)
        # Compare FK against actual PhysX readings, independently of yourdfpy.
        body = x["bodies"][i, wrist_body]
        rotation = Rotation.from_quat(body[3:])
        expected = body[:3] + rotation.apply((local @ np.r_[palm, 1])[:3])
        expected_r = rotation * Rotation.from_matrix(local[:3, :3])
        angle = (Rotation.from_quat(obs[84:88]).inv() * expected_r).magnitude()
        position = np.linalg.norm(obs[81:84] - expected)
        np.testing.assert_allclose(obs[131:], np.array(recording["box_size_m"]) / 0.04, atol=1e-6)
        # Independent NumPy implementation of the policy-step command at 60 Hz.
        a = np.array(action["action"])
        raw = lo + (a + 1) * (hi - lo) / 2
        raw[:7] = previous[:7] + 1.5 / 60 * a[:7]
        target = np.clip(0.9 * previous + 0.1 * np.clip(raw, lo, hi), lo, hi)
        received = np.array(command["position"])
        assert command["name"] == list(x["joints"])
        expected_ids = [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24]
        assert [x[0] for x in command["arm_deg"]] == list(range(1, 8))
        assert [x[0] for x in command["hand_rad"]] == expected_ids
        converted = np.r_[np.deg2rad(np.array(command["arm_deg"])[:, 1]), np.array(command["hand_rad"])[:, 1]]
        errors.append(
            (position, angle, np.max(np.abs(target - received)), np.max(np.abs(converted - received)))
        )
        previous = received
    max_errors = np.max(errors, axis=0)
    assert np.all(max_errors < [1e-5, 1e-5, 1e-6, 1e-12]), max_errors
    return dict(
        zip(("palm_m", "wrist_rad", "target_rad", "device_round_trip_rad"), max_errors.tolist(), strict=True)
    )


def inject_faults(run, recording):
    """Fault samples repeat one measured screwdriver state unless explicitly modified."""

    def rows(n):
        return [dict(deepcopy(recording["samples"][0]), at_ms=i * 33) for i in range(n)]

    def check(name, data, expected, reasons, tail=25):
        trace = dict(
            recording, samples=data, tail_ms=tail, source_indices=[recording["source_indices"][0]] * len(data)
        )
        report = run(name, trace)
        assert [x["stamp_ns"] - report["epoch_ns"] for x in report["accepted"]] == [
            round(data[i]["at_ms"] * 1e6) for i in expected
        ], name
        seen = {(x["node"], x["stream"], x["reason"]) for x in report["faults"]}
        assert reasons <= seen, (name, reasons - seen)
        return report

    both = ("policy", "robot")
    data = rows(4)
    data[1]["tool"]["poses"] = []
    del data[2]["tool"]
    result = check("lost-recovered", data, [0, 3], {(node, "tool", "tracking_lost") for node in both})
    assert result["accepted"][0]["position"] == result["accepted"][1]["position"]
    data = rows(4)
    del data[1]["tool"], data[2]["tool"]
    check("missed-camera", data, [0, 1, 3], {(node, "tool", "skew") for node in both})
    data = rows(4)
    data[1]["goal_fault"] = None
    data[2]["goal_fault"] = {"offset_ms": -500}
    check("missed-goal", data, [0, 3], {(node, "goal", "stale") for node in both})
    data = rows(5)
    data[1]["tool"]["offset_ms"] = -500
    data[2]["tool"]["offset_ms"] = 500
    data[3]["tool"]["poses"][0][3:] = [0.0, 0.0, 0.0, 0.0]
    check(
        "bad-tracking",
        data,
        [0, 4],
        {(node, "tool", reason) for node in both for reason in ("stale", "future", "quaternion")},
    )
    data = rows(6)
    data[1]["feedback"]["position"][-1] += 0.3
    data[2]["feedback"]["velocity"][-1] = -4.0
    data[3]["feedback"]["position"][-1] = 3.0
    data[4]["feedback"]["name"][-1] = "Joint2_L"
    check(
        "bad-feedback",
        data,
        [0, 5],
        {
            (node, "feedback", reason)
            for node in both
            for reason in ("feedback_rate", "velocity", "joint_limit", "joint_names")
        },
    )
    data = rows(6)
    for sample in data[1:]:
        del sample["feedback"]
    check("feedback-interrupted", data, [0], {(node, "feedback", "timeout") for node in both})
    check("silent", rows(1), [0], {("robot", "target", "timeout"), ("policy", "tool", "timeout")}, tail=165)
    for first in (0, 1):
        data = rows(7)
        for sample in data[first:-1]:
            sample["target_fault"] = None
        check(
            "target-interrupted-" + str(first),
            data,
            list(range(first)),
            {("robot", "target", "timeout"), ("robot", "target", "inhibited")},
        )
    q = recording["samples"][0]["feedback"]["position"][::-1]
    for failure, fault in (
        ("joint_limit", {"position": [3.01, *q[1:]]}),
        ("target_step", {"position": [q[0] + 0.08, *q[1:]]}),
        ("target_rate", {"position": [q[0] - 0.04, *q[1:]]}),
        ("joint_names", {"name": recording["samples"][0]["feedback"]["name"]}),
        ("stale", {"offset_ms": -300}),
        ("out_of_order", {"offset_ms": -33}),
    ):
        data = rows(3)
        if failure == "target_rate":
            for key in ("tool", "feedback"):
                data[1][key]["offset_ms"] = -23
        data[1]["target_fault"] = fault
        check(
            "target-" + failure, data, [0], {("robot", "target", failure), ("robot", "target", "inhibited")}
        )


def main():
    parser = argparse.ArgumentParser()
    for key in ("usd", "urdf", "data", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    output = args.output
    output.mkdir()
    _, _, config, archive = untrained_archive(output, str(args.usd.resolve()), 1)
    model = json.loads(args.usd.with_name("model.json").read_text())
    profile = load_robot_profile("m6s-wuji", m6s_usd=args.usd)
    summary = {}

    def run(label, recording):
        path = output / (label + ".json")
        dest = output / (label + "-report.json")
        save(path, recording)
        replay_file(path, dest, config=config, checkpoint=archive, urdf=args.urdf, group_id=0)
        report = json.loads(dest.read_text())
        summary[label] = {
            "goals": [x["reached"] for x in report["goals"]],
            "actions": len(report["actions"]),
            "accepted": len(report["accepted"]),
            "reasons": sorted({x["reason"] for x in report["faults"]}),
        }
        summary[label]["dropped"] = len(report["drops"])
        summary[label]["accepted_ms"] = [
            (x["stamp_ns"] - report["epoch_ns"]) / 1e6 for x in report["accepted"]
        ]
        summary[label]["robot_faults"] = [
            [f["stream"], f["reason"], round((f["received_ns"] - report["start_monotonic_ns"]) / 1e6, 2)]
            for f in report["faults"]
            if f["node"] == "robot"
        ]
        print(label, summary[label])
        return report

    for tool in ("eraser", "screwdriver"):
        data, recording = measured(args.data, tool)
        report = run(tool, recording)
        summary[tool]["max_error"] = audit(data, recording, report, profile, model)
        summary[tool]["max_hand_step_rad"] = float(
            np.abs(
                np.diff(
                    np.array(
                        [data["joint"][recording["source_indices"][0]]]
                        + [x["position"] for x in report["accepted"]]
                    )[:, 7:],
                    axis=0,
                )
            ).max()
        )
    inject_faults(run, recording)
    save(output / "summary.json", summary)


if __name__ == "__main__":
    main()
