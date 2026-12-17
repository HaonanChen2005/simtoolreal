"""Audit the two aborted e200 runs as diagnostics. This never accepts them as complete trials."""

import csv
import hashlib
import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from dextoolbench.eval_inputs import InputFile
from simtoolreal_shared.robot_profile import load_robot_profile

audit = runpy.run_path(str(Path(__file__).with_name("23-audit.py")))


def inspect(tool, root, old, writer):
    files = {case: InputFile.read(root / tool / (case + ".json"))
             for case in ("selection", "task", "switch", *audit["FAULTS"])}
    records = {case: file.json_object() for case, file in files.items()}
    sel = records.pop("selection")
    prior = json.loads((old / tool / "selection.json").read_text())
    assert sel["run"]["git_commit"] == (root / "commit").read_text().strip()
    assert not sel["run"]["local_changes"] and sel["diagnostic_only"]
    assert sel["policy"] == prior["policy"] and sel["policy"]["epoch"] == 200
    assert sel["goals"] == prior["goals"]
    for name, item in sel["inputs"].items():
        if name == "table_urdf":
            assert item["sha256"] == prior["inputs"][name]["sha256"]
        else:
            assert item == prior["inputs"][name]
        if isinstance(item, dict) and {"path", "sha256"} <= item.keys():
            InputFile.verify(item)
    profile = load_robot_profile("m6s-wuji", m6s_usd=sel["inputs"]["m6s_usd"]["path"])
    drive_error = []
    for name, report in records.items():
        assert report["scope"] == "sim2sim" and report["diagnostic_only"] and report["scenario"] == name
        assert report["selection"]["sha256"] == files["selection"].sha256
        assert report["reset"]["device"] == "cuda:0" and "physx" in report["reset"]["backend"]
        audit["verify_channels"](report)
        drive_error.append(audit["verify_drives"](report, profile))
    task = records["task"]
    assert task["termination"] == "interlock" and task["summary"]["status"] == "aborted"
    assert len(task["steps"]) == 1 + len(task["accepted"])
    fault, = task["faults"]
    assert fault["stamp_ns"] == task["steps"][-1]["stamp_ns"]
    assert "target" not in task["steps"][-1]
    fault_kind, joint = {
        "hammer": ("joint_limit", "l_ring_finger_dip"),
        "eraser": ("following_error", "l_middle_finger_mcp_flex"),
    }[tool]
    assert fault["reason"] == fault_kind
    order = [task["sim_names"].index(name) for name in profile.joint_names]
    feedback = audit["verified_feedback"](task, profile, order)
    last = None
    previous = feedback[0]
    affected = Counter()
    for i, command in enumerate(task["accepted"]):
        act = task["actions"][i]
        assert act["stamp_ns"] == act["tool_ns"] == command["stamp_ns"]
        assert command["name"] == list(profile.joint_names)
        np.testing.assert_array_equal(act["observation"][54:81], previous.astype("f4"))
        a = np.array(act["action"])
        lo, hi = np.asarray(profile.lower), np.asarray(profile.upper)
        raw = lo + 0.5 * (a + 1) * (hi - lo)
        raw[:7] = previous[:7] + 1.5 / 60 * a[:7]
        requested = 0.9 * previous + 0.1 * np.clip(raw, lo, hi)
        audit["verify_bounded_command"](profile, act, command, feedback[i], previous, requested, last)
        previous = np.asarray(command["position"])
        last = dict(stamp_ns=command["stamp_ns"], sent_ns=act["sent_ns"], received_ns=command["received_ns"])
        affected.update(act["limits"].keys())
    end = len(task["accepted"])
    for axis, a, b in [(joint, end - 10, end)] + (
        [("l_thumb_ip", 35, 41)] if tool == "hammer" else [("l_ring_finger_mcp_flex", 0, 3)]
    ):
        k, j = profile.joint_names.index(axis), task["sim_names"].index(axis)
        for i in range(a, b + 1):
            frame = task["steps"][i]
            act = task["actions"][i] if i < len(task["actions"]) else None
            writer.writerow([tool, i, frame["stamp_ns"], axis, frame["q"][j], frame["qd"][j],
                             task["steps"][i - 1]["target"][j] if i else None,
                             act["requested"][k] if act else None, act["bounded"][k] if act else None,
                             frame["target"][j] if "target" in frame else None])
    k = profile.joint_names.index(joint)
    measured = task["steps"][-1]["q"][order[k]]
    if tool == "hammer":
        assert len(task["actions"]) == end and measured < profile.command_lower[k]
    else:
        assert len(task["actions"]) == end + 1
        assert abs(previous[k] - measured) > profile.velocity[k] * 0.1
        assert abs(task["actions"][-1]["bounded"][k] - measured) > profile.velocity[k] * 0.1
    return dict(
        source_sha256={name: file.sha256 for name, file in files.items()},
        summary=task["summary"], failure=fault, limited_commands_by_axis=dict(affected),
        corrected_measurements_by_axis=dict(Counter(e["name"] for e in task["feedback_roundoff"])),
        max_drive_error_rad=max(drive_error), max_sampling_interval_ms=audit["verify_timing"](task),
        switch=audit["verify_arrivals"](records["switch"]),
        probes={key: audit["verify_fault"](records[key], key) for key in audit["FAULTS"]},
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions active")
    root, old, output = map(Path, sys.argv[1:])
    with output.open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["tool", "step", "stamp_ns", "joint", "q", "qd", "previous_drive",
                         "requested", "bounded", "drive_readback"])
        results = {tool: inspect(tool, root, old, writer) for tool in ("hammer", "eraser")}
    results.update(diagnostic_only=True, source=str(root), csv_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    print(json.dumps(results, indent=2, allow_nan=False))
