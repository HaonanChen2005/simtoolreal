"""Audit a recorded Sim2Sim deployment. CPU only. No ROS or Kit."""

import json
import sys
from pathlib import Path

import numpy as np


def audit(folder):
    run = json.loads((folder / "selection.json").read_text())
    assert run["scope"] == "sim2sim"
    task = json.loads((folder / "task.json").read_text())
    assert task["termination"] in {"completed", "timeout", "fall", "hand_far"}
    assert not task["faults"]
    assert task["graph"] == task["final_graph"]
    assert task["graph"]["nodes"] == ["goal", "policy", "simulation"]
    namespace = task["namespace"]
    assert task["graph"]["topics"][namespace + "/target"]["subscriptions"] == [namespace + "/simulation"]
    assert task["isolation"]["interfaces"] == ["lo"] and not task["isolation"]["routes"]
    assert task["summary"]["total_goals"] == len(run["goals"])
    assert len(task["steps"]) == len(task["accepted"]) + 1
    names = task["sim_names"]
    assert len(set(names)) == 27
    for i, (step, cmd) in enumerate(zip(task["steps"][:-1], task["accepted"], strict=True)):
        assert step["physics_step"] == 2 * i
        assert step["stamp_ns"] == cmd["stamp_ns"]
        assert step["start_ns"] <= cmd["received_ns"] <= step["applied_ns"]
        expected = [cmd["position"][cmd["name"].index(name)] for name in names]
        np.testing.assert_allclose(expected, step["target"], atol=1e-6, rtol=0)
    poses = np.array([s["q"] for s in task["steps"]])
    assert np.all(np.ptp(poses, axis=0) > 1e-5)
    print(task["summary"])


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
