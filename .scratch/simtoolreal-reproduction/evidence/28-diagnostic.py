"""用 #13 的两次仿真做不改参数的对照。全部输入和输出仅供离线诊断。"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def record(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def export(folder, name, data):
    path = folder / (name + ".json")
    with path.open("x") as file:
        json.dump(data, file, allow_nan=False)
    return record(path)


def run(root, folder, tool, repeat):
    folder.mkdir()
    trial = root / "validated" / tool
    inputs = {
        "usd": record(root / "asset/m6s.usdc"),
        "model": record(root / "asset/model.json"),
        "raw": record(trial / "replay.npz"),
        "repeat": record(root / "validated" / repeat / "replay.npz"),
        "tool": record(trial / f"{tool}.urdf"),
    }
    audit = json.loads(Path(__file__).with_name("13-audit.json").read_text())
    for name, path in (
        ("usd", "asset/m6s.usdc"),
        ("model", "asset/model.json"),
        ("raw", f"{tool}/replay.npz"),
        ("repeat", f"{tool}/replay.npz"),
        ("tool", f"{tool}/{tool}.urdf"),
    ):
        assert inputs[name]["sha256"] == audit["sha256"][path]
    ident = {"diagnostic_only": True, "batch_id": "sim13-" + tool, "run_id": "unchanged", "clock": "sim-tick"}
    inputs["batch"] = export(
        folder, "batch", dict(ident, tool_id=tool, task_ids=["grasp"], checkpoint=None, site_signoff=None)
    )
    config = {
        "model": {k: inputs[k]["sha256"] for k in ("usd", "model", "tool")},
        "domain_randomization": {"use_action_delay": False, "force_scale": 0, "torque_scale": 0},
    }
    tick = 16_666_667
    for role, raw in (("reference", "raw"), ("before", "raw"), ("after", "repeat")):
        trace = dict(ident)
        if role != "reference":
            version = inputs[role + "_config"] = export(folder, role + "_config", config)
            trace["config_sha256"] = version["sha256"]
        with np.load(inputs[raw]["path"]) as data:
            assert data["step_dt"] == 1 / 60
            sent = np.arange(len(data["target"])) * tick
            samples = (sent + tick).tolist()
            for group, cols in (("arm", slice(0, 7)), ("hand", slice(7, None))):
                deg = role == "reference" and group == "arm"
                stream = trace[group] = {
                    "names": data["joints"][cols].tolist(),
                    "unit": "deg" if deg else "rad",
                    "request_ns": sent.tolist(),
                    "sent_ns": sent.tolist(),
                    "sample_ns": samples,
                }
                for key, source in (("target", "target"), ("position", "joint"), ("velocity", "velocity")):
                    values = data[source][:, cols].astype(float)
                    stream[key] = (np.rad2deg(values) if deg else values).tolist()
            fingers = np.array([str(p).endswith("_distal") for p in data["contacts"]])
            assert fingers.sum() == 5
            forces = np.linalg.norm(data["normal"][:, fingers].astype(float), axis=2).sum(axis=1)
            trace["contact"] = {
                "sample_ns": samples,
                "active": (forces > 0).tolist(),
                "normal_n": forces.tolist(),
            }
        inputs[role] = export(folder, role, trace)
    # Include pre-contact finger motion as well as arm approach. Exclude the table.
    with np.load(inputs["raw"]["path"]) as data:
        touching = np.any(data["normal"][:, 1:] != 0, axis=(1, 2))
        fit = [samples[0], samples[np.flatnonzero(touching)[0] - 1]]
    plan = dict(
        ident,
        lag_window_ns=fit,
        inputs=inputs,
        sync_error_ns=384,
        feedback_before_send=True,
        retraining="review",
        rationale="Unchanged #13 simulation, no measured hardware or camera data",
        lags_ns=[i * tick for i in range(7)],
    )
    entry = export(folder, "plan", plan)
    output = folder / "report.json"
    subprocess.run(
        [sys.executable, "-m", "deployment.identify", entry["path"], "--output", output], check=True
    )
    report = json.loads(output.read_text())
    assert report["diagnostic_only"] and not report["changes"] and "vision" not in report["reference"]
    arm = report["reference"]["arm"]["joints"]
    assert (
        abs(max(a["tracking_max_rad"] for a in arm.values()) - audit[tool]["max_drive_error_arm_rad"]) < 1e-12
    )
    for role in ("before", "after"):
        assert report[role]["contact"]["residual"]["normal_rmse_n"] == 0
        for group in ("arm", "hand"):
            for axis in report[role][group]["joints"].values():
                assert axis["residual"]["position_rmse_rad"] < 1e-12
                assert axis["residual"]["velocity_rmse_rad_s"] < 1e-12
    print(tool, record(output)["sha256"], report["reference"]["contact"])
    for group in ("arm", "hand"):
        joints = report["reference"][group]["joints"].values()
        print(
            group,
            "tracking_max_rad",
            max(x["tracking_max_rad"] for x in joints),
            "peak_speed_rad_s",
            max(x["peak_speed_rad_s"] for x in joints),
            "lags_ms",
            [x["response_lag_ms"] for x in joints],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issue13", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.issue13, args.output / "eraser", "eraser", "repeat-eraser")
    run(args.issue13, args.output / "screwdriver", "screwdriver", "repeat")
