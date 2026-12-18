"""Check the recorded M6S evaluation and isolated deployment against a new training configuration."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def checked(entry):
    path = Path(entry["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    return path


def limits(values, model):
    q = np.array(values)
    assert q.shape[1] == 27 and np.isfinite(q).all()
    lo, hi = np.array([[joint["lower"], joint["upper"]] for joint in model.values()]).T
    err = np.maximum(lo - q, q - hi)
    step, joint = np.unravel_index(err.argmax(), err.shape)
    return {
        "samples": len(q),
        "peak": [int(step), list(model)[joint], float(q[step, joint])],
        "max_rad": float(err.max()),
        "counts": {str(x): int((err > x).sum()) for x in (1e-6, 0.001, 0.01, 0.1)},
    }


def audit(args):
    evaluation = json.loads(args.evaluation.read_text())
    task = json.loads((args.sim2sim / "task.json").read_text())
    selection = json.loads(checked(task["selection"]).read_text())
    env = yaml.safe_load(args.hydra.read_text())["env"]
    physics = env["sim"]["physics"]
    expected = {
        "solverType": "TGS",
        "minPositionIterationCount": physics["min_position_iteration_count"],
        "maxPositionIterationCount": physics["max_position_iteration_count"],
        "minVelocityIterationCount": physics["min_velocity_iteration_count"],
        "maxVelocityIterationCount": physics["max_velocity_iteration_count"],
        "solveArticulationContactLast": physics["solve_articulation_contact_last"],
    }
    assert physics["solver_type"] == 1 and env["scene"]["num_envs"] == 24576
    assert env["sim"]["dt"] == 1 / 120 and env["decimation"] == 2
    assert evaluation["reset"]["physx_scene"] == expected
    assert all(r["physx_scene"] == expected for r in evaluation["resets"])
    assert task["reset"]["physx_scene"] == expected
    assert task["scope"] == "sim2sim" and task["diagnostic_only"]
    assert task["isolation"]["interfaces"] == ["lo"] and not task["isolation"]["routes"]
    assert all(not row["sdk_modules"] and not row["device_files"] for row in task["process_checks"])
    assert task["summary"]["physics_steps"] == len(task["accepted"]) * 2
    assert selection["run"]["git_commit"] == evaluation["run"]["git_commit"]
    assert not selection["run"]["local_changes"] and not evaluation["run"]["local_changes"]
    for key in ("checkpoint", "config", "model", "object_urdf", "m6s_usd", "trajectory", "dataset"):
        assert selection["inputs"][key] == evaluation["inputs"][key]
    assert selection["inputs"]["task"] == evaluation["inputs"]["task"]
    model = json.loads(checked(evaluation["inputs"]["model"]).read_text())["joints"]
    assert list(model) == evaluation["reset"]["robot_joint_names"] == task["reset"]["robot_joint_names"]
    with gzip.open(checked(evaluation["run"]["motion"])) as stream:
        values = [json.loads(r)["q_rad"] for r in stream]
    (trial,) = evaluation["trials"]
    assert len(values) == trial["policy_steps"]
    values.append(trial["terminal_frame"]["q_rad"])
    order = [task["sim_names"].index(name) for name in model]
    feedback = np.array([row["q"] for row in task["steps"]])[:, order]
    return {
        "commit": selection["run"]["git_commit"],
        "task": selection["inputs"]["task"],
        "training_archive": selection["inputs"]["checkpoint"]["sha256"],
        "physx_scene": expected,
        "evaluation": limits(values, model),
        "termination": trial["termination_reason"],
        "sim2sim": limits(feedback, model),
        "sim2sim_termination": task["termination"],
        "accepted": len(task["accepted"]),
        "faults": task["faults"][:2],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hydra", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--sim2sim", type=Path, required=True)
    print(json.dumps(audit(parser.parse_args()), indent=2, allow_nan=False))
