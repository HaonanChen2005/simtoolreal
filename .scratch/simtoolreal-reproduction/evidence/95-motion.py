"""Read-only screening of the original e200 checkpoint observations, including terminal poses."""

import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from simtoolreal_shared.robot_profile import load_robot_profile


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect(root, output):
    runtime = json.loads((root / "13/runtime.json").read_text())
    usd = root / "13/asset/m6s.usdc"
    profile = load_robot_profile("m6s-wuji", m6s_usd=usd)
    for file in (usd, usd.with_name("model.json")):
        assert runtime["sha256"][file.name] == sha(file)
    limits = np.array(runtime["limits"])[list(profile.sim_order(runtime["joints"]).to_policy)]
    model = np.array([profile.lower, profile.upper]).T
    command = np.array([profile.command_lower, profile.command_upper]).T
    speed = np.asarray(profile.velocity)
    with Path(__file__).with_name("20-figure7-v2-trials.csv").open() as f:
        trials = [row for row in csv.DictReader(f) if row["epoch"] == "200"]
    assert len({row["task"] for row in trials}) == len(trials) == 24
    table = {}
    windows = []
    peak_actor_error = 0.0
    counts = Counter()
    examples = {}
    checkpoint = "afcdfe00264f00bf71a3df2f223c76ddbffb43c2697dbaf2423f521dc92e5751"
    for record in trials:
        assert sha(record["source"]) == record["source_sha256"]
        data = json.loads(Path(record["source"]).read_text())
        assert data["run"]["scope"] == "checkpoint"
        assert data["inputs"]["checkpoint"]["sha256"] == checkpoint
        assert data["inputs"]["task"] == record["task"]
        assert tuple(data["reset"]["robot_joint_names"]) == profile.joint_names
        motion = data["run"]["motion"]
        assert sha(motion["path"]) == motion["sha256"]
        with gzip.open(motion["path"]) as file:
            rows = [json.loads(line) for line in file]
        n = len(rows)
        assert n == int(record["policy_steps"]) and all(i == r["step"] for i, r in enumerate(rows))
        q = np.array([row["q_rad"] for row in rows] + [data["trials"][0]["terminal_frame"]["q_rad"]])
        assert q.shape == (n + 1, 27) and np.isfinite(q).all() and np.array_equal(q, q.astype("f4"))
        actor = np.array([row["actor"] for row in rows])
        # These are clipped observation fields, not independent drive readbacks.
        qd, prev = actor[:, 27:54], actor[:, 54:81]
        normalized = 2 * (q[:-1] - model[:, 0]) / (model[:, 1] - model[:, 0]) - 1
        peak_actor_error = max(peak_actor_error, np.abs(actor[:, :27] - normalized).max())
        assert peak_actor_error < 1e-6
        lag = np.abs(prev - q[:-1]) - speed * 0.1
        outside = np.maximum(model[:, 0] - q, q - model[:, 1])
        item = Counter(samples=n + 1, previous_error=int((lag > 0).sum()),
                       frames_over_1e_6=int((outside.max(axis=1) > 1e-6).sum()))
        # Preserve genuine neighbouring frames, with no extrapolation or fabricated terminal velocity.
        marks = {}
        for kind, threshold in (("first", 0.0), ("above_1e-6", 1e-6), ("above_0.01", 0.01)):
            hits = np.argwhere(outside > threshold)
            if hits.size:
                marks[kind] = hits[0]
        marks["max"] = np.unravel_index(np.argmax(outside), outside.shape)
        for kind, (center, axis) in marks.items():
            for j in range(max(0, center - 3), min(n + 1, center + 4)):
                windows.append([record["task"], kind, center, j, profile.joint_names[axis],
                                *model[axis], *limits[axis], q[j, axis], outside[j, axis],
                                qd[j, axis] if j < n else None, prev[j, axis] if j < n else None,
                                actor[j, axis] if j < n else None])
        for i, axis in zip(*np.nonzero(outside > 0), strict=True):
            side = int(q[i, axis] > model[axis, 1])
            nominal, stop = model[axis, side], limits[axis, side]
            gap = outside[i, axis]
            raw = q[i, axis]
            ulps = abs(int(np.float32(raw).view("i4")) - int(np.float32(stop).view("i4")))
            assert nominal == command[axis, side] and float(np.float32(nominal)) == stop
            bucket = "stored_stop" if ulps == 0 else (
                "one_or_two_ulp" if ulps <= 2 and gap <= 3e-7 else "other_le_1e-6_rad" if gap <= 1e-6 else "larger"
            )
            item[bucket] += 1
            if bucket not in examples or gap > examples[bucket]["outside_rad"]:
                examples[bucket] = dict(
                    task=record["task"], step=int(i), axis=profile.joint_names[axis],
                    outside_rad=gap, ulps=ulps, q=raw, stop=stop, nominal=nominal,
                    previous_q=q[i - 1, axis] if i else None,
                    previous_velocity_obs=qd[i - 1, axis] if i else None,
                    velocity_obs=qd[i, axis] if i < n else None,
                    previous_target_obs=prev[i, axis] if i < n else None,
                )
        table[record["task"]] = dict(item, largest_outside_rad=max(0, outside.max()))
        counts.update(item)
    with output.open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task", "mark", "center", "step", "joint", "lo", "hi", "sim_lo", "sim_hi",
                         "q", "signed_excess", "actor_velocity", "actor_previous", "actor_normalized"])
        writer.writerows(windows)
    return dict(
        windows_sha256=sha(output), windows_rows=len(windows), max_actor_position_error=peak_actor_error,
        checkpoint_sha256=checkpoint, scope="checkpoint", simulated_only=True, tasks=len(trials),
        max_model_to_physx_stop_rad=np.abs(limits - model).max(), counts=dict(counts),
        worst_per_group=examples, per_task=table,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions active")
    print(json.dumps(inspect(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False))
