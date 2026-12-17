"""Audit the issue 25 synthetic mallet replay and its isolated issue 22 deliveries."""

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from deployment.ros2.replay import replay_file
from deployment.tracking_review import make_replay, measure
from dextoolbench.prepare_sources import sha256
from simtoolreal_shared.robot_profile import load_robot_profile


def save(path, obj):
    with path.open("x") as file:
        json.dump(obj, file, allow_nan=False, indent=2)
        file.write("\n")


def reference(meta, rows):
    synthetic = Path(__file__).with_name("25-synthetic.py")
    assert sha256(synthetic) == sha256(Path(meta["source"]) / "original/generator.py")
    # Read numeric literals only. Do not execute code from a recording.
    assignment = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(synthetic.read_text()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in ("LIFT_MM", "TIMES_MS")
    }
    still, motion = [], []
    for row in rows:
        i = row.get("source_frame", row["frame"])
        t = row["rgb_stamp_ns"]
        assert row.get("source_rgb_stamp_ns", t) == assignment["TIMES_MS"][i] * 1_000_000
        dz = assignment["LIFT_MM"][i] / 1000
        if not dz:
            still.append(t)
        else:
            motion.append(
                {
                    "rgb_stamp_ns": t,
                    "delta_xyz_m": [0, 0, dz],
                    "delta_xyzw": [0, 0, 0, 1],
                }
            )
    return {
        "description": "Issue 25 pinhole generator. Fixed orientation, lift along task +Z.",
        "generator_sha256": sha256(synthetic),
        "manifest_sha256": meta["manifest_sha256"],
        "static_rgb_stamp_ns": still,
        "origin_rgb_stamp_ns": 0,
        "motion": motion,
    }


def inspect_ros(report, rows, feedback, *, check_recovery):
    assert set(report["graph"]["nodes"]) == {"perception", "goal", "policy", "robot"}
    assert report["isolation"]["interfaces"] == ["lo"] and report["isolation"]["routes"] == []
    epoch, start = report["epoch_ns"], report["start_monotonic_ns"]
    frames = {epoch + r["release_ns"] - rows[0]["release_ns"]: r["frame"] for r in rows}
    receptions = [r for r in report["receipts"] if r["node"] == "policy" and r["stream"] == "tool"]
    delays = [(r["received_ns"] - start - (r["stamp_ns"] - epoch)) / 1e6 for r in receptions]
    assert delays and max(delays) < 100
    actions = report["actions"]
    acted = [frames[a["tool_ns"]] for a in actions]
    assert all(rows[i]["loss"] is None for i in acted)
    faults = [r for r in report["faults"] if r["node"] == "policy" and r["stream"] == "tool"]
    missing = [frames[r["stamp_ns"]] for r in faults if r["reason"] == "tracking_lost"]
    stale = [frames[r["stamp_ns"]] for r in faults if r["reason"] == "stale"]
    assert not set(acted).intersection(stale + missing)
    for action in actions:
        i = frames[action["tool_ns"]]
        expected = Rotation.from_quat(rows[i]["pose"][3:]).as_quat(canonical=True)
        np.testing.assert_allclose(action["observation"][88:92], expected, atol=1e-6)
    stats = {
        "policy_tool_receipts": len(receptions),
        "policy_age_ms": dict(zip(("p50", "p95", "max"), np.percentile(delays, [50, 95, 100]).tolist())),
        "policy_tool_hz": (len(receptions) - 1)
        * 1e9
        / (receptions[-1]["received_ns"] - receptions[0]["received_ns"]),
        "actions": len(actions),
        "accepted": len(report["accepted"]),
        "tracking_lost": missing,
        "stale": stale,
        "tool_faults": dict(Counter(r["reason"] for r in faults)),
        "robot_target_faults": dict(
            Counter(r["reason"] for r in report["faults"] if r["node"] == "robot" and r["stream"] == "target")
        ),
        "max_goal_index": max(g["reached"] for g in report["goals"]),
    }
    if check_recovery:
        assert missing == [10, 11] and 12 in stale
        assert any(i < 10 for i in acted)
        after = next(a for a in actions if frames[a["tool_ns"]] > 12)
        np.testing.assert_allclose(after["observation"][54:81], feedback["position"], atol=1e-6)
        first_loss = next(f["received_ns"] for f in faults if f["reason"] == "tracking_lost")
        resumed = next(r["received_ns"] for r in receptions if frames[r["stamp_ns"]] > 12)
        assert not any(first_loss <= r["received_ns"] < resumed for r in report["accepted"])
        accepted = {r["stamp_ns"] for r in report["accepted"]}
        stats["first_recovered_target_accepted"] = after["stamp_ns"] in accepted
        stats.update(
            first_recovered_tool=frames[after["tool_ns"]],
            feedback_reset=True,
            no_commands_ms=(resumed - first_loss) / 1e6,
        )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "config", "urdf", "checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir()
    result = {}
    for trace in args.traces:
        meta, *rows = map(json.loads, trace.read_text().splitlines())
        assert meta["diagnostic_only"] and meta["recording_id"] == "synthetic-01"
        assert meta["manifest_sha256"] == "0d6dca559544498b54fb1b9b5dfe5616c12dd0af7031f22c7322c7b484bd6da6"
        directory = args.output / trace.stem
        directory.mkdir()
        truth = reference(meta, rows)
        save(directory / "reference.json", truth)
        summary = measure(meta, rows, truth)
        summary.update(
            trace_sha256=sha256(trace),
            bootstrap_ms=meta["bootstrap_ns"] / 1e6,
            last_age_ms=(rows[-1]["ready_ns"] - rows[-1]["release_ns"]) / 1e6,
            schedule=meta.get("schedule", "capture"),
        )
        result[trace.stem] = summary
        if meta.get("schedule") == "unpaced":
            continue
        config = yaml.safe_load(args.config.read_text())
        base = np.array(meta["calibration"]["T_W_R"])
        assets = config["env"]["assets"]
        assets["m6s_base_pos"] = base[:3, 3].tolist()
        assets["m6s_base_quat_xyzw"] = Rotation.from_matrix(base[:3, :3]).as_quat().tolist()
        adjusted = directory / "synthetic-config.yaml"
        adjusted.write_text(yaml.safe_dump(config))
        profile = load_robot_profile("m6s-wuji", m6s_usd=assets["m6s_usd"])
        feedback = {
            "name": list(profile.joint_names),
            "position": (np.add(profile.command_lower, profile.command_upper) / 2).tolist(),
            "velocity": [0.0] * 27,
        }
        if "goals" not in meta:
            # The first trial predates the header field. Bind the goals to the same release.
            work = Path(meta["source"]).parents[4] / "derived" / meta["task"] / meta["version"]
            assert sha256(work / "trajectories/manifest.json") == meta["manifest_sha256"]
            meta["goals"] = json.loads((work / "trajectories/world-01.json").read_text())["goals"]
        playback = make_replay(meta, rows, feedback=feedback, paired=args.paired)
        playback.update(trace_sha256=sha256(trace), original_config_sha256=sha256(args.config))
        source, output = directory / "playback.json", directory / "report.json"
        save(source, playback)
        replay_file(
            source,
            output,
            config=adjusted,
            urdf=args.urdf,
            checkpoint=args.checkpoint,
            group_id=0,
        )
        report = json.loads(output.read_text())
        recovery = meta.get("occlude_frame") == 10 and meta.get("lose_depth_frame") == 11
        summary["ros"] = inspect_ros(report, rows, feedback, check_recovery=recovery)
        summary["report_sha256"] = sha256(output)
        summary["synthetic_feedback"] = playback["synthetic_feedback"]
        if recovery:
            assert summary["ros"]["first_recovered_target_accepted"]
        assert [x["stamp_ns"] for x in report["actions"]] == [x["stamp_ns"] for x in report["accepted"]]
        print(trace.stem, summary["ros"])
    save(args.output / "summary.json", result)


if __name__ == "__main__":
    main()
