"""Run the fixed M6S/Wuji DexToolBench inputs in separate Isaac Sim processes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import hashlib
import io
from itertools import groupby
import json
import math
from pathlib import Path
import re
import subprocess
import tarfile
import sys

from dextoolbench.eval_inputs import B20_SHA256, InputFile, check_evaluation_output, resolve_inputs
from dextoolbench.data_paths import REPO
from dextoolbench.eval_isaacsim import evaluation_files, load_m6s_policy
from dextoolbench.prepare_sources import TASKS, run_metadata
from dextoolbench.trial_report import summarize
from simtoolreal_shared.robot_profile import load_robot_profile
from simtoolreal_shared.task_progress import SIMULATION, keypoint_distance, valid_pose


def pinned_evaluator(commit: str) -> dict:
    """Read the evaluator from Git so a later checkout can audit the same run."""
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Missing evaluation commit")
    files = evaluation_files(m6s=True, trace_goals=True)
    try:
        archive = subprocess.check_output(
            ["git", "archive", "--format=tar", commit, "--", *files], cwd=REPO, stderr=subprocess.PIPE
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"Evaluation commit or dependencies are unavailable: {commit}") from error
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        hashes = {name: hashlib.sha256(tree.extractfile(name).read()).hexdigest() for name in files}
    return dict(git_commit=commit, local_changes=False, code_sha256=hashes)


def prepare_campaign(
    *, dataset: Path, m6s_usd: Path, config_path: Path, checkpoint_path: Path,
    scope: str, run_id: str, num_episodes: int, eval_seed: int, output_dir: Path,
    frozen_policy: Path | None = None,
) -> dict:
    """Check the policy and all B inputs on CPU without creating output files."""
    if not run_id.strip() or num_episodes < 1 or not 0 <= eval_seed <= 2**32 - num_episodes:
        raise ValueError("Expected a run ID, positive episode count and uint32 trial seeds")
    check_evaluation_output(output_dir, capture_video=False)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Select a new campaign directory: {output_dir}")
    plan = {}
    for task in TASKS:
        selected = resolve_inputs(
            task, platform="m6s-wuji", dataset=dataset, m6s_usd=m6s_usd,
            config_path=config_path, checkpoint_path=checkpoint_path,
        )
        binding = {
            key: asdict(getattr(selected, key))
            for key in ("dataset", "m6s_usd", "model", "config", "checkpoint")
        }
        if not plan:
            _, policy = load_m6s_policy(
                selected, scope=scope, run_id=run_id, num_episodes=num_episodes,
                frozen_policy=frozen_policy,
            )
            metadata = run_metadata(None, evaluation_files(m6s=True, trace_goals=True))
            metadata.pop("output_dir")
            if scope != "regression" and metadata != pinned_evaluator(metadata["git_commit"]):
                raise ValueError("Use a clean, committed evaluation worktree")
            plan = dict(
                evaluator=metadata,
                scope=scope, run_id=run_id, diagnostic_only=scope == "regression",
                output_dir=str(output_dir.resolve()), inputs=binding, policy=policy,
                trial_seeds=list(range(eval_seed, eval_seed + num_episodes)), tasks={},
            )
        elif binding != plan["inputs"]:
            raise ValueError("Policy, robot or dataset changed during preflight")
        plan["tasks"][task] = dict(
            goal_count=len(selected.goals), trajectory_sha256=selected.trajectory.sha256,
            path=str((output_dir / task / "eval.json").resolve()),
        )
    return plan


def _write(path: Path, contents: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(contents, stream, indent=2, allow_nan=False)


def _same_pose(actual: list, goal: list) -> bool:
    # The simulator stores float32 poses and may reverse a quaternion's sign.
    return (
        valid_pose(actual) and math.isclose(math.hypot(*actual[3:]), 1, abs_tol=1e-5)
        and keypoint_distance(actual, goal) <= 2e-6
    )


def _check_goals(row: dict, trace: list, goals: list) -> None:
    reached, steps = row["goals_reached"], row["policy_steps"]
    reasons = row["termination_reason"].split("+")
    if row["status"] == "aborted":
        valid = reasons == ["operator_stop"]
    else:
        valid = (
            len(reasons) == len(set(reasons))
            and set(reasons) <= {"fall", "hand_far", "timeout", "max_successes"}
            and ("max_successes" in reasons) == (reached == len(goals))
            and not ("max_successes" in reasons and "timeout" in reasons)
        )
    if not valid:
        raise ValueError(f"Inconsistent termination in trial {row['trial']}")
    previous = None
    for index, entry in enumerate(trace, 1):
        distance, arrival = entry["minimum_distance_m"], entry["arrival_policy_step"]
        if (
            entry["goal_index"] != index or index > len(goals)
            or not _same_pose(entry["pose"], goals[index - 1])
            or entry["activated_after_policy_step"] != previous
            or type(distance) not in (int, float) or not math.isfinite(distance) or distance < 0
            or SIMULATION.accepts(distance) != (index <= reached)
        ):
            raise ValueError(f"Invalid goal {index} in trial {row['trial']}")
        if index <= reached:
            # A single hit advances the target, so the arrival is the minimum.
            if (
                type(arrival) is not int or not 0 <= arrival <= steps
                or previous is not None and arrival <= previous
                or entry["arrival_distance_m"] != distance
            ):
                raise ValueError(f"Invalid goal arrival in trial {row['trial']}")
            previous = arrival
        elif arrival is not None or entry["arrival_distance_m"] is not None:
            raise ValueError("Unexpected arrival for an unreached goal")
    # A simultaneous hit and termination does not activate the next goal.
    if len(trace) != reached + int(previous != steps):
        raise ValueError(f"Inconsistent final goal in trial {row['trial']}")


def _check_motion(stream, row: dict, trace: list, goals: list) -> None:
    # Step 0 follows the warm-up. The last sample has no subsequent action.
    active, minimum = 0, math.inf
    for step in range(row["policy_steps"] + 1):
        terminal = step == row["policy_steps"]
        if terminal:
            frame = row.get("terminal_frame")
            if not isinstance(frame, dict) or set(frame) != {
                "trial", "step", "goal_index", "object_pose", "goal_pose", "distance_m", "q_rad"
            } or not _same_pose(frame["goal_pose"], goals[active]):
                raise ValueError(f"Invalid terminal frame in trial {row['trial']}")
        else:
            frame = json.loads(next(stream, "{}"))
            if frame.get("test_only") or frame.get("diagnostic_only"):
                raise ValueError("Diagnostic motion cannot be scored")
        if (any(type(frame.get(key)) is not int for key in ("trial", "step", "goal_index"))
                or frame["trial"] != row["trial"] or frame["step"] != step):
            raise ValueError(f"Missing motion in trial {row['trial']}, step {step}")
        entry = trace[active]
        distance, pose = frame["distance_m"], frame["object_pose"]
        if (type(distance) not in (int, float) or not math.isfinite(distance) or distance < 0
                or not valid_pose(pose) or not math.isclose(math.hypot(*pose[3:]), 1, abs_tol=1e-5)):
            raise ValueError(f"Invalid pose or distance in trial {row['trial']}, step {step}")
        calculated = keypoint_distance(pose, goals[active])
        hit = SIMULATION.accepts(distance)
        minimum = min(minimum, distance)
        if (
            frame["goal_index"] != active + 1
            or len(frame["q_rad"]) != 27
            or not all(type(x) in (int, float) and math.isfinite(x) for x in frame["q_rad"])
            or hit != (entry["arrival_policy_step"] == step)
            or hit and distance != entry["arrival_distance_m"]
            or (terminal or hit) and minimum != entry["minimum_distance_m"]
            or abs(calculated - distance) > 1e-5
            or hit != SIMULATION.accepts(calculated) and abs(calculated - SIMULATION.threshold_m) > 1e-12
        ):
            raise ValueError(f"Motion disagrees with goal {active + 1} at trial {row['trial']}, step {step}")
        if not terminal and (
            type(frame["action_goal_index"]) is not int or frame["action_goal_index"] != active + 1 + int(hit)
            or any(len(frame[k]) != n or not all(type(x) in (int, float) and math.isfinite(x) for x in frame[k])
                   for k, n in (("actor", 134), ("action", 27)))
        ):
            raise ValueError(f"Invalid action in trial {row['trial']}, step {step}")
        if hit:
            active += 1
            minimum = math.inf
    if active != row["goals_reached"]:
        raise ValueError(f"Inconsistent goal count in trial {row['trial']}")


def _exclude_diagnostics(record):
    if isinstance(record, dict):
        if record.get("test_only") or record.get("diagnostic_only"):
            raise ValueError("Diagnostic or test data cannot count as evaluation evidence")
        for value in record.values():
            _exclude_diagnostics(value)
    elif isinstance(record, list):
        for value in record:
            _exclude_diagnostics(value)


def _check_simulation_trace(data: dict, motion: Path) -> None:
    inputs = data["inputs"]
    for source in (inputs["object_urdf"], inputs["visual_mesh"], inputs["grasp_box"],
                   inputs["table_urdf"], *inputs["collision_meshes"]):
        InputFile.verify(source)
    path = InputFile.verify(inputs["trajectory"])
    trajectory = json.loads(path.read_text())
    start, goals = trajectory["start_pose"], trajectory["goals"]
    start[2] += 0.03
    scale = json.loads(Path(inputs["grasp_box"]["path"]).read_text())["policy_scale"]
    if (
        inputs["z_offset_m"] != 0.03 or inputs["start_pose"] != start
        or inputs["first_goal"] != goals[0] or inputs["last_goal"] != goals[-1]
        or inputs["policy_scale"] != scale
    ):
        raise ValueError("Simulation start, goals or grasp scale differ from the released inputs")
    profile = load_robot_profile("m6s-wuji", m6s_usd=inputs["m6s_usd"]["path"])
    for reset in data["resets"]:
        if (
            reset["object_urdf"] != inputs["object_urdf"]["path"]
            or reset["robot_joint_names"] != list(profile.joint_names)
            or len(reset["robot_joint_pos"]) != len(profile.joint_names)
            or not all(map(math.isfinite, reset["robot_joint_pos"]))
            or reset["collision_shapes"] != len(inputs["collision_meshes"])
            or not _same_pose(reset["start_pose"], start) or not _same_pose(reset["first_goal"], goals[0])
            or not all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(reset["policy_scale"], scale, strict=True))
        ):
            raise ValueError(f"Unexpected tool or pose at reset {reset['trial']}")
    by_trial = groupby(data["goal_trace"], key=lambda event: event["trial"])
    with gzip.open(motion, "rt", encoding="utf-8") as stream:
        for number, (row, (trial, events)) in enumerate(zip(data["trials"], by_trial, strict=True), 1):
            if trial != number or row["trial"] != trial or row["status"] == "missing":
                raise ValueError(f"Missing or reordered goal trace in trial {number}")
            trace = list(events)
            _check_goals(row, trace, goals)
            _check_motion(stream, row, trace, goals)
        if next(stream, None) is not None:
            raise ValueError("Extra motion after the last trial")


def _verified_result(plan: dict, task: str) -> Path:
    item = plan["tasks"][task]
    path = Path(item["path"])
    data = json.loads(path.read_text())
    _exclude_diagnostics(data)
    run, inputs = data["run"], data["inputs"]
    seeds = plan["trial_seeds"]
    if (
        inputs["task"] != task or inputs["goal_count"] != item["goal_count"]
        or inputs["trajectory"]["sha256"] != item["trajectory_sha256"]
        or any(inputs[k] != record for k, record in plan["inputs"].items())
        or any(run[k] != plan[k] for k in ("scope", "run_id", "diagnostic_only", "policy"))
        or type(run["policy"]["group_id"]) is not int or type(run["eval_seed"]) is not int
        or run["group_id"] != 0 or run["eval_seed"] != seeds[0]
        or run["num_episodes"] != len(seeds)
        or any(run.get(key) != value for key, value in plan["evaluator"].items())
        or any(
            len(data[key]) != len(seeds) or any(
                type(r.get("trial")) is not int or r["trial"] != i
                or type(r.get("seed")) is not int or r["seed"] != seeds[i - 1]
                for i, r in enumerate(data[key], 1)
            ) for key in ("resets", "trials")
        )
    ):
        raise ValueError(f"{path}: evaluation conditions differ from the original plan")
    motion = InputFile.verify(run["motion"])
    if run.get("trace_goals") is not True or not data.get("goal_trace"):
        raise ValueError(f"{path}: missing goal trace")
    folder = Path(plan["output_dir"]) / task
    if (
        run["output_dir"] != str(folder) or path.resolve() != folder / "eval.json"
        or motion.resolve() != folder / "motion.jsonl.gz"
    ):
        raise ValueError(f"{path}: expected a separate task and motion file")
    try:
        _check_simulation_trace(data, motion)
    except (EOFError, OSError, KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError(f"{motion}: {error}") from error
    return path


def campaign_report(plan: dict) -> dict:
    """Use the project trial report to recheck all serialized single-task records."""
    from dextoolbench.figure7 import formal_binding, training_binding

    _exclude_diagnostics(plan)
    inputs = plan["inputs"]
    policy = plan["policy"]
    seeds = plan["trial_seeds"]
    if (
        plan["scope"] not in ("checkpoint", "formal_sim") or plan["diagnostic_only"] is not False
        or not isinstance(plan["run_id"], str) or not plan["run_id"].strip()
        or set(inputs) != {"dataset", "m6s_usd", "model", "config", "checkpoint"}
        or any(set(source) != {"path", "sha256"} for source in inputs.values())
        or Path(inputs["m6s_usd"]["path"]).resolve().with_name("model.json") != Path(inputs["model"]["path"])
        or ("frozen_policy" in policy) != (plan["scope"] == "formal_sim")
        or type(policy["group_id"]) is not int
        or (policy["actions"], policy["actor"], policy["critic"]) != (27, 134, 156)
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or set(plan["tasks"]) != set(TASKS) or inputs["dataset"]["sha256"] != B20_SHA256
        or not seeds or seeds != list(range(seeds[0], seeds[0] + len(seeds)))
        or policy["group_id"] != 0 or policy["diagnostic_only"] is not False
    ):
        raise ValueError("Expected a complete 24-task M6S campaign on b20-v1")
    evaluator = plan.get("evaluator")
    if not isinstance(evaluator, dict) or evaluator != pinned_evaluator(evaluator.get("git_commit")):
        raise ValueError("Evaluation source hashes differ from the pinned commit")
    if plan["scope"] == "checkpoint" and training_binding(inputs, policy) != policy["training"]:
        raise ValueError("Recorded training epoch, archive or launch changed")
    if plan["scope"] == "formal_sim" and formal_binding(
        inputs, policy, frozen=policy.get("frozen_policy"), run_id=plan["run_id"], episodes=len(seeds)
    ) != policy:
        raise ValueError("Formal evaluation differs from frozen policy")
    report = summarize(
        [_verified_result(plan, task) for task in TASKS],
        scope=plan["scope"], dataset=InputFile.verify(inputs["dataset"]),
        trials_per_task=len(plan["trial_seeds"]) if plan["scope"] == "checkpoint" else None,
    )
    if report["overall"]["missing"]:
        raise ValueError("At least one trial is missing. Use trial_report for partial coverage")
    return report


def verify_formal_campaign(campaign_path: Path) -> dict:
    """Rebuild a formal campaign from its original plan and task files."""
    plan = InputFile.read(campaign_path.with_name("plan.json")).json_object()
    if plan.get("scope") != "formal_sim":
        raise ValueError("Expected a formal_sim campaign")
    try:
        if campaign_path.resolve() != Path(plan["output_dir"]) / "campaign.json":
            raise ValueError("Use the original campaign.json and plan.json")
        report = campaign_report(plan)
    except (AttributeError, KeyError, IndexError, TypeError) as error:
        raise ValueError(f"{campaign_path}: invalid formal campaign field {error}") from error
    # Python equality would silently accept false in place of SAPG group 0.
    saved = InputFile.read(campaign_path).json_object()
    if json.dumps(saved, sort_keys=True, allow_nan=False) != json.dumps(report, sort_keys=True, allow_nan=False):
        raise ValueError(f"{campaign_path}: summary differs from raw trials")
    return report


def run_campaign(plan: dict, *, launcher=subprocess.run) -> None:
    """Run one simulator at a time. Preserve the completed prefix on failure."""
    output = Path(plan["output_dir"])
    check_evaluation_output(output, capture_video=False)
    output.mkdir(parents=True)
    _write(output / "plan.json", plan)
    inputs = plan["inputs"]
    for task in plan["tasks"]:
        category, tool, name = task.split("/")
        folder = output / task
        folder.mkdir(parents=True)
        command = [
            sys.executable, "-m", "dextoolbench.eval_isaacsim", "--viz", "none",
            "--platform", "m6s-wuji", "--scope", plan["scope"], "--run_id", plan["run_id"],
            "--object_category", category, "--object_name", tool, "--task_name", name,
            "--eval_seed", str(plan["trial_seeds"][0]), "--num_episodes", str(len(plan["trial_seeds"])),
            "--dataset", inputs["dataset"]["path"], "--m6s_usd", inputs["m6s_usd"]["path"],
            "--config_path", inputs["config"]["path"], "--checkpoint_path", inputs["checkpoint"]["path"],
            "--trace_goals", "--output_dir", str(folder),
        ]
        if plan["scope"] == "formal_sim":
            command.extend(["--frozen_policy", plan["policy"]["frozen_policy"]["path"]])
        print(f"[eval] {task} -> {folder}", flush=True)
        with (folder / "console.log").open("x", encoding="utf-8") as console:
            launcher(command, stdout=console, stderr=subprocess.STDOUT, check=True)
    if not plan["diagnostic_only"]:
        _write(output / "campaign.json", campaign_report(plan))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="To recheck a completed formal run, use eval_m6s verify PATH/TO/campaign.json.",
    )
    if sys.argv[1:2] == ["verify"]:
        parser.add_argument("campaign", type=Path, help="Formal campaign.json with adjacent plan.json")
        args = parser.parse_args(sys.argv[2:])
        try:
            print(json.dumps(verify_formal_campaign(args.campaign), indent=2, allow_nan=False))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return
    parser.add_argument("--scope", choices=("regression", "checkpoint", "formal_sim"), required=True)
    parser.add_argument("--run-id", required=True)
    for key in ("dataset", "m6s-usd", "config-path", "checkpoint-path", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--frozen-policy", type=Path, help="Selected policy.json for formal_sim.")
    parser.add_argument("--num-episodes", type=int, required=True)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--check-inputs", action="store_true")
    args = vars(parser.parse_args())
    check_inputs = args.pop("check_inputs")
    try:
        plan = prepare_campaign(**args)
        if check_inputs:
            print(json.dumps(plan, indent=2, allow_nan=False))
        else:
            run_campaign(plan)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
