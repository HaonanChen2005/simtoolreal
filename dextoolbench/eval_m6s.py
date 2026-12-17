"""Run the fixed M6S/Wuji DexToolBench inputs in separate Isaac Sim processes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

from dextoolbench.eval_inputs import B20_SHA256, InputFile, check_evaluation_output, resolve_inputs
from dextoolbench.eval_isaacsim import load_m6s_policy
from dextoolbench.prepare_sources import TASKS
from dextoolbench.trial_report import summarize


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
            plan = dict(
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


def _verified_result(plan: dict, task: str) -> Path:
    item = plan["tasks"][task]
    path = Path(item["path"])
    data = json.loads(path.read_text())
    run, inputs = data["run"], data["inputs"]
    seeds = plan["trial_seeds"]
    if (
        inputs["task"] != task or inputs["goal_count"] != item["goal_count"]
        or inputs["trajectory"]["sha256"] != item["trajectory_sha256"]
        or any(inputs[k] != record for k, record in plan["inputs"].items())
        or any(run[k] != plan[k] for k in ("scope", "run_id", "diagnostic_only", "policy"))
        or run["group_id"] != 0 or run["eval_seed"] != seeds[0]
        or run["num_episodes"] != len(seeds) or not run["code_sha256"]
        or [(r["trial"], r["seed"]) for r in data["resets"]] != list(enumerate(seeds, 1))
    ):
        raise ValueError(f"{path}: evaluation conditions differ from the original plan")
    InputFile.verify(run["motion"])
    return path


def campaign_report(plan: dict) -> dict:
    """Use the project trial report to recheck all serialized single-task records."""
    from dextoolbench.figure7 import formal_binding, training_binding

    inputs = plan["inputs"]
    policy = plan["policy"]
    seeds = plan["trial_seeds"]
    if (
        plan["scope"] not in ("checkpoint", "formal_sim") or plan["diagnostic_only"] is not False
        or set(plan["tasks"]) != set(TASKS) or inputs["dataset"]["sha256"] != B20_SHA256
        or not seeds or seeds != list(range(seeds[0], seeds[0] + len(seeds)))
        or policy["group_id"] != 0 or policy["diagnostic_only"] is not False
    ):
        raise ValueError("Expected a complete 24-task M6S campaign on b20-v1")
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
        report = campaign_report(plan)
    except (AttributeError, KeyError, IndexError, TypeError) as error:
        raise ValueError(f"{campaign_path}: invalid formal campaign field {error}") from error
    if InputFile.read(campaign_path).json_object() != report:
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
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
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
