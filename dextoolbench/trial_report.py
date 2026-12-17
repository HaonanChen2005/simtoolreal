"""Report one DexToolBench evaluation campaign from its per-task eval.json files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from statistics import fmean

from dextoolbench.eval_isaacsim import CONTROL_HZ
from dextoolbench.prepare_sources import TASKS
from simtoolreal_shared.task_progress import trial_record

_PLANS = {"formal_sim": 10, "real": 5, "checkpoint": None}


def _metrics(rows: list[dict], planned: int | None) -> dict:
    measured = [row for row in rows if row["status"] != "missing"]
    n = len(measured)
    counts = Counter(row["status"] for row in measured)
    return {
        "planned": planned,
        "measured": n,
        "missing": planned - n if planned else None,
        "unrecorded": planned - len(rows) if planned else None,
        "coverage_pct": 100 * n / planned if planned else None,
        "completed": counts["completed"],
        "failed": counts["failed"],
        "aborted": counts["aborted"],
        "termination_reasons": dict(Counter(row["termination_reason"] for row in rows)),
        "mean_progress_pct": fmean(row["progress_pct"] for row in measured) if n else None,
        "completion_pct": 100 * counts["completed"] / n if n else None,
        "mean_elapsed_sec": fmean(row["elapsed_sec"] for row in measured) if n else None,
    }


def _campaign(report: dict, scope: str) -> dict:
    run, inputs, rows = report["run"], report["inputs"], report["trials"]
    if any(
        part.get("test_only") or part.get("diagnostic_only")
        for part in (report, run, inputs, *rows)
    ):
        raise ValueError("Diagnostic records are excluded")
    if run["scope"] != scope or inputs["platform"] != "m6s-wuji":
        raise ValueError(f"Expected {scope} on m6s-wuji")
    if not run["run_id"].strip() or inputs["task"] not in TASKS:
        raise ValueError("Expected a run_id and known task")
    # Six SAPG coefficient IDs in training order, not zero-based group indices.
    if type(run["group_id"]) is not int or run["group_id"] not in (50, 40, 30, 20, 10, 0):
        raise ValueError("Invalid SAPG group_id")
    if not rows or type(run["num_episodes"]) is not int or run["num_episodes"] != len(rows):
        raise ValueError("Inconsistent num_episodes")
    for key in ("checkpoint", "config", "trajectory", "visual_mesh", "grasp_box"):
        if not re.fullmatch("[0-9a-f]{64}", inputs[key]["sha256"]):
            raise ValueError(f"Invalid {key} digest")
    if scope != "real" and (
        run["control_hz"] != CONTROL_HZ
        or inputs["downsample_factor"] != 1
        or not math.isfinite(inputs["z_offset_m"])
    ):
        raise ValueError("Expected 60 Hz and the full trajectory")
    return {
        "run_id": run["run_id"],
        "platform": inputs["platform"],
        "group_id": run["group_id"],
        "checkpoint_sha256": inputs["checkpoint"]["sha256"],
        "config_sha256": inputs["config"]["sha256"],
        "code_sha256": run.get("code_sha256"),
        **({"z_offset_m": inputs["z_offset_m"]} if scope != "real" else {}),
    }


def _check_sim(inputs: dict, frozen: dict) -> None:
    if not frozen:
        raise ValueError("Simulation records require a B dataset")
    item = frozen[inputs["task"]]
    files = item["files"]
    for key, source in (
        ("trajectory", "trajectory"),
        ("grasp_box", "grasp_box"),
        ("visual_mesh", "mesh"),
        ("object_urdf", "tool"),
        ("table_urdf", "simulation_table"),
    ):
        if inputs[key]["sha256"] != files[source]["sha256"]:
            raise ValueError(f"{key} differs from the B dataset")
    if inputs["goal_count"] != item["goal_count"]:
        raise ValueError("Inconsistent goal_count")
    if [m["sha256"] for m in inputs["collision_meshes"]] != [
        m["sha256"] for m in files["collision"]
    ]:
        raise ValueError("Collision meshes differ from the B dataset")


def _check_trial(row: dict, inputs: dict, scope: str, count: int) -> None:
    category, name, task = inputs["task"].split("/")
    expected = trial_record(
        scope=scope,
        platform=inputs["platform"],
        checkpoint="sha256:" + inputs["checkpoint"]["sha256"],
        trajectory="sha256:" + inputs["trajectory"]["sha256"],
        object_category=category,
        object_name=name,
        task_name=task,
        trial=row["trial"],
        goals_reached=row["goals_reached"],
        total_goals=row["total_goals"],
        elapsed_sec=row["elapsed_sec"],
        status=row["status"],
        termination_reason=row["termination_reason"],
    )
    if scope != "real":
        steps = row["policy_steps"]
        if row["status"] == "missing":
            if steps is not None:
                raise ValueError("A missing trial has no policy_steps")
        elif type(steps) is not int or steps / CONTROL_HZ != row["elapsed_sec"]:
            raise ValueError("policy_steps disagree with elapsed_sec at 60 Hz")
    if row["total_goals"] != inputs["goal_count"]:
        raise ValueError("Trial and selected trajectory disagree on goal_count")
    if row["trial"] > count:
        raise ValueError(f"Trial {row['trial']} exceeds plan of {count}")
    for key, value in expected.items():
        if row[key] != value or isinstance(row[key], bool):
            raise ValueError(f"Trial {row['trial']}: invalid {key}")


def _read(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _local_inputs(inputs: dict) -> dict:
    from dextoolbench.reconstruct_mesh import FULL_MESH
    from dextoolbench.reprocess_official import TRAJECTORY_RUN

    source = inputs["local_manifest"]
    item, digest = _read(Path(source["path"]))
    tool = item["tool"]
    if (
        digest != source["sha256"]
        or item["stage"] != "C"
        or item["diagnostic_only"] is not False
        or item["task"] != inputs["task"]
        or len(item["goal_frames"]) != inputs["goal_count"]
        or not all(item[k].strip() for k in ("batch_id", "recording_id", "version"))
        or not tool["make_model"].strip()
        or tool["match"] not in ("same_model", "substitute")
        or (tool["match"] == "substitute" and not tool["differences"].strip())
    ):
        raise ValueError("Invalid or inconsistent C manifest")
    trajectory = f"trajectories/{TRAJECTORY_RUN}.json"
    for key, name in (
        ("trajectory", trajectory),
        ("visual_mesh", str(FULL_MESH)),
        ("grasp_box", "mesh/grasp_box.json"),
    ):
        if inputs[key]["sha256"] != item["sha256"][name]:
            raise ValueError(f"{key} differs from the C manifest")
    return {
        **{k: item[k] for k in ("batch_id", "recording_id", "tool", "version")},
        "local_manifest": source,
        "goal_count": len(item["goal_frames"]),
        "trajectory_sha256": item["sha256"][trajectory],
    }


def _dataset(path: Path | None, scope: str) -> tuple[dict | None, dict, dict]:
    if path is None:
        return None, {}, {}
    try:
        data, digest = _read(path)
        if (
            scope == "real"
            or data["phase"] != "B"
            or data["complete"] is not True
            or not data["dataset_version"].strip()
            or set(data["tasks"]) != set(TASKS)
        ):
            raise ValueError("Expected a complete B dataset for simulation")
        versions = {}
        for task, item in data["tasks"].items():
            if (
                item["status"] != "verified"
                or type(item["goal_count"]) is not int
                or item["goal_count"] < 1
                or not item["version"].strip()
                or item["asset_task"] not in TASKS
                or not item["asset_version"].strip()
                or not re.fullmatch("[0-9a-f]{64}", item["files"]["trajectory"]["sha256"])
            ):
                raise ValueError(f"Unverified dataset task {task}")
            versions[task] = {
                **{
                    key: item[key]
                    for key in ("version", "asset_version", "asset_task", "goal_count")
                },
                "trajectory_sha256": item["files"]["trajectory"]["sha256"],
            }
        release = {"path": str(path), "sha256": digest, "dataset_version": data["dataset_version"]}
        return release, versions, data["tasks"]
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def summarize(
    paths: Iterable[Path],
    *,
    scope: str,
    dataset: Path | None = None,
    trials_per_task: int | None = None,
) -> dict:
    """Validate and summarize one run. See evidence/30-report.md for the file contract.

    Missing trials count toward the plan only. With no files, return the empty
    plan. A checkpoint plan has an unknown denominator until trials_per_task
    is supplied. Each simulated evaluation must match the selected B release.
    """
    if scope not in _PLANS:
        raise ValueError(f"Unknown evaluation scope: {scope!r}")
    if trials_per_task is not None and (
        scope != "checkpoint" or type(trials_per_task) is not int or trials_per_task < 1
    ):
        raise ValueError("Only checkpoint accepts a positive integer trials_per_task")
    count = _PLANS[scope] or trials_per_task
    release, versions, frozen = _dataset(dataset, scope)
    campaign = None
    sources = {}
    by_trial = {task: {} for task in TASKS}
    for path in paths:
        if count is None:
            raise ValueError("Set trials_per_task for checkpoint evaluations")
        try:
            report, sources[str(path)] = _read(path)
            current = _campaign(report, scope)
            if campaign is not None and current != campaign:
                raise ValueError("Mixed evaluation campaigns")
            campaign = current
            inputs = report["inputs"]
            task = inputs["task"]
            if scope == "real":
                local = _local_inputs(inputs)
                prior = versions.setdefault(task, local)
                if prior["local_manifest"]["sha256"] != local["local_manifest"]["sha256"]:
                    raise ValueError(f"{task}: mixed C versions")
            else:
                _check_sim(inputs, frozen)
            for row in report["trials"]:
                _check_trial(row, inputs, scope, count)
                number = row["trial"]
                if number in by_trial[task]:
                    raise ValueError(f"{task}: duplicate trial {number}")
                by_trial[task][number] = {**row, "source": str(path)}
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error
    grouped = {task: [trials[i] for i in sorted(trials)] for task, trials in by_trial.items()}
    rows = [row for group in grouped.values() for row in group]
    return {
        "scope": scope,
        "campaign": campaign,
        "dataset": release,
        "sources": sources,
        "tasks": {
            task: {**_metrics(group, count), "inputs": versions.get(task), "trials": group}
            for task, group in grouped.items()
        },
        "overall": _metrics(rows, count * len(TASKS) if count else None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--scope", choices=_PLANS, required=True)
    parser.add_argument("--dataset", type=Path, help="Frozen B release for simulated trials.")
    parser.add_argument(
        "--trials-per-task", type=int, help="Planned repetitions per task for one checkpoint."
    )
    parser.add_argument(
        "paths", type=Path, nargs="*", help="Per-task eval.json files. Omit for the empty plan."
    )
    try:
        print(json.dumps(summarize(**vars(parser.parse_args())), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
