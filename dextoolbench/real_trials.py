"""Review archived M6S/Wuji real trials offline. Without inputs, print the empty plan."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from deployment.identify import require_text
from dextoolbench.eval_inputs import InputFile, check_evaluation_output
from dextoolbench.prepare_sources import TASKS
from dextoolbench.reconstruct_mesh import FULL_MESH
from dextoolbench.reprocess_official import TRAJECTORY_RUN
from dextoolbench.trial_report import summarize
from simtoolreal_shared.task_progress import (
    KEYPOINT_SCALE,
    REAL,
    TaskProgress,
    trial_record,
    valid_pose,
)


def _exclude_diagnostics(*records):
    if any(item.get("test_only") or item.get("diagnostic_only") for item in records):
        raise ValueError("Diagnostic records cannot enter real trials")


def review_trial(record: dict, *, inputs: dict, goals: list) -> dict:
    """Recount an ordered field trace against the selected C goals."""
    require_text(record, "trial_id")
    _exclude_diagnostics(record)
    if "anomaly" in record:
        require_text(record, "anomaly")
    progress = TaskProgress(goals, REAL)
    if type(record["total_goals"]) is not int or record["total_goals"] != progress.total_goals:
        raise ValueError("total_goals differs from the C trajectory")
    samples = record["samples"]
    if samples is not None and (record["status"] == "missing" or not isinstance(samples, list)):
        raise ValueError("Use a list of pose samples and null for a missing trial")
    previous = -1
    for sample in samples or []:
        _exclude_diagnostics(sample)
        stamp, pose = sample["stamp_ns"], sample["pose"]
        if type(stamp) is not int or stamp <= previous or not valid_pose(pose):
            raise ValueError("Expected ordered, distinct, valid pose samples")
        previous = stamp
        progress.observe(pose)
        if "reached" in sample:
            _expect(f"sample {stamp}", sample, reached=progress.goals_reached)
    if samples is not None and progress.goals_reached != record["goals_reached"]:
        raise ValueError("Recorded goals_reached disagrees with the real pose sequence")
    category, tool, task = inputs["task"].split("/")
    row = trial_record(
        scope="real",
        platform=inputs["platform"],
        object_category=category,
        object_name=tool,
        task_name=task,
        trial=record["trial"],
        checkpoint="sha256:" + inputs["checkpoint"]["sha256"],
        trajectory="sha256:" + inputs["trajectory"]["sha256"],
        goals_reached=record["goals_reached"],
        total_goals=progress.total_goals,
        elapsed_sec=record["elapsed_sec"],
        status=record["status"],
        termination_reason=record["termination_reason"],
    )
    if samples:
        span_ns = samples[-1]["stamp_ns"] - samples[0]["stamp_ns"]
        if span_ns > round(row["elapsed_sec"] * 1_000_000_000):
            raise ValueError("elapsed_sec is shorter than the recorded sample span")
    for key in row.keys() & record.keys():
        if row[key] != record[key] or isinstance(record[key], bool):
            raise ValueError(f"Field trial disagrees on {key}")
    return dict(
        row,
        trial_id=record["trial_id"],
        anomaly=record.get("anomaly"),
        verified_samples=None if samples is None else len(samples),
    )


def _document(ref: dict) -> dict:
    item = InputFile.read(Path(ref["path"]))
    if asdict(item) != ref:
        raise ValueError(f"Expected the archived absolute path and SHA-256: {item.path}")
    data = item.json_object()
    _exclude_diagnostics(data)
    return data


def _expect(label: str, data: dict, **fields):
    for key, expected in fields.items():
        if data.get(key) != expected or type(data.get(key)) is not type(expected):
            raise ValueError(f"{label}: inconsistent {key}")


def _local_inputs(ref: dict, task: str, log: dict) -> tuple[dict, list]:
    manifest = _document(ref)
    _expect(
        "C manifest",
        manifest,
        stage="C",
        diagnostic_only=False,
        task=task,
        batch_id=log["batch_id"],
        tool=log["tool"],
    )
    root = Path(ref["path"]).parents[1]
    files = {}
    for key, name in (
        ("trajectory", f"trajectories/{TRAJECTORY_RUN}.json"),
        ("visual_mesh", str(FULL_MESH)),
        ("grasp_box", "mesh/grasp_box.json"),
    ):
        selected = InputFile.read(root / name)
        if selected.sha256 != manifest["sha256"][name]:
            raise ValueError(f"{key} differs from the C manifest")
        files[key] = asdict(selected)
    trajectory = _document(files["trajectory"])
    _expect(
        "C trajectory",
        trajectory,
        stage="C",
        diagnostic_only=False,
        task=task,
        frame="world",
        position_unit="m",
        quaternion_order="xyzw",
        tool_frame="H",
        sampling_hz=3,
        mesh_sha256=files["visual_mesh"]["sha256"],
        **{
            k: manifest[k]
            for k in (
                "batch_id",
                "recording_id",
                "recording_manifest_sha256",
                "version",
                "goal_frames",
            )
        },
    )
    goals = trajectory["goals"]
    if not goals or len(goals) != len(manifest["goal_frames"]):
        raise ValueError("Expected the full, nonempty sequence of C goals")
    return dict(files, local_manifest=ref, goal_count=len(goals)), goals


def review_batch(files: dict, *, run_id: str, policy: dict) -> dict:
    """Read a single batch of field exports without publishing any scores."""
    _exclude_diagnostics(files)
    batch = _document(files["batch"])
    comparison = _document(files["identification"])
    scope = _document(files["analysis_scope"])
    require_text(
        batch,
        "batch_id",
        "tool_id",
        "site_signoff",
        "device_inventory",
        "deployment_version",
        "sim2sim_report",
        "tracking_report",
        "c_release",
        "safety_record",
        "fault_record",
        "timing_record",
        "command_feedback_log",
        "vision_log",
        "contact_log",
    )
    _expect("batch", batch, checkpoint="sha256:" + policy["inputs"]["checkpoint"]["sha256"])
    tasks = batch["task_ids"]
    if (
        not isinstance(tasks, list)
        or not tasks
        or not set(tasks).issubset(TASKS)
        or len(set(tasks)) != len(tasks)
        or len({t.rsplit("/", 1)[0] for t in tasks}) != 1
    ):
        raise ValueError("Expected distinct task_ids for one tool and an in-scope log")
    if not isinstance(batch["open_items"], list) or not all(
        isinstance(item, str) and item.strip() for item in batch["open_items"]
    ):
        raise ValueError("Invalid site open_items")
    require_text(comparison, "run_id")
    _expect(
        "identification",
        comparison,
        diagnostic_only=False,
        retraining="unchanged",
        batch=batch,
        batch_sha256=files["batch"]["sha256"],
        **{
            key: batch[key]
            for key in ("batch_id", "tool_id", "task_ids", "checkpoint", "site_signoff")
        },
    )
    _expect("identification inputs", comparison["inputs"]["batch"], sha256=files["batch"]["sha256"])
    for key, source in (("model", "model"), ("usd", "m6s_usd")):
        _expect(
            f"identification {key}",
            comparison["inputs"][key],
            sha256=policy["inputs"][source]["sha256"],
        )
    for role in ("reference", "before", "after"):
        for part in ("arm", "hand", "contact", "vision"):
            if not comparison[role].get(part):
                raise ValueError(f"Missing identification {role} {part} results")
    _expect(
        "analysis_scope",
        scope,
        permitted_use="offline_real_evaluation",
        site_signoff=batch["site_signoff"],
        batch_id=batch["batch_id"],
        run_id=run_id,
        identification_run_id=comparison["run_id"],
        c_release=batch["c_release"],
        batch_sha256=files["batch"]["sha256"],
        log_sha256=files["log"]["sha256"],
        identification_sha256=files["identification"]["sha256"],
    )
    log = _document(files["log"])
    if not log["tasks"] or not set(log["tasks"]).issubset(tasks):
        raise ValueError("Expected one or more tasks in the authorized batch")
    _expect(
        "analysis_scope",
        scope,
        reviewed_manifests={k: v["local_manifest"]["sha256"] for k, v in log["tasks"].items()},
    )
    _expect(
        "log",
        log,
        scope="real",
        platform=policy["platform"],
        diagnostic_only=False,
        run_id=run_id,
        batch_id=batch["batch_id"],
        tool_id=batch["tool_id"],
        deployment_version=batch["deployment_version"],
        group_id=policy["group_id"],
        checkpoint_sha256=policy["inputs"]["checkpoint"]["sha256"],
        config_sha256=policy["inputs"]["config"]["sha256"],
        frame="world",
        tool_frame="H",
        position_unit="m",
        quaternion_order="xyzw",
        tolerance_m=REAL.tolerance_m,
        threshold_m=REAL.threshold_m,
        comparison="<",
        keypoint_scale=KEYPOINT_SCALE,
    )
    if not log["code_sha256"] or not all(
        name.strip() and re.fullmatch("[0-9a-f]{64}", digest)
        for name, digest in log["code_sha256"].items()
    ):
        raise ValueError("Expected deployment code_sha256")
    handoff = {
        "files": files,
        "identification_run_id": comparison["run_id"],
        "tool": log["tool"],
        "deployment_version": batch["deployment_version"],
        **{
            key: batch[key]
            for key in ("batch_id", "task_ids", "tool_id", "site_signoff", "open_items")
        },
    }
    records = {}
    for task, source in log["tasks"].items():
        _exclude_diagnostics(source, log["tool"])
        inputs, goals = _local_inputs(source["local_manifest"], task, log)
        inputs.update(
            task=task,
            platform=log["platform"],
            checkpoint=policy["inputs"]["checkpoint"],
            config=policy["inputs"]["config"],
        )
        for row in source["trials"]:
            if {"retest_of", "retest_reason"} & row.keys() or row.get("run_id", run_id) != run_id:
                raise ValueError("Keep retests and their run_id separate from original trials")
        for row in source["trials"] + source.get("retests", []):
            if row.get("batch_id", batch["batch_id"]) != batch["batch_id"]:
                raise ValueError("Mismatched trial batch_id")
        rows = [review_trial(row, inputs=inputs, goals=goals) for row in source["trials"]]
        run = {
            "scope": "real",
            "run_id": run_id,
            "group_id": log["group_id"],
            "code_sha256": log["code_sha256"],
            "num_episodes": len(rows),
        }
        retests = []
        for attempt in source.get("retests", []):
            require_text(attempt, "retest_reason", "retest_of", "run_id")
            if attempt["run_id"] == run_id or not any(
                first["trial"] == attempt["trial"]
                and first["trial_id"] == attempt["retest_of"]
                and first["status"] != "missing"
                for first in rows
            ):
                raise ValueError("Retests require a separate run and an original measured trial")
            if any(first["trial_id"] == attempt["trial_id"] for first in rows + retests):
                raise ValueError("Duplicate trial_id")
            row = review_trial(attempt, inputs=inputs, goals=goals)
            retests.append(
                dict(
                    row,
                    run_id=attempt["run_id"],
                    retest_of=attempt["retest_of"],
                    retest_reason=attempt["retest_reason"],
                )
            )
        records[task] = {
            "inputs": inputs,
            "run": run,
            "handoff": handoff,
            "trials": rows,
            "retests": retests,
        }
    return records


def _write(path: Path, data: dict):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, ensure_ascii=False)


def _verified_policy(spec: dict) -> dict:
    """Authenticate the selected policy and re-derive the formal campaign from its plan."""
    from dextoolbench.eval_m6s import verify_formal_campaign
    from dextoolbench.figure7 import read_frozen_policy

    ref = spec["frozen_policy"]
    policy = read_frozen_policy(InputFile.verify(ref))
    campaign = InputFile.verify(spec["formal_sim"])
    formal = verify_formal_campaign(campaign)
    plan = InputFile.read(campaign.with_name("plan.json")).json_object()
    _expect("formal policy", plan["policy"], frozen_policy=ref)
    _expect(
        "formal campaign",
        formal["campaign"],
        platform="m6s-wuji",
        group_id=policy["group_id"],
        checkpoint_sha256=policy["inputs"]["checkpoint"]["sha256"],
        config_sha256=policy["inputs"]["config"]["sha256"],
    )
    used = {point["run_id"] for point in policy["candidates"]}
    used.add(formal["campaign"]["run_id"])
    if spec["run_id"] in used:
        raise ValueError("Use a new run_id for real trials")
    return policy


def import_trials(plan: Path, output: Path) -> dict:
    """Import a single real campaign and publish traceable per-task files."""
    check_evaluation_output(output, capture_video=False)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Select a new output directory: {output}")
    output = output.resolve()
    plan_ref = asdict(InputFile.read(plan))
    spec = _document(plan_ref)
    if not spec["batches"]:
        raise ValueError("Expected field logs. Omit the plan to show unmeasured coverage")
    policy = _verified_policy(spec)
    batches = {}
    assigned = set()
    trial_ids = set()
    records = {}
    for files in spec["batches"]:
        batch = review_batch(files, run_id=spec["run_id"], policy=policy)
        handoff = next(iter(batch.values()))["handoff"]
        if handoff["batch_id"] in batches or assigned.intersection(handoff["task_ids"]):
            raise ValueError("Duplicate batch or overlapping task assignments")
        for record in batch.values():
            for row in record["trials"] + record["retests"]:
                if row["trial_id"] in trial_ids:
                    raise ValueError("Duplicate trial_id")
                trial_ids.add(row["trial_id"])
        assigned.update(handoff["task_ids"])
        batches[handoff["batch_id"]] = dict(
            handoff,
            retests=sum(len(record["retests"]) for record in batch.values()),
            reported_only=[
                row["trial_id"]
                for record in batch.values()
                for row in record["trials"]
                if row["status"] != "missing" and row["verified_samples"] is None
            ],
        )
        records.update(batch)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        draft = Path(directory) / "evaluation"
        paths = []
        for task, record in records.items():
            path = draft / task / "eval.json"
            path.parent.mkdir(parents=True)
            _write(path, record)
            paths.append(path)
        report = summarize(paths, scope="real")
        # The public report must refer to the final files, never to the staging directory.
        final_paths = {str(path): str(output / path.relative_to(draft)) for path in paths}
        report["sources"] = {
            final_paths[path]: digest for path, digest in report["sources"].items()
        }
        for task in report["tasks"].values():
            for row in task["trials"]:
                row["source"] = final_paths[row["source"]]
        for batch in batches.values():
            for key in ("planned", "measured", "missing", "completed", "failed", "aborted"):
                batch[key] = sum(report["tasks"][task][key] for task in batch["task_ids"])
        _write(
            draft / "review.json",
            {
                "plan": plan_ref,
                "run_id": spec["run_id"],
                "frozen_policy": spec["frozen_policy"],
                "formal_sim": spec["formal_sim"],
                "batches": batches,
                "unassigned_tasks": sorted(set(TASKS) - assigned),
            },
        )
        _write(draft / "campaign.json", report)
        draft.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plan", type=Path, help="Authorized offline field export plan")
    parser.add_argument("--output-dir", type=Path, help="New directory for the verified campaign")
    args = parser.parse_args()
    if (args.plan is None) != (args.output_dir is None):
        parser.error("Supply --plan and --output-dir together or omit both for the empty plan")
    try:
        report = (
            import_trials(args.plan, args.output_dir) if args.plan else summarize([], scope="real")
        )
        print(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False))
    except (
        AttributeError,
        ImportError,
        IndexError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        OverflowError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
