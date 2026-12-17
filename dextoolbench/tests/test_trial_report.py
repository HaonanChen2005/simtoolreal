"""Issue 30. Read back a single evaluation campaign without running a policy."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dextoolbench.prepare_sources import TASKS
from dextoolbench.trial_report import summarize
from simtoolreal_shared.task_progress import trial_record


@pytest.mark.parametrize(
    "scope,planned", [("formal_sim", 240), ("real", 120), ("checkpoint", None)]
)
def test_no_measurements_do_not_become_scores(scope, planned):
    report = summarize([], scope=scope)
    assert report["scope"] == scope
    assert len(report["tasks"]) == 24
    assert report["tasks"]["spatula/flat_spatula/flip_over"]["trials"] == []
    overall = report["overall"]
    assert overall["measured"] == 0
    assert overall["missing"] == overall["planned"] == planned
    assert overall["mean_progress_pct"] is None
    assert overall["completion_pct"] is None
    assert overall["mean_elapsed_sec"] is None


HAMMER = "hammer/claw_hammer/swing_down"


def example(tmp_path, scope="real", task=HAMMER):
    category, tool, name = task.split("/")
    outcomes = [
        ("completed", 10, 1.0, "max_successes"),
        ("failed", 0, 2.0, "fall"),
        ("aborted", 8, 3.0, "safety_stop"),
        ("missing", 0, None, "not_run"),
    ]
    trials = [
        trial_record(
            scope=scope,
            platform="m6s-wuji",
            checkpoint="sha256:" + "a" * 64,
            trajectory="sha256:" + "b" * 64,
            object_category=category,
            object_name=tool,
            task_name=name,
            trial=i,
            goals_reached=k,
            total_goals=10,
            elapsed_sec=seconds,
            status=status,
            termination_reason=reason,
        )
        for i, (status, k, seconds, reason) in enumerate(outcomes, 1)
    ]
    data = {
        "run": {"run_id": "test-only", "group_id": 0, "scope": scope, "num_episodes": len(trials)},
        "inputs": {
            "platform": "m6s-wuji",
            "task": task,
            "goal_count": 10,
            "checkpoint": {"sha256": "a" * 64},
            "trajectory": {"sha256": "b" * 64},
            "config": {"sha256": "c" * 64},
        },
        "trials": trials,
    }

    if scope == "real":
        manifest = save(
            tmp_path / f"{name}.json",
            {
                "task": task,
                "stage": "C",
                "version": "c1",
                "diagnostic_only": False,
                "batch_id": "batch-1",
                "recording_id": "take-1",
                "goal_frames": list(range(10)),
                "tool": {
                    "make_model": "test tool",
                    "match": "substitute",
                    "differences": "shorter",
                },
                "sha256": {
                    "trajectories/world-01.json": "b" * 64,
                    "mesh/grasp_box.json": "f" * 64,
                    "mesh/mesh_handle_frame/mesh_handle_frame.obj": "d" * 64,
                },
            },
        )
        data["inputs"].update(
            local_manifest={
                "path": str(manifest),
                "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            },
            visual_mesh={"sha256": "d" * 64},
            grasp_box={"sha256": "f" * 64},
        )
    return data


def save(path, data):
    path.write_text(json.dumps(data))
    return path


def test_real_statuses_distinguish_zero_progress_and_both_kinds_of_missing(tmp_path):
    path = save(tmp_path / "eval.json", example(tmp_path))
    report = summarize([path], scope="real")
    task = report["tasks"][HAMMER]
    assert (task["planned"], task["measured"], task["missing"]) == (5, 3, 2)
    assert task["completed"] == task["failed"] == task["aborted"] == 1
    assert task["termination_reasons"] == {
        "max_successes": 1,
        "fall": 1,
        "safety_stop": 1,
        "not_run": 1,
    }
    assert task["unrecorded"] == 1
    assert task["mean_progress_pct"] == 60
    assert task["completion_pct"] == pytest.approx(33.3333333)
    assert task["mean_elapsed_sec"] == 2
    assert len(task["trials"]) == 4
    assert task["trials"][2]["source"] == str(path)
    assert task["trials"][2]["progress_pct"] == 80
    assert report["overall"]["missing"] == 117
    assert report["overall"]["coverage_pct"] == 2.5


def test_checkpoint_repetitions_are_explicit_and_cannot_change_formal_plans(tmp_path):
    report = summarize([], scope="checkpoint", trials_per_task=3)
    assert report["overall"]["planned"] == 72
    assert report["tasks"][HAMMER]["planned"] == 3
    for scope, count in (
        ("regression", None),
        ("formal_sim", 2),
        ("real", 7),
        ("checkpoint", 0),
        ("checkpoint", True),
    ):
        with pytest.raises(ValueError):
            summarize([], scope=scope, trials_per_task=count)
    with pytest.raises(ValueError, match="trials_per_task"):
        summarize(
            [save(tmp_path / "eval.json", example(tmp_path, "checkpoint"))], scope="checkpoint"
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("scope", "formal_sim"),
        ("platform", "kuka-sharpa"),
        ("checkpoint", "other"),
        ("trajectory", "other"),
        ("object_category", "marker"),
        ("object_name", "mallet_hammer"),
        ("task_name", "swing_side"),
        ("trial", 6),
        ("total_goals", 11),
        ("total_goals", 10.0),
        ("goals_reached", 10),
        ("elapsed_sec", -1),
        ("status", "completed"),
        ("termination_reason", ""),
        ("progress_pct", 79.9),
        ("threshold_m", 0.015),
        ("comparison", "<="),
        ("keypoint_scale", 2),
        ("tolerance_m", 0.01),
    ],
)
def test_reject_inconsistent_trial_even_if_reported_average_looks_valid(tmp_path, field, value):
    data = example(tmp_path)
    data["avg_goal_pct"] = 60.0
    data["trials"][2][field] = value
    with pytest.raises(ValueError, match="eval.json"):
        summarize([save(tmp_path / "eval.json", data)], scope="real")


def test_never_count_a_trial_twice_even_from_a_different_file(tmp_path):
    first = save(tmp_path / "first.json", example(tmp_path))
    second = save(tmp_path / "second.json", example(tmp_path))
    with pytest.raises(ValueError, match="duplicate.*1"):
        summarize([first, second], scope="real")


@pytest.mark.parametrize(
    "change",
    [
        "run_id",
        "group_id",
        "scope",
        "platform",
        "checkpoint",
        "config",
        "num_episodes",
        "diagnostic_only",
        "test_only",
    ],
)
def test_runs_must_describe_one_campaign(tmp_path, change):
    first = save(tmp_path / "first.json", example(tmp_path))
    other = example(tmp_path, task="hammer/claw_hammer/swing_side")
    if change == "platform":
        other["inputs"]["platform"] = "kuka-sharpa"
        for row in other["trials"]:
            row["platform"] = "kuka-sharpa"
    elif change in ("checkpoint", "config"):
        other["inputs"][change]["sha256"] = "d" * 64
        if change == "checkpoint":
            for row in other["trials"]:
                row["checkpoint"] = "sha256:" + "d" * 64
    elif change in ("diagnostic_only", "test_only"):
        other[change] = True
    else:
        other["run"][change] = {
            "num_episodes": 5,
            "scope": "checkpoint",
            "run_id": "run-2",
            "group_id": 50,
        }[change]
    with pytest.raises(ValueError, match="second.json"):
        summarize([first, save(tmp_path / "second.json", other)], scope="real")


def test_weight_each_measured_trial_equally_and_retain_the_original_sources(tmp_path):
    first = save(tmp_path / "first.json", example(tmp_path))
    other = example(tmp_path, task="hammer/claw_hammer/swing_side")
    other["trials"] = other["trials"][:1]
    other["run"]["num_episodes"] = 1
    second = save(tmp_path / "second.json", other)
    before = second.read_bytes()
    report = summarize([first, second], scope="real")
    assert report["overall"]["mean_progress_pct"] == 70
    assert report["overall"]["completion_pct"] == 50
    assert report["overall"]["mean_elapsed_sec"] == 1.75
    assert report["campaign"]["run_id"] == "test-only"
    assert report["campaign"]["group_id"] == 0
    assert report["campaign"]["checkpoint_sha256"] == "a" * 64
    assert report["sources"][str(second)] == hashlib.sha256(before).hexdigest()
    assert before == second.read_bytes()


def b_release():
    return {
        "dataset_version": "test-b",
        "phase": "B",
        "complete": True,
        "tasks": {
            task: {
                "status": "verified",
                "goal_count": 10,
                "version": "v2",
                "asset_version": "v1",
                "asset_task": task,
                "files": {
                    "trajectory": {"sha256": "b" * 64},
                    "mesh": {"sha256": "d" * 64},
                    "tool": {"sha256": "e" * 64},
                    "grasp_box": {"sha256": "f" * 64},
                    "collision": [{"sha256": "1" * 64}],
                    "simulation_table": {"sha256": "2" * 64},
                },
            }
            for task in TASKS
        },
    }


def test_empty_simulation_campaign_reports_frozen_inputs_without_claiming_coverage(tmp_path):
    dataset = save(tmp_path / "dataset.json", b_release())
    report = summarize([], scope="formal_sim", dataset=dataset)
    assert report["dataset"]["dataset_version"] == "test-b"
    assert report["dataset"]["sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    task = report["tasks"][HAMMER]
    assert task["inputs"]["asset_version"] == "v1"
    assert task["inputs"]["version"] == "v2"
    assert task["inputs"]["goal_count"] == 10
    assert task["inputs"]["trajectory_sha256"] == "b" * 64
    assert task["missing"] == 10


@pytest.mark.parametrize("issue", ["phase", "incomplete", "missing", "excluded", "real", "unnamed"])
def test_only_a_complete_verified_b_release_can_supply_simulated_inputs(tmp_path, issue):
    data = b_release()
    if issue == "missing":
        del data["tasks"][HAMMER]
    if issue == "incomplete":
        data["complete"] = False
    if issue == "excluded":
        data["tasks"][HAMMER]["status"] = "failed_visual_review"
    if issue == "phase":
        data["phase"] = "C"
    if issue == "unnamed":
        data["dataset_version"] = " "
    scope = "real" if issue == "real" else "checkpoint"
    with pytest.raises(ValueError, match="dataset.json"):
        summarize([], scope=scope, dataset=save(tmp_path / "dataset.json", data))


def sim_output(tmp_path, scope):
    data = example(tmp_path, scope)
    data["inputs"].update(
        visual_mesh={"sha256": "d" * 64},
        object_urdf={"sha256": "e" * 64},
        grasp_box={"sha256": "f" * 64},
        collision_meshes=[{"sha256": "1" * 64}],
        table_urdf={"sha256": "2" * 64},
        downsample_factor=1,
        z_offset_m=0.03,
    )
    data["run"]["control_hz"] = 60
    for row, steps in zip(data["trials"], [60, 120, 180, None], strict=True):
        row["policy_steps"] = steps
    return data


@pytest.mark.parametrize(
    "field",
    [
        "trajectory",
        "mesh",
        "tool",
        "grasp_box",
        "simulation_table",
        "collision",
        "goal_count",
        "absent",
    ],
)
def test_bind_simulation_to_the_chosen_release(tmp_path, field):
    release = b_release()
    item = release["tasks"][HAMMER]
    if field == "goal_count":
        item[field] = 9
    elif field == "collision":
        item["files"][field].append({"sha256": "4" * 64})
    elif field != "absent":
        item["files"][field]["sha256"] = "4" * 64
    dataset = save(tmp_path / "dataset.json", release) if field != "absent" else None
    evaluation = save(tmp_path / "eval.json", sim_output(tmp_path, "formal_sim"))
    with pytest.raises(ValueError, match="eval.json"):
        summarize([evaluation], scope="formal_sim", dataset=dataset)


@pytest.mark.parametrize("scope,count", [("checkpoint", 4), ("formal_sim", None)])
def test_simulation_uses_policy_time_and_correct_denominator(tmp_path, scope, count):
    dataset = save(tmp_path / "dataset.json", b_release())
    data = sim_output(tmp_path, scope)
    path = save(tmp_path / "eval.json", data)
    report = summarize([path], scope=scope, dataset=dataset, trials_per_task=count)
    assert report["overall"]["planned"] == (96 if count else 240)
    assert report["overall"]["mean_elapsed_sec"] == 2
    assert report["tasks"][HAMMER]["trials"][2]["policy_steps"] == 180
    data["trials"][1]["policy_steps"] = 119
    with pytest.raises(ValueError, match="policy_steps"):
        summarize([save(path, data)], scope=scope, dataset=dataset, trials_per_task=count)


def test_real_results_retain_local_recording_tool_difference_and_batch(tmp_path):
    data = example(tmp_path)
    report = summarize([save(tmp_path / "eval.json", data)], scope="real")
    source = report["tasks"][HAMMER]["inputs"]
    assert source["batch_id"] == "batch-1"
    assert source["recording_id"] == "take-1"
    assert source["tool"]["differences"] == "shorter"
    assert source["version"] == "c1"
    assert source["local_manifest"] == data["inputs"]["local_manifest"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("diagnostic_only", True),
        ("stage", "B"),
        ("task", "hammer/claw_hammer/swing_side"),
        ("goal_frames", [1]),
        ("tool", {"match": "substitute", "make_model": "test"}),
        ("batch_id", ""),
        ("recording_id", ""),
        ("version", ""),
        ("changed_digest", None),
        ("trajectories/world-01.json", "1" * 64),
        ("mesh/grasp_box.json", "2" * 64),
        ("mesh/mesh_handle_frame/mesh_handle_frame.obj", "3" * 64),
    ],
)
def test_only_the_selected_real_task_and_version_supply_real_inputs(tmp_path, field, value):
    data = example(tmp_path)
    manifest = data["inputs"]["local_manifest"]
    path = Path(manifest["path"])
    content = json.loads(path.read_bytes())
    if "/" in field:
        content["sha256"][field] = value
    else:
        content[field] = value
    save(path, content)
    if field != "changed_digest":
        manifest["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="eval.json"):
        summarize([save(tmp_path / "eval.json", data)], scope="real")


def test_even_distinct_slots_of_one_task_must_use_one_recording(tmp_path):
    first = save(tmp_path / "first.json", example(tmp_path))
    extra = example(tmp_path)
    extra["trials"] = [{**extra["trials"][0], "trial": 5}]
    extra["run"]["num_episodes"] = 1
    manifest = extra["inputs"]["local_manifest"]
    copy = json.loads(Path(manifest["path"]).read_bytes())
    path = save(tmp_path / "other.json", {**copy, "recording_id": "take-2"})
    manifest.update(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="second.json"):
        summarize([first, save(tmp_path / "second.json", extra)], scope="real")


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("run", "run_id", "  "),
        ("run", "run_id", None),
        ("run", "control_hz", 120),
        ("inputs", "config", {"sha256": "tag"}),
        ("inputs", "downsample_factor", 2),
        ("inputs", "z_offset_m", float("nan")),
        ("inputs", "task", "unknown/tool/task"),
        ("trial", "test_only", True),
        ("trial", "diagnostic_only", True),
    ],
)
def test_reject_unidentified_or_incompatible_runs(tmp_path, section, field, value):
    data = sim_output(tmp_path, "formal_sim")
    (data["trials"][0] if section == "trial" else data[section])[field] = value
    with pytest.raises(ValueError, match="eval.json"):
        summarize(
            [save(tmp_path / "eval.json", data)],
            scope="formal_sim",
            dataset=save(tmp_path / "dataset.json", b_release()),
        )


@pytest.mark.parametrize("change", ["z_offset_m", "code_sha256"])
def test_simulation_keeps_one_evaluation_configuration(tmp_path, change):
    first = sim_output(tmp_path, "formal_sim")
    first["run"]["code_sha256"] = {"evaluator.py": "1" * 64}
    second = sim_output(tmp_path, "formal_sim")
    second["run"].update(num_episodes=1, code_sha256=first["run"]["code_sha256"])
    second["trials"] = [{**second["trials"][0], "trial": 5}]
    if change == "code_sha256":
        second["run"][change] = {"evaluator.py": "2" * 64}
    else:
        second["inputs"][change] = 0
    with pytest.raises(ValueError, match="Mixed"):
        summarize(
            [save(tmp_path / "a.json", first), save(tmp_path / "b.json", second)],
            scope="formal_sim",
            dataset=save(tmp_path / "dataset.json", b_release()),
        )


def test_cli_prints_one_report_and_never_emits_partial_results(tmp_path):
    dataset = save(tmp_path / "dataset.json", b_release())
    cmd = [
        sys.executable,
        "-m",
        "dextoolbench.trial_report",
        "--scope",
        "checkpoint",
        "--dataset",
        dataset,
        "--trials-per-task",
        "4",
    ]
    evaluation = save(tmp_path / "eval.json", sim_output(tmp_path, "checkpoint"))
    for paths, measured in [([], 0), ([evaluation], 3)]:
        result = subprocess.run([*cmd, *paths], text=True, capture_output=True, check=True)
        assert json.loads(result.stdout)["overall"]["measured"] == measured
    error = subprocess.run(
        [*cmd, evaluation, evaluation], check=False, text=True, capture_output=True
    )
    assert error.returncode == 2
    assert error.stdout == ""
    assert "duplicate" in error.stderr


@pytest.mark.parametrize(
    "field,value",
    [
        ("goal_count", 0),
        ("version", ""),
        ("asset_task", "other/tool/task"),
        ("asset_version", ""),
        ("trajectory", "invalid"),
    ],
)
def test_the_input_inventory_excludes_unusable_task_versions(tmp_path, field, value):
    data = b_release()
    item = data["tasks"][HAMMER]
    if field == "trajectory":
        item["files"][field]["sha256"] = value
    else:
        item[field] = value
    with pytest.raises(ValueError, match=HAMMER):
        summarize([], scope="checkpoint", dataset=save(tmp_path / "dataset.json", data))


@pytest.mark.parametrize("group_id", [None, False, 5, 60, "0"])
def test_require_a_recorded_sapg_coefficient_id_for_each_m6s_run(tmp_path, group_id):
    data = example(tmp_path)
    if group_id is None:
        del data["run"]["group_id"]
    else:
        data["run"]["group_id"] = group_id
    with pytest.raises(ValueError, match="group_id"):
        summarize([save(tmp_path / "eval.json", data)], scope="real")
