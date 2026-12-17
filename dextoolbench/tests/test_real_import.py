"""Synthetic end-to-end comparison to the #20 reader and #21 formal campaign."""

import json
from pathlib import Path

import pytest

from dextoolbench.tests.test_figure7 import (  # noqa: F401 - shared pytest fixtures
    archive_log,
    campaign_files,
    controlled_attempt,
    formal_plan,
    reports,
    selection,
)
from dextoolbench.tests.test_real_trials import (
    TASK,
    edit_source,
    field_files,
    field_trial,
    read,
    write,
)
from dextoolbench.trial_report import summarize


@pytest.fixture
def inputs(tmp_path, formal_plan):  # noqa: F811 - pytest fixture
    from dextoolbench.eval_m6s import campaign_report

    root = Path(formal_plan["output_dir"])
    write(root / "plan.json", formal_plan)
    campaign = write(root / "campaign.json", campaign_report(formal_plan))
    policy = formal_plan["policy"]["frozen_policy"]
    files = field_files(tmp_path, read(policy))
    return {
        "run_id": "real-test",
        "frozen_policy": policy,
        "formal_sim": campaign,
        "batches": [files],
    }


def test_import_writes_reproducible_per_task_results_for_a_partial_real_campaign(tmp_path, inputs):
    from dextoolbench.real_trials import import_trials

    plan = tmp_path / "plan.json"
    write(plan, inputs)
    output = tmp_path / "results"
    report = import_trials(plan, output)
    again = summarize([output / TASK / "eval.json"], scope="real")
    assert report == again == json.loads((output / "campaign.json").read_text())
    assert report["overall"]["measured"] == 1
    assert report["overall"]["missing"] == 119
    assert report["tasks"][TASK]["mean_progress_pct"] == 80
    assert report["tasks"][TASK]["completion_pct"] == 0
    assert report["tasks"][TASK]["mean_elapsed_sec"] == 2.5
    assert report["tasks"]["marker/sharpie_marker/write_c"]["completion_pct"] is None


@pytest.mark.parametrize(
    "fault",
    [
        "scope",
        "config_sha256",
        "checkpoint_sha256",
        "group_id",
        "missing",
        "source",
        "formal_plan",
        "policy_file",
        "campaign_file",
        "selected_run",
        "simulation_run",
        "policy_reference",
        "training_file",
    ],
)
def test_reject_a_different_frozen_policy_or_unverified_formal_campaign(tmp_path, inputs, fault):
    from dextoolbench.real_trials import import_trials

    formal = read(inputs["formal_sim"])
    frozen = read(inputs["frozen_policy"])
    if fault in ("config_sha256", "checkpoint_sha256", "group_id"):
        formal["campaign"][fault] = 50 if fault == "group_id" else "3" * 64
    elif fault == "scope":
        formal["scope"] = "checkpoint"
    elif fault == "missing":
        formal["overall"]["measured"] = 239
    elif fault == "source":
        Path(next(iter(formal["sources"]))).write_text("{}")
    elif fault == "formal_plan":
        Path(inputs["formal_sim"]["path"]).with_name("plan.json").write_text("{}")
    elif fault in ("policy_file", "campaign_file"):
        key = "frozen_policy" if fault == "policy_file" else "formal_sim"
        inputs[key]["sha256"] = "4" * 64
    elif fault == "policy_reference":
        frozen["review"]["convergence"] = "changed"
        inputs["frozen_policy"] = write(Path(inputs["frozen_policy"]["path"]), frozen)
    elif fault == "training_file":
        Path(frozen["inputs"]["config"]["path"]).write_text("different")
    else:
        inputs["run_id"] = (
            frozen["run_id"] if fault == "selected_run" else formal["campaign"]["run_id"]
        )
    if fault != "campaign_file":
        inputs["formal_sim"] = write(Path(inputs["formal_sim"]["path"]), formal)
    plan = tmp_path / "plan.json"
    write(plan, inputs)
    output = tmp_path / "results"
    with pytest.raises((KeyError, ValueError)):
        import_trials(plan, output)
    assert not output.exists()


def test_batched_review_shows_failed_missing_and_aborted_without_double_counting_retests(
    tmp_path, inputs
):
    from dextoolbench.real_trials import import_trials

    policy = read(inputs["frozen_policy"])
    first = inputs["batches"][0]
    tasks = read(first["log"])["tasks"]
    tasks[TASK]["trials"].append(
        field_trial(
            trial_id="missing-02",
            trial=2,
            status="missing",
            termination_reason="not_started",
            goals_reached=0,
            elapsed_sec=None,
            samples=None,
        )
    )
    tasks[TASK]["retests"] = [
        field_trial(
            trial_id="repeat-01",
            run_id="another",
            retest_of="stop-001",
            retest_reason="tracking restored",
            status="completed",
            termination_reason="finished",
            goals_reached=10,
            samples=None,
        )
    ]
    edit_source(first, "log", tasks=tasks)
    task = "hammer/mallet_hammer/swing_side"
    second = field_files(tmp_path, policy, task=task, batch_id="local-02")
    tasks = read(second["log"])["tasks"]
    tasks[task]["trials"] = [
        field_trial(
            trial_id="other-01",
            status="failed",
            termination_reason="fall",
            goals_reached=0,
            samples=[],
            elapsed_sec=1.5,
        )
    ]
    edit_source(second, "log", tasks=tasks)
    inputs["batches"].append(second)
    plan = tmp_path / "plan.json"
    write(plan, inputs)
    output = tmp_path / "results"
    report = import_trials(plan, output)
    assert report["overall"]["measured"] == 2
    assert report["overall"]["mean_progress_pct"] == 40
    assert report["overall"]["completion_pct"] == 0
    assert report["overall"]["mean_elapsed_sec"] == 2
    review = json.loads((output / "review.json").read_text())
    assert review["frozen_policy"] == inputs["frozen_policy"]
    assert review["formal_sim"] == inputs["formal_sim"]
    assert (
        review["batches"]["local-01"]["measured"] == review["batches"]["local-01"]["aborted"] == 1
    )
    assert review["batches"]["local-01"]["missing"] == 4
    assert review["batches"]["local-01"]["retests"] == 1
    assert review["batches"]["local-02"]["failed"] == 1
    assert review["batches"]["local-02"]["aborted"] == 0
    assert review["batches"]["local-02"]["task_ids"] == [task]
    assert len(review["unassigned_tasks"]) == 22


@pytest.mark.parametrize(
    "fault",
    [
        "invalid_second",
        "duplicate_trial_id",
        "duplicate_batch",
        "mixed_code",
        "duplicate_slot",
        "empty",
        "test_only",
        "retest_in_trials",
        "missing_retest_reason",
    ],
)
def test_failed_import_never_leaves_a_partial_eval_or_overwrites_an_input(tmp_path, inputs, fault):
    from dextoolbench.real_trials import import_trials

    policy = read(inputs["frozen_policy"])
    first = inputs["batches"][0]
    second = field_files(
        tmp_path, policy, batch_id="local-02", task="marker/sharpie_marker/write_c"
    )
    inputs["batches"].append(second)
    tasks = read(second["log"])["tasks"]
    rows = next(iter(tasks.values()))["trials"]
    if fault != "duplicate_trial_id":
        rows[0]["trial_id"] = "marker-01"
    if fault == "duplicate_slot":
        rows.append({**rows[0], "trial_id": "marker-02"})
    elif fault == "invalid_second":
        rows[0]["termination_reason"] = ""
    elif fault == "duplicate_batch":
        inputs["batches"][1] = first
    elif fault == "mixed_code":
        edit_source(second, "log", code_sha256={"different.py": "f" * 64})
    elif fault == "empty":
        inputs["batches"] = []
    elif fault == "test_only":
        inputs["test_only"] = True
    elif fault == "retest_in_trials":
        rows[0].update(retest_of="another", retest_reason="tracking", run_id="retry")
    elif fault == "missing_retest_reason":
        next(iter(tasks.values()))["retests"] = [field_trial(retest_of="marker-01", run_id="test")]
    edit_source(second, "log", tasks=tasks)
    plan = tmp_path / "plan.json"
    write(plan, inputs)
    output = tmp_path / "results"
    original = Path(first["log"]["path"]).read_bytes()
    with pytest.raises(ValueError):
        import_trials(plan, output)
    assert not output.exists()
    assert Path(first["log"]["path"]).read_bytes() == original


@pytest.mark.parametrize(
    "destination", ["existing", "C/derived/x", "C/raw/x", "B/derived/x", "runs/checkpoints/x"]
)
def test_publishing_requires_a_new_directory_outside_frozen_sources(tmp_path, inputs, destination):
    from dextoolbench.real_trials import import_trials

    plan = tmp_path / "plan.json"
    write(plan, inputs)
    output = tmp_path / destination
    if destination == "existing":
        output.mkdir()
    with pytest.raises((FileExistsError, ValueError)):
        import_trials(plan, output)
    assert not (output / "campaign.json").exists()


def test_cli_publishes_only_reviewed_results_and_reports_unusable_input_on_stderr(tmp_path, inputs):
    import subprocess
    import sys

    plan = tmp_path / "plan.json"
    output = tmp_path / "results"
    write(plan, inputs)
    cmd = [sys.executable, "-m", "dextoolbench.real_trials"]
    for args in (
        ["--plan", plan],
        ["--output-dir", output],
        ["--plan", plan, "--output-dir", output],
    ):
        result = subprocess.run(cmd + args, check=False, text=True, capture_output=True)
        if len(args) == 2:
            assert result.returncode == 2 and not result.stdout and not output.exists()
        else:
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout) == json.loads((output / "campaign.json").read_text())
            assert json.loads(result.stdout)["overall"]["missing"] == 119
    original = (output / "campaign.json").read_bytes()
    again = subprocess.run(cmd + args, check=False, text=True, capture_output=True)
    assert again.returncode == 2 and again.stdout == ""
    assert (output / "campaign.json").read_bytes() == original
    write(plan, {"diagnostic_only": True})
    invalid = subprocess.run(
        cmd + ["--plan", plan, "--output-dir", tmp_path / "invalid"],
        check=False,
        text=True,
        capture_output=True,
    )
    assert invalid.returncode == 2 and not invalid.stdout
    assert "iagnostic" in invalid.stderr and "Traceback" not in invalid.stderr
    assert not (tmp_path / "invalid").exists()


def test_review_retains_plan_identity_physical_tool_and_unmeasured_batch_slots(tmp_path, inputs):
    from dextoolbench.real_trials import import_trials

    files = inputs["batches"][0]
    other = "hammer/claw_hammer/swing_side"
    tasks = [TASK, other]
    edit_source(files, "batch", task_ids=tasks)
    comparison = read(files["identification"])
    edit_source(
        files,
        "identification",
        task_ids=tasks,
        batch=read(files["batch"]),
        inputs={**comparison["inputs"], "batch": files["batch"]},
        batch_sha256=files["batch"]["sha256"],
    )
    plan = tmp_path / "plan.json"
    plan_ref = write(plan, inputs)
    output = tmp_path / "results"
    import_trials(plan, output)
    review = json.loads((output / "review.json").read_text())
    assert review["plan"] == plan_ref and review["run_id"] == "real-test"
    batch = review["batches"]["local-01"]
    assert batch["task_ids"] == tasks
    assert batch["tool"]["differences"] == "shorter handle"
    assert batch["deployment_version"] == "fixture-deployment_version"
    assert batch["site_signoff"] == "fixture-site_signoff"
    assert batch["planned"] == 10 and batch["missing"] == 9
    assert other not in review["unassigned_tasks"]


def test_an_unselected_checkpoint_run_id_cannot_be_reused_for_field_trials(tmp_path, inputs):
    from dextoolbench.real_trials import import_trials

    policy = read(inputs["frozen_policy"])
    (other,) = (
        point["run_id"] for point in policy["candidates"] if point["run_id"] != policy["run_id"]
    )
    inputs["run_id"] = other
    files = inputs["batches"][0]
    edit_source(files, "log", run_id=other)
    edit_source(files, "analysis_scope", run_id=other)
    plan = tmp_path / "plan.json"
    write(plan, inputs)
    with pytest.raises(ValueError, match="run_id"):
        import_trials(plan, tmp_path / "result")


def test_all_twenty_four_tasks_preserve_the_evidence_limit_of_reported_counts(tmp_path, inputs):
    from dextoolbench.prepare_sources import TASKS
    from dextoolbench.real_trials import import_trials

    policy = read(inputs["frozen_policy"])
    inputs["batches"] = []
    for i, task in enumerate(TASKS):
        files = field_files(tmp_path / f"real-{i}", policy, task=task, batch_id=f"batch-{i}")
        rows = []
        for trial in range(1, 6):
            data = field_trial(trial=trial, trial_id=f"test-{i}-{trial}")
            if trial == 1:
                data.update(
                    status="completed", goals_reached=10, termination_reason="done", samples=None
                )
            elif trial == 2:
                data.update(status="failed", goals_reached=0, termination_reason="fall", samples=[])
            rows.append(data)
        tasks = read(files["log"])["tasks"]
        tasks[task]["trials"] = rows
        edit_source(files, "log", tasks=tasks)
        inputs["batches"].append(files)
    plan = tmp_path / "plan.json"
    write(plan, inputs)
    output = tmp_path / "test-only"
    totals = import_trials(plan, output)["overall"]
    assert totals["measured"] == 120 and totals["missing"] == 0
    assert totals["completed"] == totals["failed"] == 24
    assert totals["aborted"] == 72
    assert totals["completion_pct"] == 20
    assert totals["mean_progress_pct"] == 68
    review = json.loads((output / "review.json").read_text())
    assert not review["unassigned_tasks"]
    for index, batch in enumerate(review["batches"].values()):
        assert batch["reported_only"] == [f"test-{index}-1"]
