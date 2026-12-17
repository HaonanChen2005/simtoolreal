"""Synthetic end-to-end comparison to the #20 reader and #21 formal campaign."""

import json
from pathlib import Path

import pytest

from dextoolbench.tests.test_figure7 import (  # noqa: F401 - shared pytest fixtures
    archive_log, campaign_files, controlled_attempt, formal_plan, reports, selection,
)
from dextoolbench.tests.test_real_trials import TASK, edit_source, field_files, field_trial, read, write
from dextoolbench.trial_report import summarize


@pytest.fixture
def inputs(tmp_path, formal_plan):
    from dextoolbench.eval_m6s import campaign_report

    root = Path(formal_plan["output_dir"])
    write(root / "plan.json", formal_plan)
    campaign = write(root / "campaign.json", campaign_report(formal_plan))
    policy = formal_plan["policy"]["frozen_policy"]
    files = field_files(tmp_path, read(policy))
    return {"run_id": "real-test", "frozen_policy": policy, "formal_sim": campaign, "batches": [files]}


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


@pytest.mark.parametrize("fault", [
    "scope", "config_sha256", "checkpoint_sha256", "group_id", "missing", "source", "formal_plan",
    "policy_file", "campaign_file", "selected_run", "simulation_run", "policy_reference", "training_file",
])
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
        inputs["run_id"] = frozen["run_id"] if fault == "selected_run" else formal["campaign"]["run_id"]
    if fault != "campaign_file":
        inputs["formal_sim"] = write(Path(inputs["formal_sim"]["path"]), formal)
    plan = tmp_path / "plan.json"
    write(plan, inputs)
    output = tmp_path / "results"
    with pytest.raises((KeyError, ValueError)):
        import_trials(plan, output)
    assert not output.exists()


def test_batched_review_shows_failed_missing_and_aborted_without_double_counting_retests(tmp_path, inputs):
    from dextoolbench.real_trials import import_trials

    policy = read(inputs["frozen_policy"])
    first = inputs["batches"][0]
    tasks = read(first["log"])["tasks"]
    tasks[TASK]["trials"].append(field_trial(
        trial_id="missing-02", trial=2, status="missing", termination_reason="not_started",
        goals_reached=0, elapsed_sec=None, samples=None,
    ))
    tasks[TASK]["retests"] = [field_trial(
        trial_id="repeat-01", run_id="another", retest_of="stop-001", retest_reason="tracking restored",
        status="completed", termination_reason="finished", goals_reached=10, samples=None,
    )]
    edit_source(first, "log", tasks=tasks)
    task = "hammer/mallet_hammer/swing_side"
    second = field_files(tmp_path, policy, task=task, batch_id="local-02")
    tasks = read(second["log"])["tasks"]
    tasks[task]["trials"] = [field_trial(
        trial_id="other-01", status="failed", termination_reason="fall", goals_reached=0,
        samples=[], elapsed_sec=1.5,
    )]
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
    assert review["batches"]["local-01"]["measured"] == review["batches"]["local-01"]["aborted"] == 1
    assert review["batches"]["local-01"]["missing"] == 4
    assert review["batches"]["local-01"]["retests"] == 1
    assert review["batches"]["local-02"]["failed"] == 1
    assert review["batches"]["local-02"]["aborted"] == 0
    assert review["batches"]["local-02"]["task_ids"] == [task]
    assert len(review["unassigned_tasks"]) == 22
