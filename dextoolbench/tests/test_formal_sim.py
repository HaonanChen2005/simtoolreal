"""Issue 21. Test-only records in a temporary directory, without Kit or policy execution."""

import json
from pathlib import Path

import pytest

from dextoolbench.tests.test_figure7 import (  # noqa: F401
    archive_log, campaign_files, controlled_attempt, formal_plan, reports, selection,
)


@pytest.fixture
def saved(formal_plan):
    from dextoolbench.eval_m6s import campaign_report

    directory = Path(formal_plan["output_dir"])
    (directory / "plan.json").write_text(json.dumps(formal_plan))
    path = directory / "campaign.json"
    path.write_text(json.dumps(campaign_report(formal_plan)))
    return path


def test_verified_summary_keeps_240_independent_trials_and_their_sources(saved):
    from dextoolbench.eval_m6s import verify_formal_campaign
    from dextoolbench.prepare_sources import sha256

    report = verify_formal_campaign(saved)
    assert report["scope"] == "formal_sim"
    assert report["overall"]["measured"] == 240 and report["overall"]["missing"] == 0
    assert len(report["sources"]) == len(report["tasks"]) == 24
    # Six tasks with five completions each. All other attempts end at the first goal.
    assert report["overall"]["mean_progress_pct"] == report["overall"]["completion_pct"] == 12.5
    assert report["overall"]["mean_elapsed_sec"] == 2.0
    assert report["overall"]["termination_reasons"] == {"max_successes": 30, "timeout": 210}
    hammer = report["tasks"]["hammer/claw_hammer/swing_down"]
    assert hammer["mean_progress_pct"] == hammer["completion_pct"] == 50
    assert hammer["mean_elapsed_sec"] == 2.0
    assert hammer["termination_reasons"] == {"max_successes": 5, "timeout": 5}
    assert [r["trial"] for r in hammer["trials"]] == list(range(1, 11))
    row = hammer["trials"][4]
    source = Path(row["source"])
    assert sha256(source) == report["sources"][str(source)]
    assert {**json.loads(source.read_text())["trials"][4], "source": str(source)} == row
    assert (row["goals_reached"], row["total_goals"], row["policy_steps"]) == (37, 37, 120)
    assert (row["threshold_m"], row["comparison"]) == (0.015, "<=")


def test_a_complete_checkpoint_evaluation_is_not_a_formal_campaign(reports):
    from dextoolbench.eval_m6s import verify_formal_campaign

    with pytest.raises(ValueError, match="formal_sim"):
        verify_formal_campaign(reports[0])


@pytest.mark.parametrize("edit", ["summary", "source", "source_hash"])
def test_formal_summary_must_match_the_recorded_single_task_files(saved, edit):
    from dextoolbench.eval_m6s import verify_formal_campaign

    report = json.loads(saved.read_text())
    source = next(iter(report["sources"]))
    if edit == "source":
        path = Path(source)
        path.write_text(path.read_text() + "\n")
    elif edit == "source_hash":
        report["sources"][source] = "0" * 64
    else:
        report["overall"]["mean_progress_pct"] = 100
    saved.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="summary"):
        verify_formal_campaign(saved)


def test_a_task_file_without_a_run_is_rejected_as_invalid_input(saved):
    from dextoolbench.eval_m6s import verify_formal_campaign

    source = Path(next(iter(json.loads(saved.read_text())["sources"])))
    source.write_text("{}")
    with pytest.raises(ValueError, match="run"):
        verify_formal_campaign(saved)
