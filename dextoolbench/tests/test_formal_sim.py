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
    assert report["overall"]["mean_elapsed_sec"] == pytest.approx(37 / 240)
    assert report["overall"]["termination_reasons"] == {"max_successes": 30, "fall": 210}
    hammer = report["tasks"]["hammer/claw_hammer/swing_down"]
    assert hammer["mean_progress_pct"] == hammer["completion_pct"] == 50
    assert hammer["mean_elapsed_sec"] == pytest.approx(31 / 60)
    assert hammer["termination_reasons"] == {"max_successes": 5, "fall": 5}
    assert [r["trial"] for r in hammer["trials"]] == list(range(1, 11))
    row = hammer["trials"][4]
    source = Path(row["source"])
    assert sha256(source) == report["sources"][str(source)]
    assert {**json.loads(source.read_text())["trials"][4], "source": str(source)} == row
    assert (row["goals_reached"], row["total_goals"], row["policy_steps"]) == (37, 37, 60)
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


def test_fresh_trial_numbers_do_not_make_checkpoint_motion_a_formal_rollout(formal_plan, reports):
    from dextoolbench.eval_m6s import campaign_report

    task = "hammer/claw_hammer/swing_down"
    path = Path(formal_plan["tasks"][task]["path"])
    raw = json.loads(path.read_text())
    candidate = json.loads((reports[0].parent / task / "eval.json").read_text())
    raw["run"]["motion"] = candidate["run"]["motion"]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="motion"):
        campaign_report(formal_plan)


def test_trial_counts_without_the_ordered_goal_trace_cannot_pass(formal_plan):
    from dextoolbench.eval_m6s import campaign_report

    path = Path(formal_plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    raw = json.loads(path.read_text())
    raw["goal_trace"] = []
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="goal"):
        campaign_report(formal_plan)


@pytest.mark.parametrize("fault", ["distance", "miss", "order", "pose", "activation", "premature", "trial"])
def test_ordered_progress_requires_the_actual_b_goals_and_inclusive_15_mm_rule(formal_plan, fault):
    from dextoolbench.eval_m6s import campaign_report

    path = Path(formal_plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    raw = json.loads(path.read_text())
    trace = raw["goal_trace"]
    if fault == "distance":
        trace[0].update(minimum_distance_m=0.0150001, arrival_distance_m=0.0150001)
    elif fault == "miss":
        trace[37]["minimum_distance_m"] = 0.015
    elif fault == "order":
        trace[1]["goal_index"] = 3
    elif fault == "pose":
        trace[3]["pose"][0] += 0.05
    elif fault == "activation":
        trace[1]["activated_after_policy_step"] += 1
    elif fault == "premature":
        trace[36]["arrival_policy_step"] -= 1
    else:
        trace[0]["trial"] = 2
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="goal"):
        campaign_report(formal_plan)


def test_a_matching_digest_cannot_substitute_for_the_motion_replay(formal_plan):
    from dextoolbench.eval_m6s import campaign_report
    from dextoolbench.prepare_sources import sha256

    path = Path(formal_plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    raw = json.loads(path.read_text())
    motion = Path(raw["run"]["motion"]["path"])
    motion.write_text("missing frames")
    raw["run"]["motion"]["sha256"] = sha256(motion)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="motion"):
        campaign_report(formal_plan)


@pytest.mark.parametrize("fault", ["pose", "distance", "action_goal", "goal", "duplicate", "short", "action"])
def test_replay_reconstructs_the_current_and_next_goal_per_policy_decision(formal_plan, fault):
    import gzip
    from dextoolbench.eval_m6s import campaign_report
    from dextoolbench.prepare_sources import sha256

    path = Path(formal_plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    raw = json.loads(path.read_text())
    motion = Path(raw["run"]["motion"]["path"])
    with gzip.open(motion, "rt") as stream:
        frames = [json.loads(line) for line in stream]
    # First arrival happens at step 24. The resulting action targets goal 2.
    if fault == "pose":
        frames[24]["object_pose"][0] += 0.02
    elif fault == "distance":
        frames[24]["distance_m"] = 0.0150001
    elif fault == "action_goal":
        frames[24]["action_goal_index"] = 1
    elif fault == "goal":
        frames[24]["goal_index"] = 2
    elif fault == "duplicate":
        frames.append(frames[-1])
    elif fault == "short":
        frames.pop(20)
    else:
        frames[24]["action"].pop()
    with gzip.open(motion, "wt") as stream:
        for frame in frames:
            stream.write(json.dumps(frame) + "\n")
    raw["run"]["motion"]["sha256"] = sha256(motion)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="motion"):
        campaign_report(formal_plan)


@pytest.mark.parametrize("reason", ["max_successes", "not_run", "unknown", "fall+fall"])
def test_an_incomplete_rollout_must_have_a_simulation_failure_reason(formal_plan, reason):
    from dextoolbench.eval_m6s import campaign_report

    path = Path(formal_plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    raw = json.loads(path.read_text())
    raw["trials"][1]["termination_reason"] = reason
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="termination"):
        campaign_report(formal_plan)


@pytest.mark.parametrize("kind", ["grasp_box", "object_urdf", "visual_mesh", "table_urdf", "collision_meshes"])
def test_unchanged_recorded_hash_does_not_hide_a_different_asset(formal_plan, tmp_path, kind):
    from dextoolbench.eval_m6s import campaign_report

    path = Path(formal_plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    raw = json.loads(path.read_text())
    record = raw["inputs"][kind]
    if kind == "collision_meshes":
        record = record[0]
    changed = tmp_path / "other"
    changed.write_text("wrong asset")
    record["path"] = str(changed)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="changed"):
        campaign_report(formal_plan)


@pytest.mark.parametrize("field", ["start_pose", "first_goal", "collision_shapes", "policy_scale"])
def test_each_reset_must_correspond_to_the_given_tool_and_trajectory(formal_plan, field):
    from dextoolbench.eval_m6s import campaign_report

    path = Path(formal_plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    raw = json.loads(path.read_text())
    reset = raw["resets"][4]
    reset[field] = {
        "start_pose": [0, 0, 0, 0, 0, 0, 1], "first_goal": [0, 0, 0, 0, 0, 0, 1],
        "collision_shapes": 1, "policy_scale": [0, 0, 0],
    }[field]
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="reset"):
        campaign_report(formal_plan)


@pytest.mark.parametrize("field", ["z_offset_m", "start_pose", "first_goal", "last_goal", "policy_scale",
                                   "trace_goals", "output_dir"])
def test_even_consistent_edits_across_all_tasks_cannot_override_the_released_inputs(formal_plan, field):
    from dextoolbench.eval_m6s import campaign_report

    for item in formal_plan["tasks"].values():
        path = Path(item["path"])
        raw = json.loads(path.read_text())
        if field in ("output_dir", "trace_goals"):
            raw["run"][field] = False if field == "trace_goals" else "/different"
        elif field == "z_offset_m":
            raw["inputs"][field] = 0.05
        else:
            raw["inputs"][field][0] += 0.01
        path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        campaign_report(formal_plan)


def test_read_only_formal_verification_command_prints_a_report_only_on_success(saved):
    import subprocess
    import sys

    command = [sys.executable, "-m", "dextoolbench.eval_m6s", "verify", str(saved)]
    valid = subprocess.run(command, capture_output=True, text=True)
    assert valid.returncode == 0, valid.stderr
    assert json.loads(valid.stdout) == json.loads(saved.read_text())
    saved.write_text("{}")
    invalid = subprocess.run(command, capture_output=True, text=True)
    assert invalid.returncode == 2 and not invalid.stdout
    assert "summary" in invalid.stderr and saved.read_text() == "{}"


@pytest.mark.parametrize("edit", ["flag", "boolean_group", "detached_plan"])
def test_only_the_original_experimental_run_can_be_handed_to_field_analysis(saved, edit, tmp_path):
    from dextoolbench.eval_m6s import verify_formal_campaign

    plan_path = saved.with_name("plan.json")
    if edit == "flag":
        plan_path.write_text(json.dumps({**json.loads(plan_path.read_text()), "test_only": True}))
    elif edit == "boolean_group":
        report = json.loads(saved.read_text())
        report["campaign"]["group_id"] = False
        saved.write_text(json.dumps(report))
    else:
        (tmp_path / "plan.json").write_text(plan_path.read_text())
        (tmp_path / "campaign.json").write_text(saved.read_text())
        saved = tmp_path / "campaign.json"
    with pytest.raises(ValueError):
        verify_formal_campaign(saved)


@pytest.mark.parametrize("fault", ["absent", "reset_pose", "wrong_goal", "wrong_step", "extra_action"])
def test_last_hit_needs_the_pre_reset_pose_without_an_extra_action(formal_plan, fault):
    from dextoolbench.eval_m6s import campaign_report

    path = Path(formal_plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    raw = json.loads(path.read_text())
    trial = raw["trials"][0]
    if fault == "absent":
        trial.pop("terminal_frame", None)
    elif fault == "reset_pose":
        trial["terminal_frame"]["object_pose"] = raw["resets"][0]["start_pose"]
    elif fault == "wrong_goal":
        trial["terminal_frame"]["goal_index"] = 1
    elif fault == "wrong_step":
        trial["terminal_frame"]["step"] -= 1
    else:
        trial["terminal_frame"]["action"] = [0] * 27
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="terminal|motion"):
        campaign_report(formal_plan)


def test_final_joint_positions_have_the_same_width_as_the_motion(formal_plan):
    from dextoolbench.eval_m6s import campaign_report

    path = Path(formal_plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    raw = json.loads(path.read_text())
    raw["trials"][0]["terminal_frame"].pop("q_rad", None)
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="terminal|motion"):
        campaign_report(formal_plan)
