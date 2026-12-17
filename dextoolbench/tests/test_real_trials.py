"""Offline field-log import. All observations and approvals below are temporary test data."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest


def test_no_import_shows_the_real_plan_without_creating_results():
    result = subprocess.run(
        [sys.executable, "-m", "dextoolbench.real_trials"],
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["scope"] == "real"
    assert report["campaign"] is None
    assert report["sources"] == {}
    assert len(report["tasks"]) == 24
    for task in report["tasks"].values():
        assert task["planned"] == task["missing"] == 5
        assert task["trials"] == []
    totals = report["overall"]
    assert totals["planned"] == totals["missing"] == 120
    assert totals["measured"] == 0
    assert (
        totals["completion_pct"]
        is totals["mean_progress_pct"]
        is totals["mean_elapsed_sec"]
        is None
    )


TASK = "hammer/claw_hammer/swing_down"


def pose(x):
    return [x, 0, 0, 0, 0, 0, 1]


def field_trial(**changes):
    return {
        "trial": 1,
        "trial_id": "stop-001",
        "goals_reached": 8,
        "total_goals": 10,
        "elapsed_sec": 2.5,
        "status": "aborted",
        "termination_reason": "safety_stop",
        "samples": [{"stamp_ns": i * 100_000_000, "pose": pose(0)} for i in range(8)],
        **changes,
    }


def trial_inputs():
    return {
        "task": TASK,
        "platform": "m6s-wuji",
        "checkpoint": {"sha256": "a" * 64},
        "trajectory": {"sha256": "b" * 64},
    }


def test_safety_stop_keeps_eight_of_ten_and_the_ordered_one_hit_per_sample_rule():
    from dextoolbench.real_trials import review_trial

    row = review_trial(field_trial(), inputs=trial_inputs(), goals=[pose(0)] * 10)
    assert row["status"] == "aborted"
    assert row["trial_id"] == "stop-001"
    assert row["termination_reason"] == "safety_stop"
    assert row["progress_pct"] == 80
    assert row["elapsed_sec"] == 2.5
    assert row["verified_samples"] == 8


@pytest.mark.parametrize(
    "x,hits", [(math.nextafter(0.03, 0), 1), (0.03, 0), (math.nextafter(0.03, 1), 0)]
)
def test_compare_observed_progress_with_the_strict_three_centimetre_boundary(x, hits):
    from dextoolbench.real_trials import review_trial

    record = field_trial(samples=[{"stamp_ns": 0, "pose": pose(x)}], goals_reached=hits)
    row = review_trial(record, inputs=trial_inputs(), goals=[pose(0)] * 10)
    assert row["goals_reached"] == hits
    assert row["threshold_m"] == 0.03 and row["comparison"] == "<"
    record["goals_reached"] = 1 - hits
    with pytest.raises(ValueError, match="goals_reached"):
        review_trial(record, inputs=trial_inputs(), goals=[pose(0)] * 10)


@pytest.mark.parametrize(
    "sample",
    [
        {"stamp_ns": 0, "pose": pose(0)},
        {"stamp_ns": -1, "pose": pose(0)},
        {"stamp_ns": True, "pose": pose(0)},
        {"stamp_ns": 1, "pose": [0] * 7},
        {"stamp_ns": 1, "pose": pose(float("nan"))},
    ],
)
def test_duplicate_or_invalid_observations_cannot_advance_targets(sample):
    from dextoolbench.real_trials import review_trial

    record = field_trial(samples=[{"stamp_ns": 0, "pose": pose(0)}, sample], goals_reached=2)
    with pytest.raises(ValueError, match="sample"):
        review_trial(record, inputs=trial_inputs(), goals=[pose(0)] * 10)


def test_no_trace_marks_the_limit_of_the_review_and_missing_remains_unscored():
    from dextoolbench.real_trials import review_trial

    missing = field_trial(
        status="missing",
        termination_reason="not_started",
        goals_reached=0,
        elapsed_sec=None,
        samples=None,
    )
    failed = field_trial(status="failed", termination_reason="fall", samples=None)
    for record, pct in ((missing, None), (failed, 80)):
        row = review_trial(record, inputs=trial_inputs(), goals=[pose(0)] * 10)
        assert row["verified_samples"] is None
        assert row["progress_pct"] == pct
        assert row["elapsed_sec"] == record["elapsed_sec"]
    missing["samples"] = [{"stamp_ns": 0, "pose": pose(0.1)}]
    with pytest.raises(ValueError, match="missing"):
        review_trial(missing, inputs=trial_inputs(), goals=[pose(0)] * 10)


@pytest.mark.parametrize(
    "change",
    [
        {"trial_id": " "},
        {"total_goals": 11},
        {"total_goals": 10.0},
        {"progress_pct": 100},
        {"threshold_m": 0.015},
        {"comparison": "<="},
        {"scope": "formal_sim"},
        {"test_only": True},
        {"diagnostic_only": True},
        {"anomaly": " "},
        {"termination_reason": " "},
    ],
)
def test_reject_conflicting_identity_or_spurious_outcomes(change):
    from dextoolbench.real_trials import review_trial

    with pytest.raises(ValueError):
        review_trial(field_trial(**change), inputs=trial_inputs(), goals=[pose(0)] * 10)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def read(ref):
    return json.loads(Path(ref["path"]).read_text())


def release(tmp_path, task, batch_id):
    root = tmp_path / "C/derived" / task / "c1"
    mesh = "mesh/mesh_handle_frame/mesh_handle_frame.obj"
    trajectory = "trajectories/world-01.json"
    files = {
        mesh: write(root / mesh, "fixture mesh")["sha256"],
        "mesh/grasp_box.json": write(root / "mesh/grasp_box.json", {})["sha256"],
    }
    identity = {
        "stage": "C",
        "diagnostic_only": False,
        "task": task,
        "version": "c1",
        "batch_id": batch_id,
        "recording_id": "take-01",
        "recording_manifest_sha256": "5" * 64,
        "goal_frames": list(range(1, 11)),
    }
    tool = {"make_model": "test hammer", "match": "substitute", "differences": "shorter handle"}
    data = dict(
        **identity,
        frame="world",
        position_unit="m",
        quaternion_order="xyzw",
        tool_frame="H",
        goals=[pose(0)] * 10,
        sampling_hz=3,
        mesh_sha256=files[mesh],
    )
    files[trajectory] = write(root / trajectory, data)["sha256"]
    return write(root / "trajectories/manifest.json", dict(**identity, tool=tool, sha256=files))


def field_files(tmp_path, policy, *, task=TASK, batch_id="local-01"):
    directory = tmp_path / batch_id
    release_ref = release(tmp_path, task, batch_id)
    template = Path(".scratch/simtoolreal-reproduction/evidence/27-batch-index.json")
    batch = {k: "fixture-" + k for k in json.loads(template.read_text())}
    checkpoint = policy["inputs"]["checkpoint"]["sha256"]
    batch.update(
        batch_id=batch_id,
        task_ids=[task],
        checkpoint="sha256:" + checkpoint,
        open_items=["fixture review note"],
    )
    files = {"batch": write(directory / "index.json", batch)}
    comparison = {
        **{
            key: batch[key]
            for key in ("batch_id", "task_ids", "tool_id", "site_signoff", "checkpoint")
        },
        "batch": batch,
        "batch_sha256": files["batch"]["sha256"],
        "run_id": "identification-01",
        "inputs": {
            "batch": files["batch"],
            "usd": policy["inputs"]["m6s_usd"],
            "model": policy["inputs"]["model"],
        },
        "diagnostic_only": False,
        "retraining": "unchanged",
        **{
            role: {
                "arm": {"feedback_hz": 60},
                "hand": {"feedback_hz": 60},
                "contact": {"duration_ms": 100},
                "vision": {"valid_hz": 25},
            }
            for role in ("reference", "before", "after")
        },
    }
    files["identification"] = write(directory / "report.json", comparison)
    log = {
        "scope": "real",
        "platform": "m6s-wuji",
        "diagnostic_only": False,
        "run_id": "real-test",
        "batch_id": batch_id,
        "tool_id": batch["tool_id"],
        "tool": read(release_ref)["tool"],
        "checkpoint_sha256": checkpoint,
        "config_sha256": policy["inputs"]["config"]["sha256"],
        "group_id": 0,
        "deployment_version": batch["deployment_version"],
        "code_sha256": {"test.py": "1" * 64},
        "frame": "world",
        "tool_frame": "H",
        "position_unit": "m",
        "quaternion_order": "xyzw",
        "tolerance_m": 0.02,
        "keypoint_scale": 1.5,
        "threshold_m": 0.03,
        "comparison": "<",
        "tasks": {task: {"local_manifest": release_ref, "trials": [field_trial()]}},
    }
    files["log"] = write(directory / "log.json", log)
    scope = {
        "permitted_use": "offline_real_evaluation",
        "site_signoff": batch["site_signoff"],
        "batch_id": batch_id,
        "run_id": log["run_id"],
        "identification_run_id": comparison["run_id"],
        "batch_sha256": files["batch"]["sha256"],
        "identification_sha256": files["identification"]["sha256"],
        "log_sha256": files["log"]["sha256"],
        "c_release": batch["c_release"],
        "reviewed_manifests": {task: release_ref["sha256"]},
    }
    files["analysis_scope"] = write(directory / "analysis_scope.json", scope)
    return files


@pytest.fixture
def policy():
    return {
        "platform": "m6s-wuji",
        "group_id": 0,
        "inputs": {
            "checkpoint": {"sha256": "a" * 64},
            "config": {"sha256": "b" * 64},
            "m6s_usd": {"sha256": "d" * 64},
            "model": {"sha256": "e" * 64},
        },
    }


def test_review_batch_returns_a_traceable_task_ready_for_the_project_report(tmp_path, policy):
    from dextoolbench.real_trials import review_batch
    from dextoolbench.trial_report import summarize

    files = field_files(tmp_path, policy)
    records = review_batch(files, run_id="real-test", policy=policy)
    assert records[TASK]["handoff"]["files"] == files
    assert records[TASK]["handoff"]["identification_run_id"] == "identification-01"
    assert records[TASK]["handoff"]["open_items"] == ["fixture review note"]
    report = summarize([Path(write(tmp_path / "eval.json", records[TASK])["path"])], scope="real")
    assert report["tasks"][TASK]["inputs"]["tool"]["differences"] == "shorter handle"
    assert report["overall"]["measured"] == report["overall"]["aborted"] == 1
    assert report["overall"]["mean_progress_pct"] == 80


@pytest.mark.parametrize(
    "key", ["batch", "identification", "log", "analysis_scope", "local_manifest"]
)
def test_reject_changed_handoff_file_even_with_unchanged_identifiers(tmp_path, policy, key):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    ref = read(files["log"])["tasks"][TASK][key] if key == "local_manifest" else files[key]
    path = Path(ref["path"])
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match=path.name):
        review_batch(files, run_id="real-test", policy=policy)


def edit_source(files, key, **changes):
    """Save a different, internally hashed test handoff."""
    ref = files[key]
    files[key] = write(Path(ref["path"]), {**read(ref), **changes})
    if key != "analysis_scope":
        edit_source(files, "analysis_scope", **{key + "_sha256": files[key]["sha256"]})


@pytest.mark.parametrize(
    "key",
    [
        "site_signoff",
        "permitted_use",
        "batch_id",
        "run_id",
        "identification_run_id",
        "batch_sha256",
        "identification_sha256",
        "log_sha256",
        "c_release",
        "reviewed_manifests",
    ],
)
def test_require_authorization_for_this_batch_and_these_exact_exports(tmp_path, policy, key):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    edit_source(files, "analysis_scope", **{key: "another-batch"})
    with pytest.raises(ValueError, match=key):
        review_batch(files, run_id="real-test", policy=policy)


@pytest.mark.parametrize(
    "key,value",
    [
        ("batch_sha256", "0" * 64),
        ("batch_id", "another"),
        ("task_ids", ["another"]),
        ("tool_id", "other"),
        ("checkpoint", "other"),
        ("site_signoff", "pending"),
        ("batch", {}),
        ("diagnostic_only", True),
        ("retraining", "requested"),
        ("retraining", "review"),
        ("run_id", ""),
        ("inputs", {"batch": {}}),
    ],
)
def test_identification_must_be_the_non_diagnostic_final_comparison(tmp_path, policy, key, value):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    edit_source(files, "identification", **{key: value})
    edit_source(
        files, "analysis_scope", identification_run_id=read(files["identification"])["run_id"]
    )
    with pytest.raises(ValueError):
        review_batch(files, run_id="real-test", policy=policy)


@pytest.mark.parametrize(
    "key,value",
    [
        ("site_signoff", ""),
        ("checkpoint", "sha256:" + "c" * 64),
        ("sim2sim_report", ""),
        ("tracking_report", None),
        ("timing_record", "  "),
        ("vision_log", None),
        ("open_items", None),
        ("open_items", [""]),
        ("diagnostic_only", True),
        ("task_ids", ["wrong"]),
        ("task_ids", [TASK, TASK]),
        ("task_ids", [TASK, "marker/sharpie_marker/write_c"]),
    ],
)
def test_identification_and_scope_do_not_replace_a_complete_site_index(
    tmp_path, policy, key, value
):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    edit_source(files, "batch", **{key: value})
    batch = read(files["batch"])
    edit_source(
        files,
        "identification",
        batch=batch,
        batch_sha256=files["batch"]["sha256"],
        checkpoint=batch["checkpoint"],
        site_signoff=batch["site_signoff"],
        task_ids=batch["task_ids"],
        inputs={**read(files["identification"])["inputs"], "batch": files["batch"]},
    )
    edit_source(files, "analysis_scope", site_signoff=batch["site_signoff"])
    with pytest.raises(ValueError):
        review_batch(files, run_id="real-test", policy=policy)


@pytest.mark.parametrize(
    "key,value",
    [
        ("scope", "formal_sim"),
        ("platform", "kuka-sharpa"),
        ("diagnostic_only", True),
        ("run_id", "retest"),
        ("batch_id", "other"),
        ("tool_id", "another"),
        ("deployment_version", "other"),
        ("checkpoint_sha256", "f" * 64),
        ("config_sha256", "f" * 64),
        ("group_id", 50),
        ("group_id", False),
        ("tolerance_m", 0.01),
        ("keypoint_scale", 1),
        ("comparison", "<="),
        ("threshold_m", 0.015),
        ("code_sha256", {}),
        ("code_sha256", {"replay.py": "unknown"}),
    ],
)
def test_real_log_must_identify_the_policy_code_and_strict_real_rule(tmp_path, policy, key, value):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    edit_source(files, "log", **{key: value})
    with pytest.raises(ValueError):
        review_batch(files, run_id="real-test", policy=policy)


@pytest.mark.parametrize(
    "fault",
    [
        "tool",
        "batch_id",
        "task",
        "diagnostic_only",
        "stage",
        "goal_frames",
        "recording_id",
        "version",
        "frame",
        "tool_frame",
        "sampling_hz",
        "position_unit",
        "quaternion_order",
        "mesh_sha256",
        "empty",
        "grasp_box.json",
        "world-01.json",
        "mesh_handle_frame.obj",
    ],
)
def test_verify_the_selected_local_tool_and_trajectory_including_frame_and_units(
    tmp_path, policy, fault
):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    log = read(files["log"])
    task = log["tasks"][TASK]
    manifest = read(task["local_manifest"])
    root = Path(task["local_manifest"]["path"]).parents[1]
    if fault.endswith((".json", ".obj")):
        next(root.rglob(fault)).write_text("changed")
    else:
        if fault == "tool":
            log["tool"]["differences"] = "other"
        elif fault in ("batch_id", "task", "diagnostic_only", "stage"):
            manifest[fault] = True if fault == "diagnostic_only" else "other"
        else:
            name = "trajectories/world-01.json"
            data = json.loads((root / name).read_text())
            if fault == "empty":
                manifest["goal_frames"] = data["goal_frames"] = data["goals"] = []
            else:
                data[fault] = "other"
            manifest["sha256"][name] = write(root / name, data)["sha256"]
        task["local_manifest"] = write(Path(task["local_manifest"]["path"]), manifest)
        edit_source(files, "log", **log)
        edit_source(
            files, "analysis_scope", reviewed_manifests={TASK: task["local_manifest"]["sha256"]}
        )
    with pytest.raises(ValueError):
        review_batch(files, run_id="real-test", policy=policy)


def test_retest_keeps_its_own_identity_and_never_replaces_a_safety_abort(tmp_path, policy):
    from dextoolbench.real_trials import review_batch
    from dextoolbench.trial_report import summarize

    files = field_files(tmp_path, policy)
    tasks = read(files["log"])["tasks"]
    tasks[TASK]["retests"] = [
        field_trial(
            trial_id="retry-001",
            run_id="retest-01",
            retest_of="stop-001",
            retest_reason="tracking restored",
            anomaly="earlier safety stop",
            status="completed",
            goals_reached=10,
            termination_reason="all_goals",
            samples=None,
        )
    ]
    edit_source(files, "log", tasks=tasks)
    record = review_batch(files, run_id="real-test", policy=policy)[TASK]
    assert record["retests"][0]["progress_pct"] == 100
    assert record["retests"][0]["run_id"] == "retest-01"
    assert record["retests"][0]["retest_of"] == "stop-001"
    assert record["retests"][0]["retest_reason"] == "tracking restored"
    assert record["retests"][0]["anomaly"] == "earlier safety stop"
    report = summarize([Path(write(tmp_path / "eval.json", record)["path"])], scope="real")
    assert report["overall"]["measured"] == report["overall"]["aborted"] == 1
    assert report["overall"]["mean_progress_pct"] == 80
    assert report["overall"]["completion_pct"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"trial_id": "stop-001"},
        {"run_id": "real-test"},
        {"run_id": ""},
        {"retest_reason": " "},
        {"retest_of": "absent"},
        {"trial": 2},
    ],
)
def test_retests_require_the_original_trial_and_a_separate_run_and_reason(tmp_path, policy, change):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    tasks = read(files["log"])["tasks"]
    retry = field_trial(
        trial_id="retry", run_id="retest-01", retest_of="stop-001", retest_reason="loss"
    )
    tasks[TASK]["retests"] = [{**retry, **change}]
    edit_source(files, "log", tasks=tasks)
    with pytest.raises(ValueError):
        review_batch(files, run_id="real-test", policy=policy)


def test_check_analysis_scope_before_opening_the_field_log(tmp_path, policy):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    edit_source(files, "analysis_scope", permitted_use="offline_identification")
    files["log"]["path"] = str(tmp_path / "unavailable-log.json")
    with pytest.raises(ValueError, match="permitted_use"):
        review_batch(files, run_id="real-test", policy=policy)


@pytest.mark.parametrize("fault", ["model", "usd", "reference", "before", "after"])
def test_identification_report_binds_the_robot_and_has_field_and_both_replay_results(
    tmp_path, policy, fault
):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    if fault in ("model", "usd"):
        artifacts = read(files["identification"])["inputs"]
        artifacts[fault] = {"sha256": "c" * 64}
        edit_source(files, "identification", inputs=artifacts)
    else:
        edit_source(files, "identification", **{fault: {}})
    with pytest.raises(ValueError, match=fault):
        review_batch(files, run_id="real-test", policy=policy)


@pytest.mark.parametrize(
    "key,value",
    [
        ("frame", "robot"),
        ("position_unit", "mm"),
        ("quaternion_order", "wxyz"),
        ("tool_frame", "camera"),
    ],
)
def test_replay_requires_the_same_pose_frame_and_units_as_the_goals(tmp_path, policy, key, value):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    edit_source(files, "log", **{key: value})
    with pytest.raises(ValueError, match=key):
        review_batch(files, run_id="real-test", policy=policy)


def test_compare_each_recorded_goal_switch_and_reject_rotation_or_out_of_order_hits():
    from dextoolbench.real_trials import review_trial

    samples = [
        {"stamp_ns": 2, "pose": pose(0.5), "reached": 0},
        {"stamp_ns": 3, "pose": [0, 0, 0, 0, 0, 1, 0], "reached": 0},
        {"stamp_ns": 4, "pose": pose(0), "reached": 1},
    ]
    record = field_trial(goals_reached=1, total_goals=2, samples=samples)
    goals = [pose(0), pose(0.5)]
    assert review_trial(record, inputs=trial_inputs(), goals=goals)["progress_pct"] == 50
    samples[1]["reached"] = 1
    with pytest.raises(ValueError, match="reached"):
        review_trial(record, inputs=trial_inputs(), goals=goals)


def test_logged_trial_ids_can_repeat_their_enclosing_run_and_batch_only(tmp_path, policy):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    tasks = read(files["log"])["tasks"]
    trial = tasks[TASK]["trials"][0]
    trial.update(run_id="real-test", batch_id="local-01")
    edit_source(files, "log", tasks=tasks)
    assert (
        review_batch(files, run_id="real-test", policy=policy)[TASK]["trials"][0]["trial_id"]
        == "stop-001"
    )
    trial["batch_id"] = "other"
    edit_source(files, "log", tasks=tasks)
    with pytest.raises(ValueError, match="batch_id"):
        review_batch(files, run_id="real-test", policy=policy)


@pytest.mark.parametrize("where", ["batch", "task", "sample", "tool"])
def test_nested_diagnostics_never_enter_a_field_log(tmp_path, policy, where):
    from dextoolbench.real_trials import review_batch

    files = field_files(tmp_path, policy)
    log = read(files["log"])
    task = log["tasks"][TASK]
    target = {
        "batch": files,
        "task": task,
        "sample": task["trials"][0]["samples"][0],
        "tool": log["tool"],
    }[where]
    target["diagnostic_only"] = True
    edit_source(files, "log", **log)
    with pytest.raises(ValueError):
        review_batch(files, run_id="real-test", policy=policy)


def test_reported_elapsed_time_covers_the_pose_sample_span_to_nanosecond_precision():
    from dextoolbench.real_trials import review_trial

    samples = [{"stamp_ns": 1200, "pose": pose(0)}, {"stamp_ns": 10_000_001_200, "pose": pose(0)}]
    record = field_trial(goals_reached=2, samples=samples, elapsed_sec=0.1)
    with pytest.raises(ValueError, match="elapsed_sec"):
        review_trial(record, inputs=trial_inputs(), goals=[pose(0)] * 10)
    record["elapsed_sec"] = 9.999999999
    with pytest.raises(ValueError, match="elapsed_sec"):
        review_trial(record, inputs=trial_inputs(), goals=[pose(0)] * 10)
    record["elapsed_sec"] = 10.0
    assert review_trial(record, inputs=trial_inputs(), goals=[pose(0)] * 10)["verified_samples"] == 2
