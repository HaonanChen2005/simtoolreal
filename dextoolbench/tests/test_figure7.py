"""Issue 20. Synthetic, temporary files for the plot and selection contract only."""

import json
from pathlib import Path

import pytest


def write_jsonl(directory, name, rows):
    (directory / name).write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def archive_log(tmp_path):
    identity = dict(experiment_id="fixture-only", attempt_id="fixture-only")
    logs = tmp_path / "fixture-only" / "0_m6s_wuji_sapg"
    logs.mkdir(parents=True)
    epochs = [
        dict(**identity, epoch=1, log_frame=0, frame=393216, mean_reward=None, success_tolerance=0.075),
        dict(**identity, epoch=2, log_frame=393216, frame=786432, mean_reward=12.5, success_tolerance=0.075),
        dict(**identity, epoch=3, log_frame=786432, frame=1179648, mean_reward=11, success_tolerance=0.0675),
    ]
    archives = [
        dict(**identity, epoch=2, frame=786432, kind="best", path="nn/model.pth", sha256="a" * 64),
        dict(**identity, epoch=3, frame=1179648, kind="final", path="nn/end.pth", sha256="b" * 64),
    ]
    write_jsonl(logs, "epochs.jsonl", epochs)
    write_jsonl(logs, "checkpoints.jsonl", archives)
    return logs, epochs, archives


def test_figure_uses_end_of_collection_and_unscaled_episode_reward(archive_log):
    from dextoolbench.figure7 import training_curve

    logs, _, _ = archive_log
    rows = training_curve(logs, checkpoint_sha256="a" * 64)
    assert [(row["frame"], row["mean_reward"]) for row in rows] == [(393216, None), (786432, 12.5)]
    assert rows[-1]["log_frame"] == 393216
    assert rows[-1]["success_tolerance"] == 0.075


@pytest.mark.parametrize("corruption", [
    "log_frame", "sample_reuse", "physics_steps", "wrong_attempt", "missing_epoch",
    "duplicate_epoch", "wrong_archive", "nonfinite_reward", "bad_tolerance", "evaluation_steps",
])
def test_inconsistent_training_and_checkpoint_counts_are_rejected(archive_log, corruption):
    from dextoolbench.figure7 import training_curve

    logs, epochs, archives = archive_log
    if corruption == "log_frame":
        epochs[1]["log_frame"] = 786432
    elif corruption == "sample_reuse":
        epochs[1]["frame"] = 851968
    elif corruption == "physics_steps":
        archives[1]["frame"] = 2359296
    elif corruption == "wrong_attempt":
        archives[1]["attempt_id"] = "other-attempt"
    elif corruption == "missing_epoch":
        del epochs[1]
    elif corruption == "duplicate_epoch":
        epochs.insert(1, epochs[0])
    elif corruption == "wrong_archive":
        archives[1]["sha256"] = "c" * 64
    elif corruption == "nonfinite_reward":
        epochs[1]["mean_reward"] = float("nan")
    elif corruption == "bad_tolerance":
        epochs[-1]["success_tolerance"] = -0.1
    else:
        epochs[-1]["frame"] = archives[-1]["frame"] = 1179648 + 599
    write_jsonl(logs, "epochs.jsonl", epochs)
    write_jsonl(logs, "checkpoints.jsonl", archives)
    with pytest.raises(ValueError):
        training_curve(logs, checkpoint_sha256="b" * 64)


@pytest.fixture
def resumed_log(archive_log):
    logs, epochs, archives = archive_log
    child = logs.parents[1] / "retry-only" / logs.name
    child.mkdir(parents=True)
    retry = dict(experiment_id="fixture-only", attempt_id="retry-only")
    source = logs.parent / archives[0]["path"]
    source.parent.mkdir(exist_ok=True)
    source.write_text("fixture epoch 2")
    archives[0]["sha256"] = descriptor(source)["sha256"]
    write_jsonl(logs, "checkpoints.jsonl", archives)
    parent = dict(attempt_id="fixture-only", epoch=2, frame=786432, **descriptor(source))
    launch = dict(run_id="retry-only", checkpoint_load_mode="resume",
                  checkpoint=str(source), checkpoint_sha256=parent["sha256"])
    (child.parent / "run.json").write_text(json.dumps(launch))
    write_jsonl(child, "resume.jsonl", [dict(**retry, parent=parent)])
    hashes = dict.fromkeys(("model", "assymetric_vf_nets", "optimizer", "central_value_train", "env_state",
                            "scaler", "trackers", "epoch", "frame", "last_mean_rewards", "resume_config"), "e" * 64)
    # SHA-256 of the serialized parent counters 2 and 786432.
    hashes.update(epoch="d4735e3a265e16eee03f59718b9b5d03019c07d8b6c51f90da3a666eec13ab35",
                  frame="aa1e50acc912c068b32084afd413707c0df309829e6f9cf24d5bb382ff6841f3")
    write_jsonl(child, "restore-state.jsonl", [dict(**retry, source=hashes, restored=hashes)])
    write_jsonl(child, "epochs.jsonl", [{**epochs[-1], **retry, "mean_reward": 22.0}])
    write_jsonl(child, "checkpoints.jsonl", [{**archives[-1], **retry, "sha256": "d" * 64}])
    return child


def test_resume_keeps_the_parent_prefix_and_never_splices_in_a_later_sibling(resumed_log):
    from dextoolbench.figure7 import training_curve

    child = resumed_log
    rows = training_curve(child, checkpoint_sha256="d" * 64)
    assert [r["mean_reward"] for r in rows] == [None, 12.5, 22.0]
    assert [r["attempt_id"] for r in rows] == ["fixture-only", "fixture-only", "retry-only"]
    resume = json.loads((child / "resume.jsonl").read_text())
    resume["parent"]["sha256"] = "b" * 64
    write_jsonl(child, "resume.jsonl", [resume])
    with pytest.raises(ValueError):
        training_curve(child, checkpoint_sha256="d" * 64)


def test_weights_only_launch_is_not_a_resumed_curve(resumed_log):
    from dextoolbench.figure7 import training_curve

    launch = resumed_log.parent / "run.json"
    launch.write_text(json.dumps({**json.loads(launch.read_text()), "checkpoint_load_mode": "weights"}))
    with pytest.raises(ValueError, match="resume"):
        training_curve(resumed_log, checkpoint_sha256="d" * 64)


@pytest.mark.parametrize("field", ["run_id", "checkpoint", "checkpoint_sha256", "parent_bytes"])
def test_resume_requires_the_exact_archive_selected_at_launch(resumed_log, field):
    from dextoolbench.figure7 import training_curve

    path = resumed_log.parent / "run.json"
    launch = json.loads(path.read_text())
    if field == "parent_bytes":
        Path(launch["checkpoint"]).write_text("fixture epoch 3")
    else:
        launch[field] = "c" * 64 if field == "checkpoint_sha256" else "different"
        path.write_text(json.dumps(launch))
    with pytest.raises(ValueError):
        training_curve(resumed_log, checkpoint_sha256="d" * 64)


@pytest.mark.parametrize("fault", ["wrong_attempt", "missing_critic", "changed_curriculum", "missing_proof",
                                   "wrong_counters", "empty_digests"])
def test_resume_requires_matching_model_optimizer_and_curriculum_state(resumed_log, fault):
    from dextoolbench.figure7 import training_curve

    path = resumed_log / "restore-state.jsonl"
    state = json.loads(path.read_text())
    if fault == "wrong_attempt":
        state["attempt_id"] = "other"
    elif fault == "missing_critic":
        for state_key in ("source", "restored"):
            del state[state_key]["central_value_train"]
    elif fault == "changed_curriculum":
        state["restored"]["env_state"] = "f" * 64
    elif fault == "wrong_counters":
        state["restored"]["frame"] = state["source"]["frame"] = "f" * 64
    elif fault == "empty_digests":
        state["restored"]["model"] = state["source"]["model"] = ""
    if fault == "missing_proof":
        path.rename(path.with_suffix(".hold"))
    else:
        write_jsonl(resumed_log, path.name, [state])
    with pytest.raises(ValueError, match="restore"):
        training_curve(resumed_log, checkpoint_sha256="d" * 64)


def descriptor(path):
    import hashlib

    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def controlled_attempt(archive_log, request):
    """Isolated identities for arithmetic tests. No simulator or learned weights."""
    logs, epochs, archives = archive_log
    if getattr(request, "param", None) in ("cpu-writer", "empty-writer"):
        return cpu_writer_attempt(logs.parent, epochs, request)
    run = logs.parent
    files = {
        "m6s_usd": run / "robot.test-only", "model": run / "model.test-only",
        "config": run / ".hydra/config.yaml",
    }
    files["config"].parent.mkdir()
    import os
    if os.environ.get("M6S_USD"):
        files["m6s_usd"] = Path(os.environ["M6S_USD"]).resolve()
        files["model"] = files["m6s_usd"].with_name("model.json")
    else:
        for name in ("m6s_usd", "model"):
            files[name].write_text("fixture-only " + name)
    config = {
        "env": {
            "assets": {"robot_profile": "m6s-wuji", "object_urdf": ""},
            "scene": {"num_envs": 24576}, "reset": {"fixed_trajectory_file": ""},
            "termination": {"eval_success_tolerance": None},
        },
        "agent": {"params": {"config": {
            "name": logs.name, "num_actors": 24576, "expl_coef_block_size": 4096,
            "horizon_length": 16, "minibatch_size": 98304, "central_value_config": {"minibatch_size": 98304},
        }}},
    }
    files["config"].write_text(json.dumps(config))
    resolved = run / "resolved.yaml"
    resolved.write_text(json.dumps(config))
    inputs = {key: descriptor(p) for key, p in files.items()}
    manifest = dict(run_id=run.name, experiment=logs.name, check_only=False,
                    task="Isaacsimenvs-SimToolReal-M6S-Direct-v0", agent="rl_games_sapg_cfg_entry_point",
                    config_sha256=descriptor(resolved)["sha256"], asset_sha256=inputs["m6s_usd"]["sha256"],
                    model_sha256=inputs["model"]["sha256"])
    (run / "run.json").write_text(json.dumps(manifest))
    policies = []
    for archive in archives:
        dest = run / archive["path"]
        dest.parent.mkdir(exist_ok=True)
        dest.write_text("arithmetic fixture only " + str(archive["epoch"]))
        archive["sha256"] = descriptor(dest)["sha256"]
        policy = {
            "group_id": 0, "epoch": archive["epoch"], "frame": archive["frame"], "diagnostic_only": False,
            "lineage": {k: archive[k] for k in ("experiment_id", "attempt_id")},
        }
        policies.append(({**inputs, "checkpoint": descriptor(dest)}, policy))
    write_jsonl(logs, "checkpoints.jsonl", archives)
    return run, policies


def test_policy_binding_reconciles_the_chosen_archive_and_hydra_attempt(controlled_attempt):
    from dextoolbench.figure7 import training_binding

    run, policies = controlled_attempt
    inputs, policy = policies[0]
    training = training_binding(inputs, policy)
    assert training["run"] == descriptor(run / "run.json")
    assert training["resolved"] == descriptor(run / "resolved.yaml")
    assert training["archive"]["kind"] == "best"
    assert training["epoch"]["log_frame"] == 393216
    assert training["epoch"]["frame"] == 786432
    assert training["epoch"]["mean_reward"] == 12.5


@pytest.mark.parametrize("mode", ["weights", "resume"])
def test_loading_a_checkpoint_cannot_be_reported_as_a_fresh_experiment(controlled_attempt, mode):
    from dextoolbench.figure7 import training_binding

    run, policies = controlled_attempt
    parent = policies[0][0]["checkpoint"]
    path = run / "run.json"
    launch = json.loads(path.read_text())
    launch.update(checkpoint=parent["path"], checkpoint_sha256=parent["sha256"], checkpoint_load_mode=mode)
    path.write_text(json.dumps(launch))
    with pytest.raises(ValueError, match="resume"):
        training_binding(*policies[1])


def test_recovery_archive_is_for_lineage_only(controlled_attempt, archive_log):
    from dextoolbench.figure7 import training_binding, training_curve

    logs, _, archives = archive_log
    archives[0]["kind"] = "recovery"
    write_jsonl(logs, "checkpoints.jsonl", archives)
    assert training_curve(logs, checkpoint_sha256=archives[0]["sha256"])[-1]["epoch"] == 2
    with pytest.raises(ValueError, match="recovery"):
        training_binding(*controlled_attempt[1][0])


@pytest.mark.parametrize("fault", [
    "edited_config", "edited_checkpoint", "edited_resolved", "wrong_epoch", "wrong_frame", "wrong_robot",
    "wrong_group", "wrong_attempt", "untrained", "diagnostic", "check_only", "wrong_scale",
])
def test_edited_or_mixed_training_sources_do_not_count(controlled_attempt, fault):
    from dextoolbench.figure7 import training_binding

    run, policies = controlled_attempt
    inputs, policy = policies[0]
    if fault.startswith("edited"):
        field = fault.split("_")[-1]
        target = run / "resolved.yaml" if field == "resolved" else Path(inputs[field]["path"])
        target.write_text(target.read_text() + " ")
    elif fault == "wrong_epoch":
        policy["epoch"] = 3
    elif fault == "wrong_frame":
        policy["frame"] = 393216
    elif fault == "wrong_robot":
        inputs["m6s_usd"] = inputs["model"]
    elif fault == "wrong_group":
        policy["group_id"] = 50
    elif fault == "wrong_attempt":
        policy["lineage"]["attempt_id"] = "other"
    elif fault == "untrained":
        policy.update(epoch=0, frame=0)
    elif fault == "diagnostic":
        policy["diagnostic_only"] = True
    elif fault == "check_only":
        manifest = run / "run.json"
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "check_only": True}))
    else:
        manifest = run / "run.json"
        resolved = run / "resolved.yaml"
        bad = json.loads(resolved.read_text())
        bad["agent"]["params"]["config"]["horizon_length"] = 8
        resolved.write_text(json.dumps(bad))
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "config_sha256": descriptor(resolved)["sha256"]}))
    with pytest.raises(ValueError):
        training_binding(inputs, policy)


@pytest.fixture
def campaign_files(controlled_attempt, tmp_path):
    """Independent counts made only in pytest's temporary tree. All outputs are discarded."""
    import os
    import subprocess
    from dextoolbench.eval_m6s import pinned_evaluator
    from dextoolbench.figure7 import training_binding
    from dextoolbench.prepare_sources import TASKS
    from simtoolreal_shared.task_progress import trial_record

    if not (os.environ.get("M6S_DATASET") and os.environ.get("M6S_USD")):
        pytest.skip("Set M6S_DATASET and M6S_USD for the 24-task replay fixture")
    dataset = Path(os.environ["M6S_DATASET"])
    released = json.loads(dataset.read_text())["tasks"]
    paths = []
    evaluator = pinned_evaluator(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    for index, (inputs, policy) in enumerate(controlled_attempt[1], start=1):
        inputs["dataset"] = descriptor(dataset)
        policy.update(training=training_binding(inputs, policy), actions=27, actor=134, critic=156)
        campaign = tmp_path / f"synthetic-{index}"
        plan = dict(
            scope="checkpoint", run_id=campaign.name, output_dir=str(campaign), inputs=inputs, policy=policy,
            trial_seeds=[42, 43], diagnostic_only=False, tasks={}, evaluator=evaluator,
        )
        for i, key in enumerate(TASKS):
            directory = campaign / key
            directory.mkdir(parents=True)
            item = released[key]
            files, n = item["files"], item["goal_count"]
            category, name, task = key.split("/")
            source = dict(
                **inputs, task=key, platform="m6s-wuji", goal_count=n, downsample_factor=1, z_offset_m=0.03,
                trajectory=files["trajectory"], visual_mesh=files["mesh"], object_urdf=files["tool"],
                table_urdf=files["simulation_table"], collision_meshes=files["collision"], grasp_box=files["grasp_box"],
            )
            rows = []
            for trial in (1, 2):
                success = i < 6 * index and trial == 1
                row = trial_record(
                    scope="checkpoint", platform="m6s-wuji", trial=trial, object_category=category,
                    object_name=name, task_name=task, checkpoint="sha256:" + source["checkpoint"]["sha256"],
                    trajectory="sha256:" + source["trajectory"]["sha256"], goals_reached=n if success else 0,
                    total_goals=n, elapsed_sec=2.0, status="completed" if success else "failed",
                    termination_reason="max_successes" if success else "timeout",
                )
                rows.append({**row, "policy_steps": 120})
            report = dict(
                run=dict(scope="checkpoint", run_id=campaign.name, num_episodes=2, eval_seed=42,
                         group_id=0, control_hz=60, policy=policy, diagnostic_only=False,
                         **evaluator),
                resets=[dict(trial=1, seed=42), dict(trial=2, seed=43)], inputs=source, trials=rows,
            )
            path = directory / "eval.json"
            simulation_trace(report, path)
            path.write_text(json.dumps(report))
            plan["tasks"][key] = dict(path=str(path), goal_count=n, trajectory_sha256=files["trajectory"]["sha256"])
        campaign_path = campaign / "plan.json"
        campaign_path.write_text(json.dumps(plan))
        paths.append(campaign_path)
    return paths


def test_full_task_report_preserves_all_trials_and_uses_the_task_mean(campaign_files):
    from dextoolbench.eval_m6s import campaign_report

    report = campaign_report(json.loads(campaign_files[0].read_text()))
    assert report["overall"]["measured"] == 48
    assert report["overall"]["mean_progress_pct"] == 12.5
    assert report["overall"]["planned"] == 48
    assert len(report["sources"]) == 24
    assert sorted(r["mean_progress_pct"] for r in report["tasks"].values()) == [0.0] * 18 + [50.0] * 6


@pytest.mark.parametrize("fault", ["missing", "scope", "diagnostic", "reset", "group", "file_changed", "robot",
                                    "policy", "code", "zero_frame", "unstarted", "release", "trace"])
def test_partial_or_mixed_episodes_never_create_a_figure_point(campaign_files, fault):
    from dextoolbench.eval_m6s import campaign_report

    plan = json.loads(campaign_files[0].read_text())
    task = next(iter(plan["tasks"]))
    path = Path(plan["tasks"][task]["path"])
    data = json.loads(path.read_text())
    if fault == "missing":
        del plan["tasks"][task]
    elif fault == "scope":
        data["run"]["scope"] = "formal_sim"
    elif fault == "diagnostic":
        data["run"]["diagnostic_only"] = True
    elif fault == "reset":
        data["resets"][1]["seed"] = 42
    elif fault == "group":
        data["run"]["group_id"] = 50
    elif fault == "file_changed":
        Path(plan["inputs"]["checkpoint"]["path"]).write_text("replaced")
    elif fault == "robot":
        data["inputs"]["m6s_usd"]["sha256"] = "a" * 64
    elif fault == "policy":
        data["run"]["policy"]["epoch"] += 1
    elif fault == "code":
        data["run"]["code_sha256"] = {}
    elif fault == "zero_frame":
        plan["policy"]["frame"] = 0
    elif fault == "unstarted":
        data["trials"][1].update(status="missing", progress_pct=None, elapsed_sec=None,
                                  policy_steps=None, termination_reason="not_run")
    elif fault == "release":
        plan["inputs"]["dataset"]["sha256"] = "0" * 64
    else:
        Path(data["run"]["motion"]["path"]).write_text("replaced")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        campaign_report(plan)


@pytest.fixture
def reports(campaign_files):
    from dextoolbench.eval_m6s import campaign_report

    paths = []
    for plan in campaign_files:
        report = plan.with_name("campaign.json")
        report.write_text(json.dumps(campaign_report(json.loads(plan.read_text()))))
        paths.append(report)
    return paths


def test_plot_cli_aligns_both_curves_and_keeps_each_trial_without_choosing_a_policy(reports, tmp_path):
    import csv
    import subprocess
    import sys
    from PIL import Image

    output = tmp_path / "test-only-figure"
    result = subprocess.run(
        [sys.executable, "-m", "dextoolbench.figure7", "plot", "--campaign", *map(str, reversed(reports)),
         "--output-dir", str(output)], text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert (output / "figure7.json").exists()
    figure = json.loads((output / "figure7.json").read_text())
    assert [(r["frame"], r["mean_reward"], r["mean_progress_pct"]) for r in figure["points"]] == [
        (786432, 12.5, 12.5), (1179648, 11, 25.0),
    ]
    assert figure["points"][1]["success_tolerance"] == 0.0675
    assert figure["points"][1]["report"] == descriptor(reports[1])
    with (output / "epochs.csv").open() as stream:
        epochs = list(csv.DictReader(stream))
    assert [r["frame"] for r in epochs] == ["393216", "786432", "1179648"]
    assert epochs[0]["mean_reward"] == ""
    with (output / "trials.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    assert len(trials) == 96 and len({t["task"] for t in trials}) == 24
    assert trials[-1]["frame"] == "1179648"
    assert trials[-1]["source_sha256"] == descriptor(Path(trials[-1]["source"]))["sha256"]
    with Image.open(output / "figure7.png") as image:
        assert image.width >= 1200 and image.height >= 450
        labels = image.info["Description"]
        assert "12.500%" in labels and "25.000%" in labels and "*" not in labels
    assert not (output / "policy.json").exists()


@pytest.mark.parametrize("arrival", [0, 1])
def test_small_progress_is_marked_as_warmup_only_when_recorded_at_step_zero(reports, tmp_path, arrival):
    from PIL import Image
    from dextoolbench.eval_m6s import campaign_report
    from dextoolbench.figure7 import plot

    plan = json.loads(reports[0].with_name("plan.json").read_text())
    for task, item in plan["tasks"].items():
        path = Path(item["path"])
        data = json.loads(path.read_text())
        # One hit out of the 37 claw-hammer poses in one of 48 trials.
        k = int(task == "hammer/claw_hammer/swing_down")
        data["trials"][0].update(goals_reached=k, progress_pct=100 * k / 37,
                                 status="failed", termination_reason="timeout")
        simulation_trace(data, path, first_arrival=arrival)
        path.write_text(json.dumps(data))
    reports[0].write_text(json.dumps(campaign_report(plan)))
    output = tmp_path / "early-test-only"
    plot(reports, output)
    with Image.open(output / "figure7.png") as image:
        text = image.info["Description"]
        assert "0.056%" in text and ("0.056%*" in text) == (arrival == 0)
        assert "25.000%*" not in text


@pytest.mark.parametrize("fault", ["one", "duplicate", "seeds", "code", "changed_summary", "offset", "missing_reward"])
def test_plot_refuses_incomplete_or_incomparable_points(reports, tmp_path, fault):
    from dextoolbench.eval_m6s import campaign_report
    from dextoolbench.figure7 import plot

    output = tmp_path / "invalid"
    first = reports[0]
    if fault == "one":
        reports.pop()
    elif fault == "duplicate":
        reports[1] = first
    elif fault == "changed_summary":
        first.write_text("{}")
    elif fault == "missing_reward":
        logs = tmp_path / "fixture-only" / "0_m6s_wuji_sapg"
        epochs = [json.loads(s) for s in (logs / "epochs.jsonl").read_text().splitlines()]
        epochs[1]["mean_reward"] = None
        write_jsonl(logs, "epochs.jsonl", epochs)
    else:
        path = first.with_name("plan.json")
        plan = json.loads(path.read_text())
        for task in plan["tasks"].values():
            source = Path(task["path"])
            report = json.loads(source.read_text())
            if fault == "seeds":
                plan["trial_seeds"] = [90, 91]
                report["run"]["eval_seed"] = 90
                for rows in (report["resets"], report["trials"]):
                    for row, seed in zip(rows, plan["trial_seeds"], strict=True):
                        row["seed"] = seed
            elif fault == "code":
                report["run"]["code_sha256"] = {"controlled.py": "0" * 64}
            else:
                report["inputs"]["z_offset_m"] = 0.04
            source.write_text(json.dumps(report))
        path.write_text(json.dumps(plan))
        if fault in {"offset", "code"}:
            with pytest.raises(ValueError):
                campaign_report(plan)
            return
        first.write_text(json.dumps(campaign_report(plan)))
    with pytest.raises(ValueError):
        plot(reports, output)
    assert not output.exists()


@pytest.fixture
def selection(reports, tmp_path, controlled_attempt):
    from dextoolbench.figure7 import plot

    charts = tmp_path / "test-only-chart"
    plot(reports, charts)
    review = tmp_path / "fixture-review.json"
    review.write_text(json.dumps(dict(
        reward_trend="fixture reward decreased", progress_trend="fixture progress increased",
        tolerance="remains above 1 cm", grasp="controlled observation only", lift="controlled observation only",
        manipulation="no real task", convergence="insufficient evidence", selection_reason="explicit fixture A",
        first_run=str(controlled_attempt[0] / "run.json"), adjustments=[],
    )))
    return charts / "figure7.json", review


def test_manual_selection_may_differ_from_the_higher_progress_checkpoint(selection):
    from dextoolbench.figure7 import selection_record

    figure, review = selection
    chosen = selection_record(figure=figure, run_id="synthetic-1", review=review)
    assert chosen["run_id"] == "synthetic-1" and chosen["epoch"] == 2 and chosen["frame"] == 786432
    assert chosen["scope"] == "checkpoint" and chosen["platform"] == "m6s-wuji" and chosen["group_id"] == 0
    assert chosen["review"]["selection_reason"] == "explicit fixture A"
    assert chosen["review"]["convergence"] == "insufficient evidence"
    assert chosen["figure"] == descriptor(figure)
    assert chosen["first_run"] == descriptor(Path(chosen["review"]["first_run"]))
    assert [c["mean_progress_pct"] for c in chosen["candidates"]] == [12.5, 25.0]


@pytest.mark.parametrize("fault", ["grasp", "progress_trend", "selection_reason", "adjustments",
                                    "changed_curve", "changed_data", "changed_review_source", "unknown_id"])
def test_a_decision_requires_evidence_and_a_known_version(selection, fault):
    from dextoolbench.figure7 import selection_record

    figure, review = selection
    run_id = "synthetic-1"
    notes = json.loads(review.read_text())
    if fault == "changed_curve":
        obj = json.loads(figure.read_text())
        obj["points"][0]["mean_progress_pct"] = 100
        figure.write_text(json.dumps(obj))
    elif fault == "changed_data":
        (figure.parent / "trials.csv").write_text("replaced")
    elif fault == "changed_review_source":
        notes["first_run"] = str(figure)
    elif fault == "unknown_id":
        run_id = "other-run"
    elif fault == "adjustments":
        notes["adjustments"] = [""]
    else:
        notes[fault] = " "
    review.write_text(json.dumps(notes))
    with pytest.raises(ValueError):
        selection_record(figure=figure, run_id=run_id, review=review)


def cpu_writer_attempt(directory, epochs, request):
    """Use the Issue 18 real writer with its reset-only CPU scene and NO training."""
    import os
    import tempfile
    import shutil
    from omegaconf import OmegaConf

    if not os.environ.get("M6S_TRAIN_CONFIG") or not os.environ.get("M6S_USD"):
        pytest.skip("Set M6S_TRAIN_CONFIG and M6S_USD for the CPU writer control")
    from isaacsimenvs.tests.test_sapg_checkpoints import make_agent, mark_episode

    tmp = tempfile.TemporaryDirectory(dir=directory, prefix="synthetic-writer-only-")
    request.addfinalizer(tmp.cleanup)
    run = Path(tmp.name) / "fixture-only"
    config = run / ".hydra/config.yaml"
    config.parent.mkdir(parents=True)
    original = Path(os.environ["M6S_TRAIN_CONFIG"])
    shutil.copyfile(original, config)
    resolved = run / "resolved.yaml"
    shutil.copyfile(original.parents[1] / "resolved.yaml", resolved)
    usd = Path(os.environ["M6S_USD"])
    inputs = dict(config=descriptor(config), m6s_usd=descriptor(usd), model=descriptor(usd.with_name("model.json")))
    launch = dict(run_id=run.name, experiment="0_m6s_wuji_sapg", check_only=False,
                  task="Isaacsimenvs-SimToolReal-M6S-Direct-v0", agent="rl_games_sapg_cfg_entry_point",
                  config_sha256=descriptor(resolved)["sha256"], asset_sha256=inputs["m6s_usd"]["sha256"],
                  model_sha256=inputs["model"]["sha256"])
    (run / "run.json").write_text(json.dumps(launch))
    agent, scene = make_agent(OmegaConf.load(config), run)
    policies = []
    try:
        mark_episode(agent)
        if request.param == "cpu-writer":
            # Just as in Issue 18, inject known moments to test serialization.
            # The training and optimizer step hooks still raise if called.
            import torch
            for owner in (agent, agent.central_value_net):
                tensor = next(owner.model.parameters())
                owner.optimizer.state[tensor] = dict(
                    step=torch.tensor(16.), exp_avg=torch.full_like(tensor, .03),
                    exp_avg_sq=torch.full_like(tensor, .005),
                )
        for row in epochs:
            epoch, frame = row["epoch"], row["frame"]
            agent.checkpoint_log.epoch(epoch, row["log_frame"], frame, row["mean_reward"], row["success_tolerance"])
            if epoch == 1:
                continue
            agent.epoch_num = agent.central_value_net.epoch_num = epoch
            agent.frame = agent.central_value_net.frame = frame
            scene._frame_counter = epoch * 16
            scene._current_success_tolerance = row["success_tolerance"]
            dest = run / launch["experiment"] / "nn" / f"control-{epoch}.pth"
            agent.save(str(dest.with_suffix("")))
            policy = dict(
                group_id=0, epoch=epoch, frame=frame, diagnostic_only=False,
                lineage={"experiment_id": run.name, "attempt_id": run.name},
            )
            policies.append(({**inputs, "checkpoint": descriptor(dest)}, policy))
    finally:
        agent.writer.close()
    return run, policies


@pytest.mark.parametrize("controlled_attempt", ["cpu-writer"], indirect=True)
def test_freeze_cli_copies_the_chosen_archive_and_authenticates_it_before_formal_sim(selection, controlled_attempt):
    import subprocess
    import sys
    from dextoolbench.figure7 import read_frozen_policy

    figure, review = selection
    output = controlled_attempt[0].parent / "policy-test-only"
    cmd = [
        sys.executable, "-m", "dextoolbench.figure7", "freeze", "--figure", str(figure),
        "--run-id", "synthetic-1", "--review", str(review), "--output-dir", str(output),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    manifest = output / "policy.json"
    chosen = read_frozen_policy(manifest)
    original = controlled_attempt[1][0][0]
    for key, name in (("checkpoint", "model.pth"), ("config", "config.yaml")):
        assert chosen["inputs"][key] == descriptor(output / name)
        assert chosen["inputs"][key]["sha256"] == original[key]["sha256"]
        assert not (output / name).samefile(original[key]["path"])
    assert chosen["epoch"] == 2 and chosen["frame"] == 786432
    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode == 2 and read_frozen_policy(manifest) == chosen
    (output / "model.pth").write_text("edited test-only copy")
    with pytest.raises(ValueError):
        read_frozen_policy(manifest)


def frozen_files(directory, record):
    """Serialize an arithmetic fixture for reader tests only. Contains no valid model."""
    import shutil

    directory.mkdir()
    for key, name in (("config", "config.yaml"), ("checkpoint", "model.pth")):
        path = directory / name
        shutil.copyfile(record["inputs"][key]["path"], path)
        record["inputs"][key] = descriptor(path)
    manifest = directory / "policy.json"
    manifest.write_text(json.dumps(record))
    return manifest


def simulation_trace(raw, path, *, first_arrival=None):
    """Use released goals in a temporary controlled replay, without running a policy."""
    import gzip

    inputs = raw["inputs"]
    root = Path(inputs["dataset"]["path"]).parents[2]
    for ref in (inputs["trajectory"], inputs["visual_mesh"], inputs["object_urdf"],
                inputs["grasp_box"], *inputs["collision_meshes"]):
        if "work_path" in ref:
            ref["path"] = str(root / ref.pop("work_path"))
    data = json.loads(Path(inputs["trajectory"]["path"]).read_text())
    goals = data["goals"]
    start = data["start_pose"]
    start[2] += 0.03
    scale = json.loads(Path(inputs["grasp_box"]["path"]).read_text())["policy_scale"]
    inputs.update(start_pose=start, first_goal=goals[0], last_goal=goals[-1], policy_scale=scale)
    from simtoolreal_shared.robot_profile import load_robot_profile
    profile = load_robot_profile("m6s-wuji", m6s_usd=inputs["m6s_usd"]["path"])
    for reset, trial in zip(raw["resets"], raw["trials"], strict=True):
        trial["seed"] = reset["seed"]
        reset.update(start_pose=start, first_goal=goals[0], policy_scale=scale,
                     robot_joint_names=list(profile.joint_names), robot_joint_pos=[0.] * 27,
                     collision_shapes=len(inputs["collision_meshes"]), object_urdf=inputs["object_urdf"]["path"])
    raw["goal_trace"] = []
    raw["run"].update(trace_goals=True, output_dir=str(path.parent))
    motion = path.with_name("motion.jsonl.gz")
    with gzip.open(motion, "wt", compresslevel=1) as stream:
        for trial in raw["trials"]:
            reached = trial["goals_reached"]
            complete = trial["status"] == "completed"
            steps = max(len(goals), 60) if complete else 2
            trial.update(policy_steps=steps, elapsed_sec=steps / 60,
                         termination_reason="max_successes" if complete else "fall")
            arrivals = list(range(steps - reached + 1, steps + 1)) if complete else [first_arrival] * reached
            previous = None
            for index, goal in enumerate(goals[:reached + 1], 1):
                arrival = arrivals[index - 1] if index <= reached else None
                raw["goal_trace"].append(dict(
                    trial=trial["trial"], goal_index=index, pose=goal,
                    activated_after_policy_step=previous, minimum_distance_m=0.015 if arrival is not None else 0.02,
                    arrival_policy_step=arrival, arrival_distance_m=0.015 if arrival is not None else None,
                ))
                previous = arrival
            active = 1
            for step in range(steps + 1):
                hit = step in arrivals
                distance = 0.015 if hit else 0.02
                pose = goals[active - 1].copy()
                pose[0] += distance
                frame = dict(trial=trial["trial"], step=step, object_pose=pose, distance_m=distance,
                             goal_index=active)
                if step == steps:
                    trial["terminal_frame"] = dict(frame, goal_pose=goals[active - 1], q_rad=[0] * 27)
                else:
                    frame.update(action_goal_index=active + int(hit), q_rad=[0] * 27,
                                 actor=[0] * 134, action=[0] * 27)
                    stream.write(json.dumps(frame) + "\n")
                active += int(hit)
    raw["run"]["motion"] = descriptor(motion)


@pytest.fixture
def formal_plan(selection, tmp_path):
    from copy import deepcopy
    from dextoolbench.figure7 import read_frozen_policy, selection_record

    figure, review = selection
    original = selection_record(figure=figure, run_id="synthetic-1", review=review)
    manifest = frozen_files(tmp_path / "synthetic-policy-test-only", original)
    chosen = read_frozen_policy(manifest)
    source = tmp_path / "synthetic-1/plan.json"
    plan = json.loads(source.read_text())
    output = tmp_path / "formal-test-only"
    plan.update(run_id="formal-test-only", output_dir=str(output), inputs=chosen["inputs"],
                scope="formal_sim", trial_seeds=list(range(42, 52)))
    plan["policy"]["frozen_policy"] = descriptor(manifest)
    for key, task in plan["tasks"].items():
        raw = json.loads(Path(task["path"]).read_text())
        raw["run"].update(scope="formal_sim", run_id=plan["run_id"], num_episodes=10, policy=plan["policy"])
        raw["inputs"].update(plan["inputs"])
        raw["resets"] = [dict(trial=i, seed=41 + i) for i in range(1, 11)]
        raw["trials"] = [{**deepcopy(raw["trials"][(i - 1) % 2]), "scope": "formal_sim", "trial": i}
                         for i in range(1, 11)]
        path = output / key / "eval.json"
        path.parent.mkdir(parents=True)
        simulation_trace(raw, path)
        path.write_text(json.dumps(raw))
        task["path"] = str(path)
    return plan


@pytest.mark.parametrize("fault", ["missing", "changed", "group", "reused_id", "metadata", "other_path"])
def test_formal_report_requires_the_frozen_choice_and_a_distinct_campaign(formal_plan, fault):
    from dextoolbench.eval_m6s import campaign_report

    assert campaign_report(formal_plan)["overall"]["measured"] == 240
    policy = formal_plan["policy"]
    if fault == "missing":
        del policy["frozen_policy"]
    elif fault == "changed":
        Path(formal_plan["inputs"]["checkpoint"]["path"]).write_text("changed")
    elif fault == "group":
        policy["group_id"] = 10
    elif fault == "reused_id":
        formal_plan["run_id"] = "synthetic-1"
    elif fault == "metadata":
        policy["epoch"] = 10
    else:
        formal_plan["inputs"]["config"]["path"] = formal_plan["inputs"]["model"]["path"]
    for task in formal_plan["tasks"].values():
        path = Path(task["path"])
        report = json.loads(path.read_text())
        report["run"].update(policy=policy, run_id=formal_plan["run_id"])
        report["inputs"].update(formal_plan["inputs"])
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        campaign_report(formal_plan)


@pytest.mark.parametrize("controlled_attempt", ["cpu-writer"], indirect=True)
def test_formal_preflight_accepts_only_the_frozen_cpu_control(selection, controlled_attempt):
    import subprocess
    import sys
    from dextoolbench.figure7 import freeze, read_frozen_policy

    figure, review = selection
    output = controlled_attempt[0].parent / "policy-test-only"
    freeze(figure=figure, run_id="synthetic-1", review=review, output_dir=output)
    manifest = output / "policy.json"
    chosen = read_frozen_policy(manifest)
    inputs = chosen["inputs"]
    common = [
        "--scope", "formal_sim", "--dataset", inputs["dataset"]["path"], "--m6s-usd", inputs["m6s_usd"]["path"],
        "--config-path", inputs["config"]["path"], "--checkpoint-path", inputs["checkpoint"]["path"],
        "--num-episodes", "10", "--run-id", "formal-test-only", "--output-dir", str(output.parent / "formal-test"),
    ]
    command = [sys.executable, "-m", "dextoolbench.eval_m6s", "--check-inputs", *common]
    missing = subprocess.run(command, capture_output=True, text=True)
    assert missing.returncode == 2 and "frozen" in missing.stderr
    complete = subprocess.run([*command, "--frozen-policy", str(manifest)], capture_output=True, text=True)
    assert complete.returncode == 0, complete.stderr
    plan = json.loads(complete.stdout)
    assert plan["policy"]["frozen_policy"] == descriptor(manifest)
    assert plan["policy"]["epoch"] == 2 and plan["trial_seeds"] == list(range(42, 52))
    assert not Path(plan["output_dir"]).exists()
    opts = ["--" + o[2:].replace("-", "_") if o.startswith("--") else o for o in common]
    one = subprocess.run([
        sys.executable, "-m", "dextoolbench.eval_isaacsim", "--check_inputs", "--platform", "m6s-wuji", *opts,
        "--object_category", "hammer", "--object_name", "claw_hammer", "--task_name", "swing_down",
        "--frozen_policy", str(manifest),
    ], capture_output=True, text=True)
    assert one.returncode == 0, one.stderr
    assert json.loads(one.stdout)["policy"] == plan["policy"]


@pytest.mark.parametrize("controlled_attempt", ["empty-writer"], indirect=True)
def test_zero_adam_updates_cannot_be_frozen_even_with_full_networks_and_injected_epoch_logs(selection, tmp_path):
    from dextoolbench.figure7 import freeze

    figure, review = selection
    output = tmp_path / "rejected-control"
    with pytest.raises(ValueError, match="optimizer"):
        freeze(figure=figure, run_id="synthetic-1", review=review, output_dir=output)
    assert not output.exists()


@pytest.mark.parametrize("fault", ["test_only", "diagnostic_only", "candidates", "source"])
def test_policy_reader_refuses_diagnostic_flags_and_changed_candidate_lists(formal_plan, fault):
    from dextoolbench.figure7 import read_frozen_policy

    path = Path(formal_plan["policy"]["frozen_policy"]["path"])
    saved = json.loads(path.read_text())
    if fault == "candidates":
        saved["candidates"].pop()
    elif fault == "source":
        saved["inputs"]["checkpoint"]["diagnostic_only"] = True
    else:
        saved[fault] = True
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        read_frozen_policy(path)


@pytest.mark.parametrize("source", ["run.json", "resolved.yaml", "epochs.jsonl", "checkpoints.jsonl"])
def test_frozen_reader_rechecks_the_reviewed_training_branch(formal_plan, source):
    from dextoolbench.figure7 import read_frozen_policy

    path = Path(formal_plan["policy"]["frozen_policy"]["path"])
    run = Path(formal_plan["policy"]["training"]["run"]["path"]).parent
    if source.endswith(".jsonl"):
        logs = run / "0_m6s_wuji_sapg"
        rows = [json.loads(line) for line in (logs / source).read_text().splitlines()]
        for row in rows:
            if row["epoch"] == 2:
                if source == "epochs.jsonl":
                    row["mean_reward"] = 99
                else:
                    row["kind"] = "other"
        write_jsonl(logs, source, rows)
    else:
        (run / source).write_text("{}")
    with pytest.raises(ValueError):
        read_frozen_policy(path)


def test_old_frozen_manifest_cannot_promote_recovery_weights_to_a_candidate(formal_plan):
    from dextoolbench.figure7 import read_frozen_policy

    path = Path(formal_plan["policy"]["frozen_policy"]["path"])
    record = json.loads(path.read_text())
    training = record["policy"]["training"]
    logs = Path(training["run"]["path"]).parent / "0_m6s_wuji_sapg"
    rows = [json.loads(s) for s in (logs / "checkpoints.jsonl").read_text().splitlines()]
    rows[0]["kind"] = training["archive"]["kind"] = "recovery"
    write_jsonl(logs, "checkpoints.jsonl", rows)
    figure = Path(record["figure"]["path"])
    chart = json.loads(figure.read_text())
    chart["points"][0]["policy"] = record["policy"]
    figure.write_text(json.dumps(chart))
    record["figure"] = descriptor(figure)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="recovery"):
        read_frozen_policy(path)


@pytest.mark.parametrize("fault", ["goal_trace", "edited_count", "motion", "fake_minimum"])
def test_checkpoint_progress_requires_ordered_replay_not_just_counters(campaign_files, fault):
    from dextoolbench.eval_m6s import campaign_report

    plan = json.loads(campaign_files[0].read_text())
    path = Path(plan["tasks"]["hammer/claw_hammer/swing_down"]["path"])
    data = json.loads(path.read_text())
    if fault == "goal_trace":
        data.pop("goal_trace", None)
    elif fault == "edited_count":
        data["trials"][1].update(goals_reached=37, progress_pct=100., status="completed",
                                 termination_reason="max_successes")
    elif fault == "motion":
        trace = Path(data["run"]["motion"]["path"])
        trace.write_text("fixture-only")
        data["run"]["motion"] = descriptor(trace)
    else:
        data["goal_trace"][-1]["minimum_distance_m"] = 0.019
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        campaign_report(plan)


@pytest.mark.parametrize("segment", ["candidate", "parent"])
def test_fixed_goal_in_any_training_attempt_excludes_the_checkpoint(controlled_attempt, resumed_log, segment):
    import shutil
    from dextoolbench.figure7 import training_binding

    run, policies = controlled_attempt
    child = resumed_log.parent
    (child / ".hydra").mkdir()
    for name in (".hydra/config.yaml", "resolved.yaml"):
        shutil.copyfile(run / name, child / name)
    launch = {**json.loads((run / "run.json").read_text()), **json.loads((child / "run.json").read_text())}
    (child / "run.json").write_text(json.dumps(launch))
    inputs, policy = policies[1]
    inputs["config"] = descriptor(child / ".hydra/config.yaml")
    policy["lineage"]["attempt_id"] = child.name
    archive = json.loads((resumed_log / "checkpoints.jsonl").read_text())
    archive["sha256"] = inputs["checkpoint"]["sha256"]
    write_jsonl(resumed_log, "checkpoints.jsonl", [archive])
    assert training_binding(inputs, policy)["epoch"]["epoch"] == 3

    target = child if segment == "candidate" else run
    resolved = target / "resolved.yaml"
    config = json.loads(resolved.read_text())
    config["env"]["reset"]["fixed_goal_pose"] = [0, 0, 1, 1, 0, 0, 0]
    for name in (".hydra/config.yaml", "resolved.yaml"):
        (target / name).write_text(json.dumps(config))
    manifest = target / "run.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "config_sha256": descriptor(resolved)["sha256"]}))
    inputs["config"] = descriptor(child / ".hydra/config.yaml")
    with pytest.raises(ValueError, match="random|procedural"):
        training_binding(inputs, policy)


@pytest.mark.parametrize("tamper", ["network", "robot", "commit", "dirty", "missing"])
def test_campaign_rechecks_all_code_against_the_pinned_commit(campaign_files, tamper):
    from dextoolbench.eval_m6s import campaign_report

    plan = json.loads(campaign_files[0].read_text())
    for item in plan["tasks"].values():
        path = Path(item["path"])
        raw = json.loads(path.read_text())
        run = raw["run"]
        if tamper == "commit":
            run["git_commit"] = "a" * 40
        elif tamper == "dirty":
            run["local_changes"] = True
        elif tamper == "missing":
            run["code_sha256"] = {"arbitrary.py": "f" * 64}
        else:
            key = ("rl_games/rl_games/algos_torch/network_builder.py" if tamper == "network"
                   else "isaacsimenvs/tasks/simtoolreal/m6s/__init__.py")
            run["code_sha256"][key] = "0" * 64
        plan["evaluator"] = {key: run[key] for key in plan["evaluator"]}
        path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        campaign_report(plan)


@pytest.mark.parametrize("fault", [
    "flagged_input", "flagged_reset", "flagged_goal", "flagged_policy", "invalid_seed",
    "boolean_group", "empty_role", "formal_role", "unrecognized_archive", "unsorted_robot",
])
def test_only_the_planned_robot_seed_and_roles_can_contribute(campaign_files, fault):
    from dextoolbench.eval_m6s import campaign_report

    plan = json.loads(campaign_files[0].read_text())
    if fault == "flagged_policy":
        plan["policy"]["test_only"] = True
    elif fault == "boolean_group":
        plan["policy"]["group_id"] = False
    elif fault == "invalid_seed":
        plan["trial_seeds"] = [-1, 0]
    elif fault == "empty_role":
        del plan["inputs"]["m6s_usd"]
    elif fault == "formal_role":
        plan["policy"]["frozen_policy"] = dict(plan["inputs"]["config"])
    elif fault == "unrecognized_archive":
        logs = Path(plan["policy"]["training"]["run"]["path"]).parent / "0_m6s_wuji_sapg"
        archives = [json.loads(s) for s in (logs / "checkpoints.jsonl").read_text().splitlines()]
        archives[0]["kind"] = plan["policy"]["training"]["archive"]["kind"] = "synthetic"
        write_jsonl(logs, "checkpoints.jsonl", archives)
    for item in plan["tasks"].values():
        path = Path(item["path"])
        raw = json.loads(path.read_text())
        raw["run"].update(policy=plan["policy"], eval_seed=plan["trial_seeds"][0])
        for reset, row, seed in zip(raw["resets"], raw["trials"], plan["trial_seeds"], strict=True):
            reset["seed"] = row["seed"] = seed
        if fault == "flagged_input":
            raw["inputs"]["trajectory"]["test_only"] = True
        elif fault == "flagged_reset":
            raw["resets"][0]["diagnostic_only"] = True
        elif fault == "flagged_goal":
            raw["goal_trace"][0]["test_only"] = True
        elif fault == "unsorted_robot":
            raw["resets"][0]["robot_joint_names"] = ["wrong"] * 27
        path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        campaign_report(plan)
