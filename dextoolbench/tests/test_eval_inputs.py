"""Issue 07. Inspect the selected evaluation before starting Isaac Sim."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from dextoolbench.data_paths import OFFICIAL_TRAJECTORIES, REPO
from dextoolbench.eval_inputs import resolve_inputs
from dextoolbench.prepare_sources import sha256

trimesh = pytest.importorskip("trimesh")

TASK = "hammer/claw_hammer/swing_down"
OFFICIAL_TOOL = REPO / "assets/urdf/dextoolbench/hammer/claw_hammer"
OFFICIAL_TRAJECTORY = OFFICIAL_TRAJECTORIES / f"{TASK}.json"


@pytest.fixture
def policy(tmp_path):
    config = tmp_path / "config.yaml"
    checkpoint = tmp_path / "model.pth"
    config.write_text("train: {params: {}}\ntask: {name: SimToolReal}")
    checkpoint.write_bytes(b"fixture checkpoint")
    return {"config_path": config, "checkpoint_path": checkpoint}


def test_original_inputs_use_the_registered_grasp_box_and_all_goals(policy):
    selected = resolve_inputs(TASK, **policy)
    assert selected.platform == "kuka-sharpa"
    assert selected.task == TASK
    assert (
        Path(selected.object_urdf.path) == OFFICIAL_TOOL / "claw_hammer_decomposed.urdf"
    )
    assert len(selected.collision_meshes) == 5
    assert selected.tool_frame == "H"
    assert selected.grasp_box.path == str(REPO / "dextoolbench/objects.py")
    assert selected.policy_scale == pytest.approx([2.5, 0.5625, 0.375])
    assert selected.trajectory.sha256 == sha256(OFFICIAL_TRAJECTORY)
    assert selected.checkpoint.sha256 == sha256(policy["checkpoint_path"])
    assert selected.start_pose[2] == pytest.approx(0.5743193171844398)
    assert len(selected.goals) == 37
    assert selected.goals[0][2] == pytest.approx(0.6504194051494152)


def write_trajectory(path, visual_mesh):
    path.write_text(
        json.dumps(
            {
                "task": TASK,
                "tool_frame": "H",
                "mesh_sha256": sha256(visual_mesh),
                "frame": "world",
                "quaternion_order": "xyzw",
                "position_unit": "m",
                "start_pose": [0.1, 0.08, 0.55, 0, 0, 0, 1],
                "goals": [[0.1, 0.08, z, 0, 0, 0, 1] for z in (0.66, 0.67, 0.68)],
            }
        )
    )


@pytest.fixture
def alternate(tmp_path):
    visual = tmp_path / "visual.obj"
    collision = tmp_path / "part.obj"
    trimesh.creation.box([0.16, 0.04, 0.02]).export(visual)
    collision.write_bytes(visual.read_bytes())
    urdf = tmp_path / "tool.urdf"
    urdf.write_text("""<robot name="claw_hammer">
      <link name="claw_hammer">
        <visual><geometry><mesh filename="visual.obj"/></geometry></visual>
        <collision><geometry><mesh filename="part.obj"/></geometry></collision>
      </link></robot>""")
    box = tmp_path / "grasp_box.json"
    box.write_text(
        json.dumps(
            {
                "frame": "H",
                "mesh_sha256": sha256(visual),
                "collision_parts": 1,
                "size_m": [0.12, 0.04, 0.02],
                "object_base_size_m": 0.04,
                "policy_scale": [3, 1, 0.5],
            }
        )
    )
    trajectory = tmp_path / "diagnostic.json"
    write_trajectory(trajectory, visual)
    return {"object_urdf": urdf, "grasp_box": box, "trajectory_path": trajectory}


def test_switch_all_inputs_and_identify_actual_versions(tmp_path, policy, alternate):
    other = tmp_path / "model2.pth"
    other.write_bytes(b"second fixture checkpoint")
    policy["checkpoint_path"] = other
    selected = resolve_inputs(
        TASK,
        platform="kuka-sharpa",
        **policy,
        **alternate,
        z_offset=0.01,
        downsample_factor=2,
    )
    assert selected.checkpoint.sha256 == sha256(other)
    assert Path(selected.object_urdf.path) == alternate["object_urdf"]
    assert selected.visual_mesh.sha256 == sha256(tmp_path / "visual.obj")
    assert [p.path for p in selected.collision_meshes] == [str(tmp_path / "part.obj")]
    assert selected.grasp_box.sha256 == sha256(alternate["grasp_box"])
    assert selected.policy_scale == pytest.approx([3, 1, 0.5])
    assert selected.trajectory.sha256 == sha256(alternate["trajectory_path"])
    assert selected.start_pose == pytest.approx([0.1, 0.08, 0.56, 0, 0, 0, 1])
    assert [goal[2] for goal in selected.goals] == [0.66, 0.68]


@pytest.mark.parametrize(
    "filename",
    [
        "config.yaml",
        "model.pth",
        "tool.urdf",
        "visual.obj",
        "part.obj",
        "grasp_box.json",
        "diagnostic.json",
    ],
)
@pytest.mark.parametrize("empty", [False, True])
def test_missing_or_empty_inputs_fail_with_their_path(
    policy, alternate, tmp_path, filename, empty
):
    source = tmp_path / filename
    if empty:
        source.write_bytes(b"")
    else:
        source.unlink()
    with pytest.raises((ValueError, FileNotFoundError), match=str(source)):
        resolve_inputs(TASK, **policy, **alternate)


@pytest.mark.parametrize(
    "change",
    [
        ("claw_hammer", "mallet_hammer"),
        ('<mesh filename="visual.obj"/>', '<box size="1 1 1"/>'),
        ('filename="part.obj"', 'filename="part.obj" scale="1000 1000 1000"'),
        ("<visual>", '<visual><origin xyz="0.05 0 0"/></visual><visual>'),
        ("<collision>", '<collision><origin xyz="0.05 0 0"/>'),
        ("</robot>", ""),
    ],
)
def test_invalid_or_mismatched_urdf_points_to_the_asset(policy, alternate, change):
    path = alternate["object_urdf"]
    path.write_text(path.read_text().replace(*change))
    with pytest.raises(ValueError, match="tool.urdf"):
        resolve_inputs(TASK, **policy, **alternate)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("frame", "camera"),
        ("mesh_sha256", "other-version"),
        ("collision_parts", 5),
        ("object_base_size_m", 1.0),
        ("size_m", [120, 40, 20]),
        ("policy_scale", [0.12, 0.04, 0.02]),
        ("policy_scale", [-3, 1, 0.5]),
        ("policy_scale", [3, 1, True]),
        ("policy_scale", [3, 0.5]),
        ("policy_scale", [3, float("nan"), 0.5]),
        ("policy_scale", None),
    ],
)
def test_grasp_box_must_match_the_metric_mesh_and_policy_scale(
    policy, alternate, field, value
):
    box = alternate["grasp_box"]
    data = json.loads(box.read_text())
    data[field] = value
    box.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="grasp_box.json"):
        resolve_inputs(TASK, **policy, **alternate)


@pytest.mark.parametrize("source", ["grasp_box", "trajectory_path"])
@pytest.mark.parametrize("bad_json", ["{", "[]", "null"])
def test_bad_json_identifies_file(policy, alternate, source, bad_json):
    path = alternate[source]
    path.write_text(bad_json)
    with pytest.raises(ValueError, match=str(path)):
        resolve_inputs(TASK, **policy, **alternate)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task", "hammer/claw_hammer/swing_side"),
        ("tool_frame", "H0"),
        ("mesh_sha256", "another-version"),
        ("frame", "camera"),
        ("position_unit", "mm"),
        ("quaternion_order", "wxyz"),
    ],
)
def test_reject_wrong_task_mesh_or_coordinates(policy, alternate, field, value):
    path = alternate["trajectory_path"]
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"diagnostic.json.*{field}"):
        resolve_inputs(TASK, **policy, **alternate)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("start_pose", [0.1, 0, 0.5, 0, 0, 0, 0]),
        ("start_pose", [0, 0, 0.5]),
        ("goals", []),
        ("goals", [[0, 0, 0.7, 0, 0, 0, 2]]),
        ("goals", [[0, 0, 0.7, 0, 0, 0, 1], [0, 0, float("nan"), 0, 0, 0, 1]]),
        ("goals", None),
    ],
)
def test_validate_every_pose_before_downsampling(policy, alternate, field, value):
    path = alternate["trajectory_path"]
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"diagnostic.json.*{field}"):
        resolve_inputs(TASK, **policy, **alternate, downsample_factor=2)


@pytest.mark.parametrize(
    ("task", "kwargs", "error"),
    [
        ("brush/claw_hammer/swing_down", {}, "brush/claw_hammer/swing_down"),
        ("hammer/claw_hammer/flip_over", {}, "hammer/claw_hammer/flip_over"),
        (TASK, {"platform": "m6s-wuji"}, "m6s-wuji"),
        (TASK, {"downsample_factor": 0}, "downsample_factor"),
        (TASK, {"downsample_factor": -1}, "downsample_factor"),
        (TASK, {"z_offset": float("inf")}, "z_offset"),
    ],
)
def test_incompatible_selectors_never_fall_back(policy, task, kwargs, error):
    with pytest.raises(ValueError, match=error):
        resolve_inputs(task, **policy, **kwargs)


@pytest.mark.parametrize("omitted", ["grasp_box", "trajectory_path"])
def test_custom_tool_never_implicitly_borrows_official_data(policy, alternate, omitted):
    del alternate[omitted]
    with pytest.raises(ValueError, match=omitted):
        resolve_inputs(TASK, **policy, **alternate)


def test_select_a_new_trajectory_for_the_official_tool(policy, tmp_path):
    path = tmp_path / "diagnostic.json"
    write_trajectory(path, OFFICIAL_TOOL / "claw_hammer.obj")
    choice = resolve_inputs(TASK, **policy, trajectory_path=path)
    assert choice.trajectory.path == str(path)
    assert len(choice.goals) == 3
    assert choice.policy_scale == pytest.approx([2.5, 0.5625, 0.375])

    write_trajectory(path, OFFICIAL_TOOL / "claw_hammer_decomposed.urdf")
    with pytest.raises(ValueError, match="mesh_sha256"):
        resolve_inputs(TASK, **policy, trajectory_path=path)


def test_official_trajectory_on_custom_asset_needs_matching_alignment(
    policy, alternate
):
    alternate["trajectory_path"] = OFFICIAL_TRAJECTORY
    with pytest.raises(ValueError, match="reference_urdf_sha256"):
        resolve_inputs(TASK, **policy, **alternate)

    box = alternate["grasp_box"]
    data = json.loads(box.read_text())
    data["reference_urdf_sha256"] = sha256(
        OFFICIAL_TOOL / "claw_hammer_decomposed.urdf"
    )
    box.write_text(json.dumps(data))
    choice = resolve_inputs(TASK, **policy, **alternate)
    assert len(choice.goals) == 37
    assert choice.policy_scale == pytest.approx([3, 1, 0.5])


@pytest.mark.parametrize("failure", ["malformed", "other-scale", "translated"])
def test_reject_broken_or_unrelated_collision_geometry(
    policy, alternate, tmp_path, failure
):
    path = tmp_path / "part.obj"
    if failure == "malformed":
        path.write_text("not a triangle mesh")
    else:
        part = trimesh.creation.box([0.16, 0.04, 0.02])
        if failure == "other-scale":
            part.apply_scale(1000)
        else:
            part.apply_translation([0, 0.1, 0])
        part.export(path)
    with pytest.raises(ValueError, match="part.obj|tool.urdf"):
        resolve_inputs(TASK, **policy, **alternate)


def command(policy, alternate):
    args = [
        sys.executable,
        "-m",
        "dextoolbench.eval_isaacsim",
        "--check_inputs",
        "--platform",
        "kuka-sharpa",
        "--object_category",
        "hammer",
        "--object_name",
        "claw_hammer",
        "--task_name",
        "swing_down",
    ]
    for option, path in {**policy, **alternate}.items():
        args.extend([f"--{option}", str(path)])
    return args


def test_entry_point_reports_inputs_without_launching_isaac(policy, alternate):
    write_checkpoint(policy["checkpoint_path"])
    cmd = [
        *command(policy, alternate),
        "--downsample_factor",
        "2",
        "--z_offset",
        "0.01",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    manifest = json.loads(result.stdout)
    assert manifest["platform"] == "kuka-sharpa"
    assert manifest["tool_frame"] == "H"
    assert manifest["checkpoint"]["sha256"] == sha256(policy["checkpoint_path"])
    assert manifest["grasp_box"]["path"] == str(alternate["grasp_box"])
    assert manifest["scale_source"] == "grasp_box.json:policy_scale"
    assert manifest["object_base_size_m"] == 0.04
    assert manifest["policy_scale"] == [3, 1, 0.5]
    assert manifest["z_offset_m"] == 0.01
    assert manifest["downsample_factor"] == 2
    assert manifest["goal_count"] == 2
    assert manifest["first_goal"][2] == 0.66
    assert manifest["last_goal"][2] == 0.68
    assert manifest["trajectory"]["sha256"] == sha256(alternate["trajectory_path"])


@pytest.mark.parametrize("unsafe", ["official", "alias", "eval"])
def test_reject_results_that_would_overwrite_inputs(
    policy, alternate, tmp_path, unsafe
):
    before = alternate["trajectory_path"].read_bytes()
    directory = tmp_path / "result"
    args = command(policy, alternate)
    if unsafe == "official":
        directory = OFFICIAL_TOOL
    elif unsafe == "alias":
        directory.symlink_to(OFFICIAL_TRAJECTORIES, target_is_directory=True)
    else:
        directory.mkdir()
        (directory / "eval.json").hardlink_to(alternate["trajectory_path"])
    result = subprocess.run(
        [*args, "--output_dir", str(directory)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and str(directory) in result.stderr
    assert alternate["trajectory_path"].read_bytes() == before


def test_recording_does_not_write_through_an_output_alias(tmp_path):
    from dextoolbench.eval_inputs import check_evaluation_output

    (tmp_path / "videos").symlink_to(OFFICIAL_TOOL, target_is_directory=True)
    with pytest.raises(FileExistsError, match="videos"):
        check_evaluation_output(tmp_path, capture_video=True)


def test_recording_needs_an_explicit_output_directory():
    from dextoolbench.eval_inputs import check_evaluation_output

    with pytest.raises(ValueError, match="--output_dir"):
        check_evaluation_output(None, capture_video=True)


def test_goal_trace_requires_an_output_directory(policy, alternate):
    result = subprocess.run(
        [*command(policy, alternate), "--trace_goals"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--trace_goals requires --output_dir" in result.stderr


def test_reject_zero_episodes_before_launch(policy, alternate):
    result = subprocess.run(
        [*command(policy, alternate), "--num_episodes", "0"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "--num_episodes" in result.stderr


def write_checkpoint(path, actions=29):
    torch = pytest.importorskip("torch", minversion="2.6")

    torch.save(
        {
            0: {
                "model": {
                    "running_mean_std.running_mean": torch.zeros(140),
                    "a2c_network.mu.bias": torch.zeros(actions),
                }
            }
        },
        path,
    )


@pytest.mark.parametrize("fault", ["corrupt", "wrong_robot"])
def test_bad_policy_is_rejected_even_with_a_readable_backup(policy, alternate, fault):
    path = policy["checkpoint_path"]
    write_checkpoint(path.with_suffix(".pth.old"))
    if fault == "wrong_robot":
        write_checkpoint(path, actions=27)
    result = subprocess.run(
        command(policy, alternate), check=False, capture_output=True, text=True
    )
    assert result.returncode != 0 and str(path) in result.stderr


@pytest.mark.parametrize(
    "contents",
    [
        "train: [",
        "task: {name: SimToolReal}",
        "train: {params: {}}\nplatform: m6s-wuji",
        "train: {params: {}}\ntask: {env: {objectBaseSize: 1.0}}",
    ],
)
def test_invalid_config_reports_the_selected_file(policy, alternate, contents):
    config = policy["config_path"]
    config.write_text(contents)
    write_checkpoint(policy["checkpoint_path"])
    result = subprocess.run(
        command(policy, alternate), check=False, capture_output=True, text=True
    )
    assert result.returncode != 0 and str(config) in result.stderr


@pytest.mark.parametrize(
    "source",
    [
        "B/derived/hammer/claw_hammer/swing_down/v1/demo/rgb",
        "C/derived/hammer/claw_hammer/swing_down/v1/mesh",
        "runs/kuka-sharpa/example/checkpoints",
        "B/datasets",
        "C/datasets",
        "m6s-20261218-04/0_m6s_wuji_sapg/nn",
        "m6s-20261218-04/0_m6s_wuji_sapg/last",
        "m6s-20261218-04/0_m6s_wuji_sapg/recovery",
    ],
)
@pytest.mark.parametrize("alias", [False, True])
def test_evaluation_cannot_share_a_data_or_checkpoint_directory(
    tmp_path, source, alias
):
    from dextoolbench.eval_inputs import check_evaluation_output

    target = tmp_path / source
    target.mkdir(parents=True)
    if alias:
        link = tmp_path / "alias"
        link.symlink_to(target, target_is_directory=True)
        target = link
    with pytest.raises(ValueError, match=str(target)):
        check_evaluation_output(target / "output", capture_video=False)
    check_evaluation_output(
        tmp_path / "runs/kuka-sharpa/example/evals", capture_video=False
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("numObservations", 134),
        ("numActions", 27),
        ("numStates", 156),
        (
            "obsList",
            [
                "joint_vel",
                "joint_pos",
                "prev_action_targets",
                "palm_pos",
                "palm_rot",
                "object_rot",
                "fingertip_pos_rel_palm",
                "keypoints_rel_palm",
                "keypoints_rel_goal",
                "object_scales",
            ],
        ),
        ("stateList", ["joint_pos"]),
        ("armMovingAverage", 0.5),
        ("handMovingAverage", 0.75),
        ("dofSpeedScale", 3.0),
    ],
)
def test_declared_policy_layout_must_match_the_selected_robot(
    policy, alternate, field, value
):
    config = policy["config_path"]
    config.write_text(
        json.dumps({"train": {"params": {}}, "task": {"env": {field: value}}})
    )
    with pytest.raises(ValueError, match=f"{config}.*{field}"):
        resolve_inputs(TASK, **policy, **alternate)


@pytest.mark.parametrize(
    ("force", "expected"),
    [(True, "table_narrow.urdf"), (False, "table_narrow_nail.urdf")],
)
def test_declared_scene_includes_the_table_passed_to_isaac(policy, force, expected):
    selected = resolve_inputs(TASK, **policy, force_table_urdf=force)
    table = REPO / "assets/urdf" / expected
    assert selected.manifest()["table_urdf"] == {
        "path": str(table),
        "sha256": sha256(table),
    }


def test_interrupted_evaluation_preserves_partial_and_unstarted_trials(
    policy, tmp_path
):
    from dextoolbench.eval_isaacsim import EvaluationLog

    path = tmp_path / "ten_goals.json"
    write_trajectory(path, OFFICIAL_TOOL / "claw_hammer.obj")
    data = json.loads(path.read_text())
    data["goals"] = [data["goals"][0]] * 10
    path.write_text(json.dumps(data))
    inputs = resolve_inputs(TASK, **policy, trajectory_path=path)
    log = EvaluationLog(inputs, scope="regression", num_episodes=3)
    log.finish(10, 9, "max_successes")
    log.interrupt(8, 7)
    report = log.summary()
    assert [t["status"] for t in report["trials"]] == [
        "completed",
        "aborted",
        "missing",
    ]
    assert [t["progress_pct"] for t in report["trials"]] == [100.0, 80.0, None]
    assert [t["trial"] for t in report["trials"]] == [1, 2, 3]
    assert report["trials"][1]["termination_reason"] == "operator_stop"
    assert report["trials"][2]["elapsed_sec"] is None
    assert report["avg_goal_pct"] == 90
    assert report["episode_lengths"] == [9, 7]
    assert report["avg_time_sec"] == pytest.approx(8 / 60)


def test_no_score_if_interrupted_before_reset(policy):
    from dextoolbench.eval_isaacsim import EvaluationLog

    log = EvaluationLog(
        resolve_inputs(TASK, **policy), scope="checkpoint", num_episodes=2
    )
    log.interrupt(0, None)
    report = log.summary()
    assert [t["status"] for t in report["trials"]] == ["missing", "missing"]
    assert report["episode_goal_pcts"] == report["episode_lengths"] == []
    assert report["avg_goal_pct"] is None and report["avg_time_sec"] is None


def test_run_records_resolved_output_commit_and_source_content(tmp_path):
    from dextoolbench.prepare_sources import run_metadata

    files = ["dextoolbench/eval_inputs.py", "dextoolbench/eval_isaacsim.py"]
    run = run_metadata(tmp_path, files)
    assert run["output_dir"] == str(tmp_path.resolve())
    assert (
        run["git_commit"]
        == subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip()
    )
    assert run["code_sha256"] == {path: sha256(REPO / path) for path in files}


def test_recorded_revision_is_frozen_before_the_first_trial(
    policy, tmp_path, monkeypatch
):
    from dextoolbench.eval_isaacsim import EvaluationLog

    selected = resolve_inputs(TASK, **policy)
    log = EvaluationLog(
        selected, scope="regression", num_episodes=1, output_dir=tmp_path
    )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    # Simulate the checkout becoming unavailable while the rollout runs.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "unavailable"))
    log.finish(37, 540, "max_successes")
    record = log.summary()["run"]
    assert record["git_commit"] == revision
    assert record["output_dir"] == str(tmp_path)
    assert record["code_sha256"]["dextoolbench/eval_isaacsim.py"] == sha256(
        REPO / "dextoolbench/eval_isaacsim.py"
    )


def test_pre_sampled_trajectory_cannot_be_downsampled_again(policy, alternate):
    path = alternate["trajectory_path"]
    data = json.loads(path.read_text())
    data["sampling_hz"] = 3
    path.write_text(json.dumps(data))
    selected = resolve_inputs(TASK, **policy, **alternate)
    assert len(selected.goals) == 3
    with pytest.raises(ValueError, match="already sampled"):
        resolve_inputs(TASK, **policy, **alternate, downsample_factor=2)


def test_per_task_reports_preserve_the_explicit_campaign_id(policy):
    from dextoolbench.eval_isaacsim import EvaluationLog

    log = EvaluationLog(
        resolve_inputs(TASK, **policy), scope="checkpoint", num_episodes=1,
        run_id="epoch-3000-first",
    )
    log.interrupt(0, None)
    assert log.summary()["run"]["run_id"] == "epoch-3000-first"


@pytest.mark.parametrize("scope", ["formal_sim", "checkpoint"])
def test_preflight_rejects_unidentifiable_campaigns(policy, alternate, scope):
    result = subprocess.run(
        [*command(policy, alternate), "--scope", scope],
        check=False,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert "--run_id" in result.stderr.split("error:")[-1]
