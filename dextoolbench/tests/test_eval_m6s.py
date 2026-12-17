"""Issue 20. Use the released inputs and a temporary untrained SAPG policy."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from dextoolbench.prepare_sources import sha256


@pytest.fixture(scope="module")
def diagnostic(tmp_path_factory):
    if not (os.environ.get("M6S_USD") and os.environ.get("M6S_DATASET")):
        pytest.skip("Set M6S_USD and M6S_DATASET to the verified assembly and B release")
    from deployment.tests.test_wuji_sapg import untrained_archive

    usd = os.environ["M6S_USD"]
    directory = tmp_path_factory.mktemp("untrained")
    _, _, config, checkpoint = untrained_archive(directory, usd, 1)
    return dict(m6s_usd=usd, config_path=config, checkpoint_path=checkpoint,
                dataset=os.environ["M6S_DATASET"], run_id="untrained-test-only")


def single(**options):
    cmd = [sys.executable, "-m", "dextoolbench.eval_isaacsim", "--check_inputs",
           "--platform", "m6s-wuji", "--object_category", "spatula",
           "--object_name", "flat_spatula", "--task_name", "flip_over"]
    for key, value in options.items():
        cmd.extend((f"--{key}", str(value)))
    return subprocess.run(cmd, text=True, capture_output=True)


def test_single_task_uses_versioned_wuji_robot_and_the_repaired_trajectory(diagnostic):
    result = single(**diagnostic, scope="regression")
    assert result.returncode == 0, result.stderr
    record = json.loads(result.stdout)
    assert record["platform"] == "m6s-wuji"
    assert record["goal_count"] == 46
    assert record["dataset"]["sha256"] == "83907479f7239bdb9c16ebb61a0849fccf300b233e05d0b07666291e8cb99e92"
    assert record["trajectory"]["sha256"] == "eaf36917a6e50285f2b79ddd782c2084bd668da0c698cf7927b4f95554ac515c"
    assert record["m6s_usd"]["sha256"] == sha256(Path(diagnostic["m6s_usd"]))
    assert record["model"]["sha256"] == sha256(Path(diagnostic["m6s_usd"]).with_name("model.json"))
    assert record["checkpoint"]["sha256"] == sha256(diagnostic["checkpoint_path"])
    assert record["policy"] == dict(group_id=0, epoch=0, frame=0, actions=27, actor=134, critic=156,
                                    diagnostic_only=True)


@pytest.mark.parametrize("scope", ["checkpoint", "formal_sim"])
def test_zero_step_policy_cannot_be_promoted_to_an_experiment(diagnostic, scope, tmp_path):
    result = single(**diagnostic, scope=scope, output_dir=tmp_path, num_episodes=10)
    assert result.returncode == 2 and "untrained" in result.stderr
    assert not (tmp_path / "eval.json").exists()


def test_counters_alone_do_not_prove_that_a_policy_was_trained(diagnostic, tmp_path):
    import torch

    archive = torch.load(diagnostic["checkpoint_path"], weights_only=False, map_location="cpu")
    archive[0].update(epoch=10, frame=3932160)
    edited = tmp_path / "edited-test-only.pth"
    torch.save(archive, edited)
    result = single(**{**diagnostic, "checkpoint_path": edited}, scope="checkpoint", output_dir=tmp_path)
    assert result.returncode == 2 and "training" in result.stderr


def test_cpu_batch_check_preserves_the_exact_24_tasks_without_starting_kit(diagnostic, tmp_path):
    cmd = [sys.executable, "-m", "dextoolbench.eval_m6s", "--check-inputs",
           "--scope", "regression", "--output-dir", str(tmp_path / "diagnostic"),
           "--num-episodes", "2", "--eval-seed", "42"]
    for key, value in diagnostic.items():
        cmd.extend(("--" + key.replace("_", "-"), str(value)))
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    campaign = json.loads(result.stdout)
    assert not (tmp_path / "diagnostic").exists()
    assert campaign["scope"] == "regression" and campaign["diagnostic_only"] is True
    assert campaign["policy"]["group_id"] == 0 and campaign["policy"]["frame"] == 0
    assert campaign["trial_seeds"] == [42, 43]
    assert len(campaign["tasks"]) == 24
    assert sum(t["goal_count"] for t in campaign["tasks"].values()) == 958
    assert campaign["tasks"]["spatula/flat_spatula/flip_over"]["goal_count"] == 46


def test_batch_keeps_the_original_plan_but_never_scores_an_isaac_startup_failure(tmp_path):
    from dextoolbench.eval_m6s import run_campaign

    # Only the external process boundary is substituted. No policy is loaded.
    task = "hammer/claw_hammer/swing_down"
    output = tmp_path / "startup-only"
    plan = dict(
        scope="regression", run_id="startup-only", output_dir=str(output),
        inputs={name: {"path": str(tmp_path / name)}
                for name in ("config", "checkpoint", "m6s_usd", "dataset")},
        trial_seeds=[42, 43], diagnostic_only=True,
        tasks={task: {"path": str(output / task / "eval.json")}},
    )

    def no_isaac(command, *, stdout, **kwargs):
        stdout.write("Isaac startup unavailable\n")
        raise subprocess.CalledProcessError(1, command)

    with pytest.raises(subprocess.CalledProcessError):
        run_campaign(plan, launcher=no_isaac)
    assert json.loads((output / "plan.json").read_text()) == plan
    assert "Isaac startup unavailable" in (output / task / "console.log").read_text()
    assert not (output / "campaign.json").exists()
    with pytest.raises(FileExistsError):
        run_campaign(plan, launcher=no_isaac)


def test_evaluation_fingerprints_policy_builder_and_initial_robot_poses():
    from types import SimpleNamespace
    from dextoolbench.data_paths import REPO
    from dextoolbench.eval_isaacsim import EvaluationLog

    log = EvaluationLog(SimpleNamespace(m6s_usd="m6s.usdc"), scope="checkpoint", num_episodes=1, trace_goals=True)
    sources = log.summary()["run"]["code_sha256"]
    for path in (
        "rl_games/rl_games/algos_torch/model_builder.py",
        "rl_games/rl_games/algos_torch/network_builder.py",
        "rl_games/rl_games/common/layers/recurrent.py",
        "isaacsimenvs/tasks/simtoolreal/m6s/__init__.py",
        "isaacsimenvs/tasks/simtoolreal/utils/termination_utils.py",
        "dextoolbench/eval_m6s.py",
    ):
        assert sources[path] == sha256(REPO / path)


def test_sim2sim_and_isaac_evaluation_share_fixed_scene_but_advance_goals_separately():
    from types import SimpleNamespace as Config
    from dextoolbench.eval_isaacsim import configure_evaluation_scene

    inputs = Config(platform="m6s-wuji", object_urdf=Config(path="tool"), table_urdf=Config(path="table"),
                    policy_scale=(1., 1., 1.), start_pose=[1, 2, 3, 0, 0, 0, 1],
                    goals=[[4, 5, 6, 0, 0, 1, 0], [2, 3, 4, 0, 0, 0, 1]])
    for trajectory in (None, "trajectory.json"):
        cfg = Config(assets=Config(), reset=Config(), domain_randomization=Config(),
                     reward=Config(), termination=Config())
        configure_evaluation_scene(cfg, inputs, trajectory_file=trajectory)
        assert cfg.assets.object_scale == (1., 1., 1.)
        assert cfg.reset.fixed_start_pose == (1, 2, 3, 1, 0, 0, 0)
        assert cfg.reset.fixed_goal_pose == (None if trajectory else (4, 5, 6, 0, 0, 0, 1))
        assert cfg.reset.fixed_trajectory_file == (trajectory or "")
        assert cfg.reward.fixed_size == (0.141, 0.03025, 0.0271)
        assert cfg.reward.fixed_size_keypoint_reward and cfg.reward.keypoint_scale == 1.5
        assert cfg.termination.eval_success_tolerance == 0.01
        assert cfg.termination.success_steps == 1 and cfg.termination.max_consecutive_successes == 2
        assert cfg.domain_randomization.force_scale == cfg.domain_randomization.torque_scale == 0.
