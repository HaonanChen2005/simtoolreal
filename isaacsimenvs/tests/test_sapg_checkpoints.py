"""CPU control trials. No physics step, rollout collection, or parameter update."""

from __future__ import annotations

import gc
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import torch
from isaaclab.envs import DirectRLEnv
from omegaconf import OmegaConf
from rl_games.common import vecenv
from rl_games.torch_runner import Runner

from isaacsimenvs.utils.rlgames_utils import register_rlgames_env


def load_config():
    if path := os.environ.get("M6S_TRAIN_CONFIG"):
        return OmegaConf.load(path)
    from isaacsimenvs.tasks.simtoolreal import m6s_training_cfg

    env = m6s_training_cfg()
    training = Path(__file__).resolve().parents[1] / "cfg/train/SimToolRealSAPG.yaml"
    return OmegaConf.create({"env": {"scene": {"num_envs": env.scene.num_envs},
                                    "termination": env.termination.to_dict()},
                            "agent": OmegaConf.load(training)})


class ResetOnlyScene(DirectRLEnv):
    """Supply the Lab wrapper with known reset samples, without starting Kit."""

    def __init__(self, config):
        self.cfg = config.env
        self.scene = self.cfg.scene
        self.sim = SimpleNamespace(device="cpu")
        self.robot_profile = SimpleNamespace(name="m6s-wuji")
        self.single_observation_space = gym.spaces.Dict(
            policy=gym.spaces.Box(-10, 10, (134,)), critic=gym.spaces.Box(-10, 10, (156,))
        )
        self.single_action_space = gym.spaces.Box(-1, 1, (27,))
        self._current_success_tolerance = self.cfg.termination.success_tolerance
        self._frame_counter = self._last_curriculum_update = 0
        self._prev_episode_successes = torch.zeros(self.num_envs, dtype=torch.long)
        self.reset_count = 0

    @property
    def success_tolerance(self):
        return self._current_success_tolerance

    def reset(self):
        self.reset_count += 1
        self._prev_episode_successes.zero_()  # reset_utils records the just-ended episode
        return {"policy": torch.tensor(2.).expand(self.num_envs, 134),
                "critic": torch.tensor(4.).expand(self.num_envs, 156)}, {}

    def step(self, actions):
        raise AssertionError("a control trial must not collect experience")


def no_updates(*args):
    raise AssertionError("a control trial must not train")


def make_agent(config, directory):
    params = OmegaConf.to_container(config.agent, resolve=True)
    options = params["params"]["config"]
    options.update(device="cpu", device_name="cpu", train_dir=str(directory))
    assert (options["num_actors"], options["expl_coef_block_size"], options["horizon_length"],
            options["minibatch_size"], options["central_value_config"]["minibatch_size"]) == (
                24576, 4096, 16, 98304, 98304)
    scene = ResetOnlyScene(config)
    register_rlgames_env(scene, "cpu", 10, 1, name="checkpoint_test")
    runner = Runner()
    runner.load(params)
    runner.set_vec_env(vecenv.create_vec_env("checkpoint_test", options["num_actors"]))
    agent = runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)
    agent.scaler = torch.amp.GradScaler("cpu")
    for optimizer in (agent.optimizer, agent.central_value_net.optimizer):
        optimizer.register_step_pre_hook(no_updates)
    return agent, scene


def mark_episode(agent):
    # Broadcast views represent incomplete episodes without allocating rollout buffers.
    n = agent.num_actors
    agent.rnn_states = [torch.tensor(x).expand(1, n, 1024) for x in (3., 5.)]
    agent.obs = agent.env_reset()
    agent.obs["obs"][:, 0] = -7
    agent.dones = torch.zeros(n, dtype=torch.uint8)
    agent.current_rewards = torch.tensor(90.).expand(n, 1)
    agent.current_shaped_rewards = torch.tensor(.9).expand(n, 1)
    agent.current_lengths = torch.tensor(42.).expand(n)


class TestSapgCheckpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(gc.collect)
        self.root = Path(tmp.name)
        self.config = load_config()

    def agent(self, attempt):
        agent, scene = make_agent(self.config, self.root / attempt)
        self.addCleanup(agent.writer.close)
        return agent, scene

    def test_both_adams_normalization_and_counters_round_trip(self):
        source, scene = self.agent("initial")
        mark_episode(source)
        source.epoch_num = source.central_value_net.epoch_num = 200
        source.frame = source.central_value_net.frame = 78_643_200
        scene._frame_counter = 3200
        source.last_mean_rewards = 27.5
        source.game_rewards.update(torch.tensor([[10.], [20.]]))
        source.game_shaped_rewards.update(torch.tensor([[.1], [.2]]))
        source.game_lengths.update(torch.tensor([[22.], [24.]]))
        source.scaler.load_state_dict(dict(source.scaler.state_dict(), scale=1024., _growth_tracker=42))
        for index, owner in enumerate((source, source.central_value_net), start=1):
            owner.update_lr(index * 3e-5)
            if owner is source:
                owner.last_lr = 3e-5
            else:
                owner.lr = 6e-5
            for param in owner.model.parameters():
                with torch.no_grad():
                    param.add_(index * .001)
                owner.optimizer.state[param] = dict(
                    step=torch.tensor(float(16 * index)),
                    exp_avg=torch.full_like(param, .03 * index),
                    exp_avg_sq=torch.full_like(param, .005 * index),
                )
            for k, norm in enumerate((owner.model.running_mean_std, owner.model.value_mean_std), start=1):
                norm.running_mean.fill_(index + k)
                norm.running_var.fill_(index + 7 * k)
                norm.count.fill_(index * 100 + k)

        path = self.root / "initial" / "controlled"
        source.save(str(path))
        resumed, _ = self.agent("resumed")
        resumed.restore(str(path) + ".pth")
        for before, after in ((source.central_value_net, resumed.central_value_net), (source, resumed)):
            assert (after.epoch_num, after.frame) == (200, 78_643_200)
            torch.testing.assert_close(before.optimizer.state_dict(), after.optimizer.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(before.model.state_dict(), after.model.state_dict(), rtol=0, atol=0)
        assert (resumed.last_lr, resumed.central_value_net.lr) == (3e-5, 6e-5)
        assert resumed.scaler.state_dict() == source.scaler.state_dict()
        assert resumed.last_mean_rewards == 27.5
        for meter in ("game_rewards", "game_shaped_rewards", "game_lengths"):
            torch.testing.assert_close(getattr(resumed, meter).state_dict(), getattr(source, meter).state_dict())

    def test_reset_restores_completed_episode_successes_for_the_next_curriculum_step(self):
        from isaacsimenvs.tasks.simtoolreal.utils.termination_utils import update_tolerance_curriculum

        source, scene = self.agent("first")
        scene._frame_counter = 6000
        scene._last_curriculum_update = 3001
        scene._current_success_tolerance = .0675
        # Every environment has a last completed episode. The mean is exactly 3.
        scene._prev_episode_successes[::2] = 5
        scene._prev_episode_successes[1::2] = 1
        state = source.vec_env.get_env_state()
        scene._prev_episode_successes.zero_()
        target, task = self.agent("next")
        target.vec_env.set_env_state(state)
        target.vec_env.reset()
        assert task._frame_counter == 6000 and task._last_curriculum_update == 3001
        assert task._current_success_tolerance == .0675
        assert task._prev_episode_successes.tolist() == [5, 1] * 12288
        update_tolerance_curriculum(task)
        assert task._last_curriculum_update == task._frame_counter == 6001
        self.assertAlmostEqual(task._current_success_tolerance, .06075)
        target.vec_env.reset()
        assert not task._prev_episode_successes.any()

    def test_incompatible_or_corrupt_curriculum_is_rejected_before_changing_the_scene(self):
        trainer, scene = self.agent("first")
        env = trainer.vec_env
        snapshot = env.get_env_state()
        for key, value in (
            ("version", True), ("version", 2), ("robot_profile", "kuka-sharpa"), ("num_envs", 1),
            ("criteria", {}), ("last_update", 22), ("policy_steps", -1),
            ("policy_steps", 1.25), ("success_tolerance", float("nan")),
            ("success_tolerance", .009), ("previous_successes", torch.zeros(24576)),
            ("previous_successes", torch.zeros(1, dtype=torch.long)),
            ("previous_successes", torch.full((24576,), -1, dtype=torch.long)),
            ("previous_successes", torch.full((24576,), 51, dtype=torch.long)),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                env.set_env_state(dict(snapshot, **{key: value}))
            after = env.get_env_state()
            torch.testing.assert_close(after.pop("previous_successes"), snapshot["previous_successes"])
            self.assertEqual(after, {k: v for k, v in snapshot.items() if k != "previous_successes"})
        scene.cfg.termination.tolerance_curriculum_interval = 2000
        with self.assertRaisesRegex(ValueError, "curriculum"):
            env.set_env_state(snapshot)

    def test_resume_begins_next_epoch_with_fresh_observations_and_reset_lstm(self):
        source, scene = self.agent("initial")
        mark_episode(source)
        source.epoch_num = source.central_value_net.epoch_num = 200
        source.frame = source.central_value_net.frame = 78_643_200
        scene._frame_counter = 3200
        scene._last_curriculum_update = 3000
        scene._current_success_tolerance = .0675
        scene._prev_episode_successes.fill_(3)
        path = self.root / "initial" / "controlled"
        source.save(str(path))
        target, task = self.agent("resumed")
        target.restore(str(path) + ".pth")

        class BeforeSampling(Exception):
            pass

        def stop_before_sampling():
            raise BeforeSampling

        target.train_epoch = stop_before_sampling
        with self.assertRaises(BeforeSampling):
            target.train()

        assert (target.epoch_num, target.frame) == (201, 78_643_200)
        assert task.reset_count == 1
        assert task._frame_counter == 3200 and task._last_curriculum_update == 3000
        assert task._current_success_tolerance == .0675 and task._prev_episode_successes.eq(3).all()
        assert target.obs["obs"][:, :-1].eq(2).all()
        assert target.obs["states"][:, :-1].eq(4).all()
        for obs in target.obs.values():
            assert obs[::4096, -1].tolist() == [50, 40, 30, 20, 10, 0]
        assert target.dones.eq(1).all()
        assert len(target.rnn_states) == 2
        for state in (*target.rnn_states, target.current_rewards, target.current_shaped_rewards, target.current_lengths):
            assert state.count_nonzero().item() == 0

    def test_resume_rejects_inconsistent_sapg_groups_and_interaction_counts(self):
        source, scene = self.agent("initial")
        mark_episode(source)
        source.epoch_num = source.central_value_net.epoch_num = 200
        source.frame = source.central_value_net.frame = 78_643_200
        scene._frame_counter = 3200
        archive = source.get_full_state_weights()
        target, task = self.agent("resumed")
        for changes in (
            {"frame": 0}, {"epoch": 199}, {"central_value_train": None},
            {"env_state": dict(archive["env_state"], policy_steps=3199)},
            {"resume_config": {"group_ids": [0, 10, 20, 30, 40, 50]}},
        ):
            with self.subTest(field=next(iter(changes))), self.assertRaises(ValueError):
                target.set_full_state_weights(dict(archive, **changes))
        assert task._frame_counter == target.frame == 0
        self.assertEqual(archive["resume_config"]["group_ids"], [50, 40, 30, 20, 10, 0])
        self.assertEqual(archive["resume_config"]["block_size"], 4096)
        self.assertTrue({"rnn_states", "current_rewards", "current_lengths"}.isdisjoint(archive))
        bad = dict(archive, resume_config=dict(archive["resume_config"], group_ids=[0, 10, 20, 30, 40, 50]))
        with self.assertRaises(ValueError):
            target.set_full_state_weights(bad)

    @unittest.skipUnless(os.getenv("M6S_RESUME"), "set M6S_RESUME to the verified e10 archive")
    def test_real_first_checkpoint_restores_both_optimizers_and_records_the_snapshot_before_sampling(self):
        agent, task = self.agent("cpu-resume")
        source = os.environ["M6S_RESUME"]
        agent.restore(source)
        self.assertEqual((agent.epoch_num, agent.frame), (10, 3932160))
        self.assertEqual(task._frame_counter, 160)
        for owner, count in ((agent, 79), (agent.central_value_net, 80)):
            self.assertEqual({int(item["step"]) for item in owner.optimizer.state.values()}, {count})
        row, = read_rows(Path(agent.experiment_dir), "restore-state")
        self.assertEqual(row["source"], row["restored"])
        self.assertTrue({"model", "assymetric_vf_nets", "optimizer", "central_value_train",
                         "env_state", "scaler", "trackers"}.issubset(row["source"]))

    def test_manual_pause_only_after_a_verified_scheduled_save(self):
        parent, scene = self.agent("requested")
        directory = Path(parent.experiment_dir)
        request = directory.parent / "pause-after-rolling"
        request.write_text("requested\n")
        control_epochs(parent, scene, 199, [17, 18, 19])
        self.assertEqual([r["epoch"] for r in read_rows(directory, "epochs")], [199, 200])
        self.assertEqual([r["kind"] for r in read_rows(directory, "checkpoints")], ["best", "last", "best"])
        pause, = read_rows(directory, "pause")
        self.assertEqual((pause["epoch"], pause["frame"], pause["max_epochs"]), (200, 78643200, 1000000))
        self.assertEqual(pause["sha256"], file_hash(directory / "last/model.pth"))
        self.assertFalse(request.exists())
        resumed, target = self.agent("next")
        resumed.restore(str(directory / "last/model.pth"))
        self.assertEqual((resumed.epoch_num, resumed.frame, resumed.max_epochs), (200, 78643200, 1000000))
        control_epochs(resumed, target, 201, [19])
        row, = read_rows(Path(resumed.experiment_dir), "epochs")
        self.assertEqual((row["epoch"], row["log_frame"], row["frame"]), (201, 78643200, 79036416))
        self.assertFalse((Path(resumed.experiment_dir) / "pause.jsonl").exists())

    def test_absent_physics_counters_are_not_recorded_as_zero(self):
        agent, _ = self.agent("control")
        self.assertIsNone(agent.vec_env.physics_usage())

    def test_opt_in_recovery_copy_preserves_prior_state_and_the_original_cadence(self):
        agent, scene = self.agent("guarded")
        directory = Path(agent.experiment_dir)
        agent.config["recovery_interval"] = 25
        control_epochs(agent, scene, 24, [5, 6, 5])
        copy = directory / "recovery/model.pth"
        digest = file_hash(copy)
        self.assertTrue(read_state(copy)["recovery_only"])
        self.assertNotIn("recovery_only", read_state(directory / "best/model.pth"))
        self.assertNotEqual(file_hash(directory / "best/model.pth"), digest)
        control_epochs(agent, scene, 50, [4])
        self.assertEqual(file_hash(directory / "recovery/model.pth.old"), digest)
        control_epochs(agent, scene, 200, [4])
        self.assertEqual(read_state(copy)["epoch"], 50)
        self.assertEqual(read_state(directory / "last/model.pth")["epoch"], 200)
        self.assertEqual([(r["epoch"], r["kind"]) for r in read_rows(directory, "checkpoints")],
                         [(24, "best"), (25, "best"), (25, "recovery"), (50, "recovery"), (200, "last")])
        resumed, _ = self.agent("next")
        resumed.restore(str(copy))
        self.assertEqual((resumed.epoch_num, resumed.frame), (50, 19660800))
        self.assertEqual(read_rows(Path(resumed.experiment_dir), "resume")[0]["parent"]["sha256"], file_hash(copy))

    def test_recent_and_backup_capture_the_best_reward_from_their_own_epoch(self):
        agent, scene = self.agent("output with spaces")
        directory = Path(agent.experiment_dir)
        last = directory / "last/model.pth"
        best = directory / "best/model.pth"
        # The run already has an earlier best.
        best.parent.mkdir()
        best.symlink_to("../nn/previous.pth")
        agent.last_mean_rewards = 10.
        control_epochs(agent, scene, 199, [10, 23, 11])
        first = file_hash(last)
        assert read_state(last)["last_mean_rewards"] == 23
        assert read_state(best)["epoch"] == 200
        control_epochs(agent, scene, 400, [22])
        assert file_hash(last.with_suffix(".pth.old")) == first
        assert read_state(last)["epoch"] == 400
        assert read_state(last)["last_mean_rewards"] == 23
        assert read_state(best)["epoch"] == 200


    def test_publishing_a_new_version_keeps_the_previous_file_readable(self):
        agent, scene = self.agent("initial")
        mark_episode(agent)
        path = self.root / "initial" / "controlled"
        agent.save(str(path))
        current = path.with_suffix(".pth")
        previous = self.root / "preserved.pth"
        previous.hardlink_to(current)
        digest = file_hash(previous)
        agent.epoch_num = agent.central_value_net.epoch_num = 1
        agent.frame = agent.central_value_net.frame = 393_216
        scene._frame_counter = 16
        agent.save(str(path))
        self.assertEqual(file_hash(previous), digest)
        assert (read_state(previous)["epoch"], read_state(current)["epoch"]) == (0, 1)


    def test_final_archive_at_either_limit_does_not_execute_an_extra_epoch_on_resume(self):
        for label, epoch, max_frames in (("ep", 1_000_000, -1), ("frame", 3, 1_179_648)):
            with self.subTest(limit=label):
                agent, scene = self.agent(label)
                agent.max_frames = max_frames
                result = control_epochs(agent, scene, epoch, [None])
                assert result[1] == epoch
                checkpoint, = Path(agent.nn_dir).glob(f"last_*_{label}_*_rew_-inf.pth")
                assert read_state(checkpoint)["frame"] == epoch * 393_216
                assert not (Path(agent.experiment_dir) / "last/model.pth").exists()
                resumed, _ = self.agent(label + "-resume")
                resumed.max_frames = max_frames
                resumed.restore(str(checkpoint))
                resumed.train_epoch = lambda: self.fail("A completed run must not collect another batch")
                self.assertEqual(resumed.train(), result)
                del agent, resumed
                gc.collect()


    def test_best_starts_at_ten_and_records_real_log_and_archive_times(self):
        agent, scene = self.agent("initial")
        directory = Path(agent.experiment_dir)
        control_epochs(agent, scene, 9, [99, 20, 20, 19, 30])
        self.assertEqual(read_state(directory / "best/model.pth")["epoch"], 13)
        rows = read_rows(directory, "epochs")
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        agent.writer.flush()
        events = EventAccumulator(agent.summaries_dir).Reload()
        for tag, field in (("info/epochs", "epoch"), ("rewards/step", "mean_reward")):
            self.assertEqual([(x.step, x.value) for x in events.Scalars(tag)],
                             [(r["log_frame"], r[field]) for r in rows])
        self.assertEqual([(r["epoch"], r["log_frame"], r["frame"], r["mean_reward"]) for r in rows], [
            (9, 3_145_728, 3_538_944, 99), (10, 3_538_944, 3_932_160, 20),
            (11, 3_932_160, 4_325_376, 20), (12, 4_325_376, 4_718_592, 19),
            (13, 4_718_592, 5_111_808, 30),
        ])
        assert all(r["success_tolerance"] == .075 for r in rows)
        saved = read_rows(directory, "checkpoints")
        self.assertEqual([(r["kind"], r["epoch"]) for r in saved], [("best", 10), ("best", 13)])
        self.assertEqual(saved[-1]["sha256"], file_hash(directory / "best/model.pth"))
        assert saved[-1]["attempt_id"] == saved[-1]["experiment_id"] == "initial"
        assert saved[-1]["frame"] == rows[-1]["frame"]
        assert (self.root / "initial" / saved[-1]["path"]).samefile(directory / "best/model.pth")


    def test_explicit_history_restores_in_a_separate_attempt_with_a_verified_parent(self):
        agent, scene = self.agent("first")
        control_epochs(agent, scene, 3000, [50])
        experiment = Path(agent.experiment_dir)
        historical, = Path(agent.nn_dir).glob("last_*_ep_3000_*")
        digest = file_hash(historical)
        self.assertEqual(read_state(historical)["last_mean_rewards"], 50)
        for epoch in (6000, 12000):
            control_epochs(agent, scene, epoch, [49])
        self.assertEqual([r["epoch"] for r in read_rows(experiment, "checkpoints") if r["kind"] == "history"],
                         [3000, 12000])
        self.assertEqual(len(list(Path(agent.nn_dir).glob("last_*"))), 2)
        self.assertEqual(file_hash(historical), digest)
        if os.environ.get("M6S_TRAIN_CONFIG") and os.environ.get("M6S_USD"):
            from deployment.wuji_sapg import WujiSapgPlayer
            from simtoolreal_shared.robot_profile import load_robot_profile

            profile = load_robot_profile("m6s-wuji", m6s_usd=os.environ["M6S_USD"])
            player = WujiSapgPlayer(os.environ["M6S_TRAIN_CONFIG"], historical, profile=profile, group_id=0)
            self.assertEqual((player.epoch, player.frame), (3000, 1_179_648_000))
        resumed, _ = self.agent("next")
        resumed.restore(str(historical))
        self.assertEqual((resumed.epoch_num, resumed.frame), (3000, 1_179_648_000))
        parent, = read_rows(Path(resumed.experiment_dir), "resume")
        self.assertEqual((parent["attempt_id"], parent["experiment_id"]), ("next", "first"))
        self.assertEqual(parent["parent"], dict(attempt_id="first", epoch=3000, frame=1_179_648_000,
                                               path=str(historical), sha256=digest))
        self.assertEqual(file_hash(historical), digest)


    def test_source_attempt_is_protected_and_backup_selection_is_explicit(self):
        agent, scene = self.agent("first")
        mark_episode(agent)
        source = self.root / "first" / "example"
        agent.save(str(source))
        path = source.with_suffix(".pth")
        digest = file_hash(path)
        with self.assertRaises(FileExistsError):
            self.agent("first")
        with self.assertRaises(ValueError):
            agent.restore(str(path))
        other, _ = self.agent("next")
        with self.assertRaises(ValueError):
            other.save(str(source))
        self.assertEqual(file_hash(path), digest)
        selected = self.root / "damaged.pth"
        selected.write_bytes(b"broken archive")
        backup = selected.with_suffix(".pth.old")
        backup.hardlink_to(path)
        with self.assertRaises(ValueError):
            other.restore(str(selected))
        other.restore(str(backup))
        parent, = read_rows(Path(other.experiment_dir), "resume")
        assert parent["parent"]["path"] == str(backup)
        self.assertEqual(parent["parent"]["sha256"], digest)


    def test_legacy_or_mislabeled_archive_cannot_be_counted_as_a_complete_resume(self):
        source, _ = self.agent("first")
        mark_episode(source)
        saved = source.get_full_state_weights()
        target, _ = self.agent("next")
        legacy = {key: value for key, value in saved.items()
                  if key not in {"lineage", "resume_config", "central_value_train"}}
        legacy["env_state"] = None
        with self.assertRaisesRegex(ValueError, "critic.*curriculum"):
            target.set_full_state_weights(legacy)
        with self.assertRaisesRegex(ValueError, "lineage"):
            target.set_full_state_weights(dict(saved, lineage={}))
        for label in ("obs", "states"):
            with self.subTest(label=label):
                obs = saved["obs"][label].clone()
                obs[0, -1] = 0
                altered = dict(saved, obs={**saved["obs"], label: obs})
                with self.assertRaisesRegex(ValueError, "SAPG"):
                    target.set_full_state_weights(altered)


def file_hash(path):
    from hashlib import file_digest

    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_state(path):
    return torch.load(path, map_location="cpu", weights_only=False)[0]


def control_epochs(agent, scene, start, rewards):
    """Only inject epoch summaries. Keep the real counter, writer, save and stop paths."""
    class EndOfControls(Exception):
        pass

    agent.epoch_num = start - 1
    agent.frame = (start - 1) * 393_216
    inputs = iter(rewards)

    def stats():
        try:
            reward = next(inputs)
        except StopIteration:
            raise EndOfControls from None
        agent.central_value_net.epoch_num = agent.epoch_num
        agent.central_value_net.frame = agent.frame + 393_216
        scene._frame_counter = agent.epoch_num * 16
        if reward is not None:
            for meter, value in ((agent.game_rewards, reward), (agent.game_shaped_rewards, .01 * reward),
                                 (agent.game_lengths, 600)):
                meter.clear()
                meter.update(torch.tensor([[float(value)]]))
        loss = [torch.tensor(1.)]
        diagnostics = dict(
            on_policy_contrib=[.75], off_policy_contrib=[.25],
            on_policy_grads=[torch.tensor([1., 2.])], off_policy_grads=[torch.tensor([2., 1.])],
            mb_intr_rewards=None, entropies=[],
        )
        return 1., 2., 2., 4., loss, loss, [], loss, loss, agent.last_lr, 1., diagnostics

    agent.train_epoch = stats
    try:
        return agent.train()
    except EndOfControls:
        return None


def read_rows(directory, name):
    import json

    return [json.loads(line) for line in (directory / (name + ".jsonl")).read_text().splitlines()]
