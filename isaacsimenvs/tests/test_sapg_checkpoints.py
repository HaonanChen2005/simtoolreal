"""CPU control trials. No physics step, rollout collection, or parameter update."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import tempfile
import unittest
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
            ("version", 2), ("robot_profile", "kuka-sharpa"), ("num_envs", 1),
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
