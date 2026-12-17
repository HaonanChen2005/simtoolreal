"""Exercise the deployment loader with an untrained, temporary SAPG archive."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import yaml
from rl_games.algos_torch.model_builder import ModelBuilder

from simtoolreal_shared.robot_profile import load_robot_profile

USD = os.environ.get("M6S_USD")
CFG = Path(__file__).resolve().parents[2] / "isaacsimenvs/cfg"
GROUPS = (50, 40, 30, 20, 10, 0)


def untrained_archive(path: Path, usd: str, batch: int):
    """Build the real networks independently, without an optimizer or training."""
    torch.manual_seed(14)
    env = yaml.safe_load((CFG / "task/SimToolReal.yaml").read_text())
    agent = yaml.safe_load((CFG / "train/SimToolRealSAPG.yaml").read_text())
    env["assets"].update(robot_profile="m6s-wuji", m6s_usd=usd)
    config_path = path / "config.yaml"
    config_path.write_text(yaml.safe_dump(dict(env=env, agent=agent)))
    params = agent["params"]
    options = dict(actions_num=27, num_seqs=batch, value_size=1, normalize_value=True,
                   normalize_input=True, type="extra_param", coef_ids=torch.tensor(GROUPS).float())
    actor = ModelBuilder().load(params).build(dict(
        options, input_shape=(135,), coef_id_idx=134,
    )).eval()
    vf = params["config"]["central_value_config"]
    critic = ModelBuilder().load(dict(vf, model={"name": "central_value"})).build(dict(
        options, input_shape=(157,), coef_id_idx=156,
    )).eval()
    checkpoint = path / "untrained.pth"
    torch.save({0: network_state(actor, critic)}, checkpoint)
    return actor, critic, config_path, checkpoint


def network_state(actor, critic):
    return {
        "model": actor.state_dict(),
        "assymetric_vf_nets": {"model." + k: v for k, v in critic.state_dict().items()},
        "frame": 0, "epoch": 0, "last_mean_rewards": np.float32(0),
    }


@unittest.skipUnless(USD, "set M6S_USD to the assembly from issue 11")
class TestWujiSapg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.profile = load_robot_profile("m6s-wuji", m6s_usd=USD)
        cls.actor, cls.critic, cls.config, cls.checkpoint = untrained_archive(Path(tmp.name), USD, 2)

    @torch.no_grad()
    def test_every_group_matches_the_vendored_lstm_and_asymmetric_value_network(self):
        from deployment.wuji_sapg import WujiSapgPlayer

        obs, states = torch.randn(2, 134), torch.randn(2, 156)
        for group_id in GROUPS:
            player = WujiSapgPlayer(self.config, self.checkpoint, profile=self.profile, group_id=group_id, num_envs=2)
            self.assertEqual((player.epoch, player.frame), (0, 0))
            self.assertEqual((player.group_id, player.group_ids), (group_id, GROUPS))
            recurrent = self.actor.get_default_rnn_state()
            ids = torch.full((2, 1), float(group_id))
            for _ in range(2):
                policy = self.actor(dict(obs=torch.cat((obs, ids), dim=1), is_train=False, rnn_states=recurrent))
                recurrent = policy["rnn_states"]
                value = self.critic(dict(obs=torch.cat((states, ids), dim=1), is_train=False))["values"]
                action = player.get_normalized_action(obs)
                self.assertEqual(action.shape, (2, 27))
                torch.testing.assert_close(action, policy["mus"].clamp(-1, 1))
                torch.testing.assert_close(player.get_value(states), value)
            print(f"[test] SAPG group {group_id}, 2 recurrent steps, actor (2, 27), critic (2, 1)")

    def test_reject_untrained_id_or_incompatible_environment_before_inference(self):
        from deployment.wuji_sapg import WujiSapgPlayer

        with self.assertRaisesRegex(ValueError, "group"):
            WujiSapgPlayer(self.config, self.checkpoint, profile=self.profile, group_id=5)
        with self.assertRaisesRegex(ValueError, "m6s-wuji"):
            WujiSapgPlayer(self.config, self.checkpoint, profile=load_robot_profile("kuka-sharpa"), group_id=0)
        with self.assertRaisesRegex(ValueError, "m6s-wuji"):
            WujiSapgPlayer(CFG.parents[0].parent / "pretrained_policy/config.yaml", self.checkpoint,
                           profile=self.profile, group_id=0)
        bad = self.config.with_name("different.yaml")
        for path, value in (
            ("env.assets.robot_profile", "kuka-sharpa"),
            ("env.action_space", 20),
            ("env.state_space", 140),
            ("env.observation_space", 133),
            ("env.obs.clamp_abs_observations", 5.0),
            ("env.reward.object_base_size", 0.03),
            ("env.reward.keypoint_scale", 1.0),
            ("agent.params.env.clip_actions", 0.7),
            ("agent.params.config.expl_type", "none"),
            ("agent.params.config.expl_coef_block_size", 4080),
            ("agent.params.config.num_actors", 8192),
            ("agent.params.network.rnn.name", "gru"),
        ):
            config = yaml.safe_load(self.config.read_text())
            current = config
            *parents, key = path.split(".")
            for parent in parents:
                current = current[parent]
            current[key] = value
            bad.write_text(yaml.safe_dump(config))
            with self.subTest(path=path), self.assertRaises(ValueError):
                WujiSapgPlayer(bad, self.checkpoint, profile=self.profile, group_id=0)

    def test_hydra_json_space_placeholders_do_not_override_real_observation_widths(self):
        from deployment.wuji_sapg import WujiSapgPlayer

        config = yaml.safe_load(self.config.read_text())
        # Actual pre-construction Hydra encoding from Isaac Lab 3.0.
        config["env"].update(
            action_space='{"type": "python", "space": "Box", "value": 29}',
            observation_space='{"type": "python", "space": "Box", "value": 140}',
            state_space='{"type": "python", "space": "Box", "value": 162}',
        )
        path = self.config.with_name("hydra.yaml")
        path.write_text(yaml.safe_dump(config))
        player = WujiSapgPlayer(path, self.checkpoint, profile=self.profile, group_id=0)
        self.assertEqual((player.num_actions, player.num_observations, player.num_states), (27, 134, 156))

    def test_invalid_archive_never_falls_back_to_random_or_backup_weights(self):
        from deployment.wuji_sapg import WujiSapgPlayer

        bad = self.checkpoint.with_name("bad.pth")
        bad.with_suffix(".pth.old").symlink_to(self.checkpoint)
        for part, name in (
            ("model", "running_mean_std.running_mean"),
            ("model", "a2c_network.mu.bias"),
            ("model", "a2c_network.extra_params"),
            ("assymetric_vf_nets", "model.running_mean_std.running_mean"),
        ):
            state = network_state(self.actor, self.critic)
            state[part][name] = state[part][name][:-1]
            torch.save(state, bad)
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, "checkpoint"):
                WujiSapgPlayer(self.config, bad, profile=self.profile, group_id=0)
        state = network_state(self.actor, self.critic)
        state["model"]["a2c_network.mu.bias"] = torch.full((27,), float("nan"))
        torch.save(state, bad)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            WujiSapgPlayer(self.config, bad, profile=self.profile, group_id=0)

    def test_incompatible_saved_rollout_must_not_override_the_selected_group(self):
        from deployment.wuji_sapg import WujiSapgPlayer

        state = network_state(self.actor, self.critic)
        ids = torch.tensor(GROUPS).repeat_interleave(4096)
        state["obs"] = {"obs": torch.zeros(len(ids), 135), "states": torch.zeros(len(ids), 157)}
        for data in state["obs"].values():
            data[:, -1] = ids
        saved = self.checkpoint.with_name("rollout.pth")
        torch.save({0: state}, saved)
        player = WujiSapgPlayer(self.config, saved, profile=self.profile, group_id=0)
        self.assertEqual(player.group_id, 0)
        state["obs"]["states"][:, -1] = ids.flip(0)
        torch.save({0: state}, saved)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            WujiSapgPlayer(self.config, saved, profile=self.profile, group_id=0)

    def test_bad_input_cannot_advance_memory_and_done_only_resets_that_episode(self):
        from deployment.wuji_sapg import WujiSapgPlayer

        player = WujiSapgPlayer(self.config, self.checkpoint, profile=self.profile, group_id=0, num_envs=2)
        obs = torch.randn(1, 134).repeat(2, 1)
        with torch.inference_mode():
            first = player.get_normalized_action(obs)
        player.reset()
        torch.testing.assert_close(player.get_normalized_action(obs), first)
        for bad in (torch.ones(2, 135), torch.ones(1, 134), torch.full_like(obs, float("inf"))):
            with self.assertRaises(ValueError):
                player.get_normalized_action(bad)
        with self.assertRaises(ValueError):
            player.get_value(torch.ones(2, 162))
        second = player.get_normalized_action(obs)
        self.assertFalse(torch.allclose(first, second))
        player.reset()
        torch.testing.assert_close(player.get_normalized_action(obs), first)
        player.reset(torch.tensor([True, False]))
        mixed = player.get_normalized_action(obs)
        torch.testing.assert_close(mixed[0], first[0])
        torch.testing.assert_close(mixed[1], second[1])


if __name__ == "__main__":
    unittest.main()
