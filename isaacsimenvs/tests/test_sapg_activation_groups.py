"""Public SAPG network checks. No simulator, rollout or optimizer updates."""

import unittest
from pathlib import Path

import torch
import yaml
from rl_games.algos_torch.network_builder import A2CBuilder


class SapgActivationGroups(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.ids = torch.linspace(50., 0., 6)
        config = Path(__file__).resolve().parents[1] / "cfg/train/SimToolRealSAPG.yaml"
        self.params = yaml.safe_load(config.read_text())["params"]

    def network(self, critic, rows):
        params = self.params["config"]["central_value_config"] if critic else self.params
        cfg = dict(params["network"], activation_chunk_rows=rows, activation_checkpointing=True)
        width = 156 if critic else 134
        return A2CBuilder.Network(cfg, actions_num=27, input_shape=(width + 1,), type="extra_param",
                                  coef_ids=self.ids, coef_id_idx=width)

    def inputs(self, critic):
        # Ten sequences include an incomplete final group of two. The only
        # interior done belongs to the fourth sequence in the first group.
        n = 10
        width = 156 if critic else 134
        obs = torch.randn(n * 16, width + 1)
        obs[:, -1] = self.ids[torch.arange(n).repeat_interleave(16) % 6]
        dones = torch.zeros(n * 16)
        dones[3 * 16 + 7] = 1.
        state = None if critic else tuple(torch.randn(1, n, 1024) for _ in range(2))
        return {"obs": obs, "seq_length": 16, "rnn_states": state, "dones": dones}

    def test_whole_sequences_states_outputs_and_gradients(self):
        for critic in (False, True):
            with self.subTest(critic=critic):
                ref = self.network(critic, 0)
                tested = self.network(critic, 64)
                tested.load_state_dict(ref.state_dict())
                data = self.inputs(critic)
                expected, actual = ref(data), tested(data)
                torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)
                for outputs in (expected, actual):
                    tensors = list(outputs[:-1]) + list(outputs[-1] or ())
                    sum(t.square().mean() for t in tensors).backward()
                for (name, a), (_, b) in zip(ref.named_parameters(), tested.named_parameters(), strict=True):
                    torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-5, msg=name)

    def test_evaluation_and_sampling_still_use_the_inherited_network(self):
        ref = self.network(False, 0)
        tested = self.network(False, 19)
        tested.load_state_dict(ref.state_dict())
        data = self.inputs(False)
        with self.assertRaisesRegex(ValueError, "whole sequences"):
            tested(data)
        with torch.no_grad():
            torch.testing.assert_close(tested(data), ref(data), atol=0, rtol=0)
        torch.testing.assert_close(tested.eval()(data), ref.eval()(data), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
