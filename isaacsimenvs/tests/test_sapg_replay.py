"""CPU SAPG batches with an analytic value function. No Kit, network, or optimizer."""

from types import SimpleNamespace

import unittest
import torch
from rl_games.common.a2c_common import A2CBase
from rl_games.common.custom_utils import swap_and_flatten01


class TestReplay(unittest.TestCase):
    def test_leader_replay_uses_target_group_for_current_and_bootstrap_values(self):
        for shift in range(1, 6):
            with self.subTest(shift=shift):
                check_leader_shift(shift)


def check_leader_shift(shift):
    # Distinguish every source group and time, including the live bootstrap sample.
    ids = torch.tensor([[50.], [40.], [30.], [20.], [10.], [0.]])
    times = torch.tensor([1., 2., 3.])[:, None, None].expand(3, 6, 1)
    source = torch.cat([times, ids.expand(3, 6, 1)], dim=-1)
    agent = SimpleNamespace(
        num_actors=6, horizon_length=2, intr_coef_block_size=1, intr_reward_coef_embd=ids,
        use_others_experience="lf", gamma=1.,
        get_values=lambda inputs, rnn_states: inputs["states"].sum(dim=-1, keepdim=True),
    )
    samples = source[:2]
    batch = dict(returns=torch.zeros(12, 1), values=torch.zeros(12, 1),
                 states=swap_and_flatten01(samples), obses=swap_and_flatten01(samples))
    live = {"obs": source[2].clone(), "states": source[2].clone()}
    extras = dict(rewards=torch.zeros(2, 6, 1), obs=samples.clone(), states=samples.clone(),
                  last_obs=live, last_rnn_states=None, rnn_states=None, dones=torch.zeros(2, 6),
                  last_dones=torch.zeros(6), mb_intr_rewards=None)
    result = A2CBase.augment_batch_for_mixed_expl(agent, batch, extras, [0, shift])
    assert result["values"][-2:].flatten().tolist() == [1., 2.]
    assert result["returns"][-2:].flatten().tolist() == [2., 3.]
    for key in ("obses", "states"):
        assert result[key][-2:].tolist() == [[1., 0.], [2., 0.]]
        assert torch.equal(result[key][:12], batch[key])
    for key in ("obs", "states"):
        assert torch.equal(extras[key], samples)
        assert torch.equal(live[key], source[2])
