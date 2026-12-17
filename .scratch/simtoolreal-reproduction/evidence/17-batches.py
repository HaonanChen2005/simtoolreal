"""Inspect public rl_games dataset slices on CPU. No simulator, network, or optimization."""

import argparse
from pathlib import Path

import torch
import yaml
from rl_games.common.custom_utils import filter_leader
from rl_games.common.datasets import PPODataset

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config", type=Path)
cfg = yaml.safe_load(parser.parse_args().config.read_text())["agent"]["params"]["config"]
raw = cfg["num_actors"] * cfg["horizon_length"]
groups = cfg["num_actors"] // cfg["expl_coef_block_size"]
sequence = cfg["seq_length"]
if cfg["use_others_experience"] != "lf" or cfg["off_policy_ratio"] != 1:
    raise ValueError("This audit covers the single-follower leader update only")
print("CPU dataset probe, no simulator or training")
print("Raw interactions", raw, "SAPG groups", groups, "sequence length", sequence)
for follower in range(1, groups):
    rows = filter_leader(torch.arange(2 * raw), raw, [0, follower], groups)
    print("Follower shift", follower, "total dataset rows", len(rows))
    for name, config, recurrent in (("actor", cfg, True), ("critic", cfg["central_value_config"], False)):
        data = PPODataset(raw, config["minibatch_size"], False, recurrent, "cpu", sequence)
        inputs = {"returns": rows}
        if recurrent:
            inputs["rnn_states"] = [torch.arange(len(rows) // sequence).reshape(1, -1, 1)]
        data.update_values_dict(inputs)
        sizes = [len(data[i]["returns"]) for i in range(len(data))]
        print(" ", name, "configured", config["minibatch_size"], "observed on synthetic rows", sizes)
