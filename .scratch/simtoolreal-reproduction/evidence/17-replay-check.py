"""Audit all SAPG replay shifts on CPU. Uses controlled sequences, no training or physical steps."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from omegaconf import OmegaConf
from rl_games.common import a2c_common

from deployment.wuji_sapg import WujiSapgPlayer
from isaacsimenvs.tests.test_sapg_checkpoints import make_agent
from simtoolreal_shared.robot_profile import load_robot_profile

N, T, BLOCK = 24576, 16, 4096


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def by_env(tensor):
    return tensor.transpose(0, 1).flatten(0, 1)


def compare(actual, expected):
    error = (actual - expected).abs()
    return {"not_close": int((~torch.isclose(actual, expected, rtol=1e-5, atol=1e-5)).sum()),
            "max_abs": float(error.max()), "actual": digest(actual), "reference": digest(expected)}


@torch.no_grad()
def audit(run, tmp):
    if torch.cuda.is_available():
        raise RuntimeError("Run this isolated control with CUDA_VISIBLE_DEVICES=''")
    snapshot = json.loads((run / "verified.json").read_text())
    archive = run / snapshot["path"]
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != snapshot["sha256"]:
            raise ValueError("The selected checkpoint changed")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)[0]
    if state["epoch"] != snapshot["epoch"] or state["frame"] != snapshot["frame"]:
        raise ValueError("Checkpoint counters do not match its manifest")
    cfg_path = run / ".hydra/config.yaml"
    config = OmegaConf.load(cfg_path)
    profile = load_robot_profile("m6s-wuji", m6s_usd=config.env.assets.m6s_usd)
    player = WujiSapgPlayer(cfg_path, archive, profile=profile, group_id=0, num_envs=BLOCK)
    agent, _ = make_agent(config, tmp)
    agent.restore(str(archive))
    agent.set_eval()
    agent.dones = torch.zeros(N, dtype=torch.uint8)
    assert agent.num_actors == N and agent.horizon_length == T and agent.intr_coef_block_size == BLOCK
    assert agent.gamma == .99 and agent.use_others_experience == "lf"
    # Only the source vectors were recorded in simulation. The time offsets,
    # rewards and termination masks below are diagnostic controls, not a trajectory.
    observations = state["obs"]["obs"].repeat(T + 1, 1, 1)
    states = state["obs"]["states"].repeat(T + 1, 1, 1)
    markers = torch.arange(T + 1).float().unsqueeze(1) * .002
    observations[:, :, 0] += markers
    states[:, :, 0] += markers
    expected_ids = torch.tensor([50, 40, 30, 20, 10, 0]).repeat_interleave(BLOCK)
    assert torch.equal(states[0, :, -1], expected_ids)
    assert torch.equal(observations[0, :, -1], expected_ids)
    rewards = torch.arange(T).float().view(T, 1, 1).expand(T, N, 1) * .001
    done = (torch.arange(N) % 19 == torch.arange(T)[:, None]).float()
    last_done = torch.zeros(N)
    raw = {"states": by_env(states[:T]), "obses": by_env(observations[:T]),
           "values": torch.zeros(T * N, 1), "returns": torch.zeros(T * N, 1)}
    extra = {"obs": observations[:T], "states": states[:T], "last_obs": {"obs": observations[T], "states": states[T]},
             "rewards": rewards, "dones": done, "last_dones": last_done,
             "mb_intr_rewards": None, "rnn_states": None, "last_rnn_states": None}
    source = [digest(t) for t in (observations, states)]
    results = []
    for shift in range(1, 6):
        augmented = agent.augment_batch_for_mixed_expl(raw, extra, repeat_idxs=[0, shift])
        assert all(torch.equal(v, augmented[k][:N*T]) for k, v in raw.items())
        assert len(augmented["values"]) == 458752
        assert not augmented["off_policy_mask"][:N*T].any() and augmented["off_policy_mask"][N*T:].all()
        area = slice((shift - 1) * BLOCK, shift * BLOCK)
        for name, tensor in (("obses", observations), ("states", states)):
            replay = augmented[name][N*T:]
            assert torch.equal(replay[:, :-1], by_env(tensor[:T, area, :-1]))
            assert torch.all(replay[:, -1] == 0)
        # Compute the independent value at all 16 controlled states AND frame 17.
        expected = torch.stack([player.get_value(frame[area, :-1]) for frame in states])
        terminal = torch.cat((done[1:, area], last_done[area][None]))
        targets = rewards[:, area] + .99 * expected[1:] * (1 - terminal.unsqueeze(-1))
        actual = augmented["returns"][N*T:]
        results.append({
            "shift": shift, "original_id": int(expected_ids[area.start]), "rows": T * BLOCK,
            "values": compare(augmented["values"][N*T:], by_env(expected[:-1])),
            "returns": compare(actual, by_env(targets)),
            "final_bootstrap": compare(actual[T-1::T], targets[-1]),
        })
        del augmented, actual, replay
    assert source == [digest(t) for t in (observations, states)]
    agent.writer.close()
    return {
        "control_only": True, "optimizer_steps": 0, "simulation_steps": 0,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "trainer_sha256": hashlib.sha256(Path(a2c_common.__file__).read_bytes()).hexdigest(),
        "training_revision": snapshot["commit"],
        "checkpoint": str(archive), "sha256": snapshot["sha256"], "epoch": snapshot["epoch"],
        "condition": 0, "raw_prefix_preserved": T*N, "source_tensors_unchanged": True,
        "controlled_input_sha256": source, "checks": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        result = audit(args.run.resolve(), Path(tmp))
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    for item in result["checks"]:
        print(item["shift"], [(k, item[k]["not_close"], item[k]["max_abs"])
                              for k in ("values", "returns", "final_bootstrap")])
    if any(row[k]["not_close"] for row in result["checks"] for k in ("values", "returns", "final_bootstrap")):
        raise SystemExit("Replay values do not agree with the group-0 critic")
