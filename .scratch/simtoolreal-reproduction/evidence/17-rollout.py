"""Full-size network sampling probe with known inputs. Never steps an optimizer or starts Kit."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from omegaconf import OmegaConf
from rl_games.common import vecenv
from rl_games.common.custom_utils import shuffle_batch
from rl_games.torch_runner import Runner

from isaacsimenvs.tests.test_sapg_checkpoints import (
    ResetOnlyScene,
    load_config,
    no_updates,
)
from isaacsimenvs.utils.rlgames_utils import EnvStatsAlgoObserver, register_rlgames_env


class ProbeScene(ResetOnlyScene):
    """Exercise RNN resets and continued episodes at a deterministic Gym boundary."""
    mask = "sparse"

    def step(self, actions):
        self._frame_counter += 1
        n = self._frame_counter
        row = torch.arange(self.num_envs)
        obs = {
            "policy": torch.full((self.num_envs, 134), n / 16),
            "critic": torch.full((self.num_envs, 156), n / 20),
        }
        reward = actions[:, 0].clone()
        terminal = (row % 11 == 2) & (n == 6)
        timeout = (row % 7 == 1) & (n == 11)
        if self.mask == "dense":
            terminal = row % 17 == n % 17
        elif self.mask == "none":
            timeout = terminal = row < 0
        return obs, reward, terminal, timeout, {}


def digest(value):
    return hashlib.sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def gradients(agent, batch):
    """Run one full final batch through each backward pass, intercepting both Adam steps."""
    shuffle_batch(batch, agent.seq_length)
    agent.set_train()
    agent.prepare_dataset(batch)
    torch.cuda.empty_cache()
    peaks = {}
    for name, network, work in (
        ("critic", agent.central_value_net, agent.central_value_net.train_critic),
        ("actor", agent, agent.train_actor_critic),
    ):
        data = network.dataset[len(network.dataset) - 1]
        assert len(data["returns"]) == 163840
        torch.cuda.reset_peak_memory_stats()
        try:
            work(data)
        except AssertionError as exc:
            if str(exc) != "a control trial must not train":
                raise
        else:
            raise AssertionError("Expected optimizer step interception")
        peak = torch.cuda.max_memory_allocated()
        peaks[name] = peak
        reserved = torch.cuda.max_memory_reserved()
        peaks[name + "_reserved"] = reserved
        peaks[name + "_grads"] = {k: digest(v.grad) for k, v in network.model.named_parameters() if v.grad is not None}
        peaks[name + "_stats"] = {k: digest(v) for k, v in network.model.named_buffers()}
        print(name, "peak MiB", peak / 2**20, "reserved", reserved / 2**20)
        if name == "critic" and agent.config.get("release_rollout_storage"):
            network.dataset.update_values_dict(None)
            batch.pop("states")
            del data
            torch.cuda.empty_cache()
    return peaks


class StopBeforeUpdate(EnvStatsAlgoObserver):
    def after_steps(self):
        return OmegaConf.create({"probe": True})


def repeat_sampling(agent):
    checks = {}
    retained = []
    for window in range(2):
        # Leave a known, unused allocation in the CUDA cache, like an optimizer temporary.
        unused = torch.empty(512 * 1024**2, device="cuda", dtype=torch.uint8)
        del unused
        agent.train_epoch()
        retained.append(torch.cuda.memory_allocated())
        for name, data in (("actor", agent.dataset), ("critic", agent.central_value_net.dataset)):
            for i in range(len(data)):
                for key, item in data[i].items():
                    values = (item,) if isinstance(item, torch.Tensor) else item or ()
                    for j, tensor in enumerate(values):
                        checks[f"{window}/{name}/{i}/{key}/{j}"] = digest(tensor)
        for i, tensor in enumerate(agent.rnn_states):
            checks[f"{window}/rnn{i}"] = digest(tensor)
    path = Path(agent.experiment_dir) / "cuda.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for i in (0, 3):
        before, after = records[i:i + 2]
        assert before["phase"] == "before_reclaim" and after["phase"] == "before_sampling"
        assert before["reserved"] - after["reserved"] >= 512 * 1024**2
        assert before["allocated"] == after["allocated"]
    return {"retained": retained, "sha256": checks, "cuda": records}


def sample(directory, check_gradients, repeat, mask):
    cfg = load_config()
    params = OmegaConf.to_container(cfg.agent, resolve=True)
    assert isinstance(params, dict)
    train = params["params"]["config"]
    assert (cfg.env.scene.num_envs, train["expl_coef_block_size"], train["horizon_length"]) == (24576, 4096, 16)
    assert train["minibatch_size"] == train["central_value_config"]["minibatch_size"] == 98304
    train.update(train_dir=str(directory))
    scene = ProbeScene(cfg)  # ty: ignore[abstract-class-instantiation]  # Lab allows reset/step overrides.
    scene.mask = mask
    register_rlgames_env(scene, "cuda:0", 10, 1, name="probe")
    runner = Runner(StopBeforeUpdate())
    runner.load(params)
    runner.set_vec_env(vecenv.create_vec_env("probe", train["num_actors"]))
    agent = runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)
    for optimizer in (agent.optimizer, agent.central_value_net.optimizer):
        optimizer.register_step_pre_hook(no_updates)
    agent.init_tensors()
    agent.obs = agent.env_reset()
    if repeat:
        result = repeat_sampling(agent)
        agent.writer.close()
        return result
    agent.set_eval()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.no_grad():
        batch, extra = agent.play_steps()
        sampled = torch.cuda.memory_allocated() - baseline
        replay = agent.augment_batch_for_mixed_expl(batch, extra, repeat_idxs=[0, 4])
    peak = torch.cuda.max_memory_allocated() - baseline
    assert batch["played_frames"] == 393216 and len(replay["returns"]) == 458752
    checks = {}
    for name, block in (("raw", batch), ("leader", replay)):
        for key, tensor in block.items():
            if isinstance(tensor, torch.Tensor):
                checks[name + "/" + key] = digest(tensor)
        for i, tensor in enumerate(block["rnn_states"]):
            checks[f"{name}/start{i}"] = digest(tensor)
    for i, tensor in enumerate(agent.rnn_states):
        checks[f"end{i}"] = digest(tensor)
    result = {"retained_bytes": sampled, "peak_bytes": peak, "sha256": checks}
    del batch
    if check_gradients:
        if train.get("release_rollout_storage"):
            del extra
            agent.experience_buffer = None
            agent.mb_rnn_states = None
        result["backward"] = gradients(agent, replay)
    agent.writer.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--gradients", action="store_true")
    parser.add_argument("--gradient-reference", type=Path)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--mask", choices=["sparse", "dense", "none"], default="sparse")
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        result = sample(tmp, args.gradients, args.repeat, args.mask)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.repeat:
        print("Two full data windows retained", result["retained"], "digests", len(result["sha256"]))
        if args.reference:
            reference = json.loads(args.reference.read_text())
            assert reference["sha256"] == result["sha256"]
            print("Both windows and RNN states matched")
        assert max(result["retained"]) < 1.5 * 1024**3, "unneeded live rollout scratch"
        raise SystemExit(0)
    print("Retained", result["retained_bytes"], "peak", result["peak_bytes"], "digests", len(result["sha256"]))
    if args.reference:
        reference = json.loads(args.reference.read_text())
        assert result["sha256"] == reference["sha256"], "rollout or leader samples changed"
        assert reference["retained_bytes"] - result["retained_bytes"] >= 3 * 1024**3
        print("Matched all rollout values and saved at least 3 GiB")
    assert result["retained_bytes"] < 3 * 1024**3, "retained GPU rollout exceeds the redundant 3 GiB copy alone"
    if args.gradient_reference:
        baseline = json.loads(args.gradient_reference.read_text())["backward"]
        for key in ("actor_grads", "critic_grads", "actor_stats", "critic_stats"):
            assert result["backward"][key] == baseline[key], f"changed {key}"
        print("Matched gradients and normalization buffers before the optimizer step")
    if args.gradients and args.mask == "dense":
        assert result["backward"]["actor"] < 4.7 * 1024**3, "failed hardware headroom at e43"
    if args.gradients:
        assert max(result["backward"][x] for x in ("actor", "critic")) < 7 * 1024**3, "over the GPU budget"
