"""CUDA control with restored networks, known Gym inputs, and discarded Adam updates.

No simulator, training ledger, model publication, or contribution to reported interactions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from omegaconf import OmegaConf
from rl_games.common import vecenv
from rl_games.torch_runner import Runner

from isaacsimenvs.tests.test_sapg_checkpoints import ResetOnlyScene, load_config
from isaacsimenvs.utils.rlgames_utils import EnvStatsAlgoObserver, register_rlgames_env


class Control(ResetOnlyScene):
    """Repeat saved sensor readings with a time feature. Return synthetic rewards and masks."""

    mask: str
    readings: dict[str, torch.Tensor]

    def observations(self, step):
        data = {k: v.clone() for k, v in self.readings.items()}
        for tensor in data.values():
            tensor[:, 0] += step / 4096
        return data

    def reset(self):
        super().reset()
        return self.observations(0), {}

    def step(self, actions):
        self._frame_counter += 1
        n = (self._frame_counter - 1) % 16 + 1
        row = torch.arange(self.num_envs)
        terminal = (row % 11 == 2) & (n == 6)
        timeout = (row % 7 == 1) & (n == 11)
        if self.mask == "dense":
            terminal = row % 17 == n % 17
        elif self.mask in ("none", "local"):
            timeout = terminal = row < 0
        return self.observations(n), actions[:, 0].clone(), terminal, timeout, {}


class StopBeforeUpdate(EnvStatsAlgoObserver):
    def after_steps(self):
        return OmegaConf.create({"probe": True})


def digest(v):
    return hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def inputs(tensors):
    result = {}
    for key, value in tensors.items():
        if isinstance(value, torch.Tensor):
            result[key] = digest(value)
        elif isinstance(value, (list, tuple)):
            for i, tensor in enumerate(value):
                result[f"{key}/{i}"] = digest(tensor)
    return result


def make_agent(args, folder):
    cfg = load_config()
    config = OmegaConf.to_container(cfg.agent, resolve=True)
    assert isinstance(config, dict)
    params = config["params"]
    train = params["config"]
    train["train_dir"] = folder
    for network in (params["network"], train["central_value_config"]["network"]):
        network["activation_chunk_rows"] = args.rows
    assert (train["num_actors"], train["expl_coef_block_size"], train["horizon_length"]) == (24576, 4096, 16)
    assert train["minibatch_size"] == train["central_value_config"]["minibatch_size"] == 98304
    scene = Control(cfg)  # ty: ignore[abstract-class-instantiation]  # DirectRLEnv boundary
    scene.mask = args.mask
    obs = torch.load(args.resume, map_location="cpu", weights_only=True)[0]["obs"]
    scene.readings = {"policy": obs["obs"][:, :-1], "critic": obs["states"][:, :-1]}
    register_rlgames_env(scene, "cuda:0", 10, 1, name="probe")
    runner = Runner(EnvStatsAlgoObserver() if args.cycle else StopBeforeUpdate())
    runner.load({"params": params})
    runner.set_vec_env(vecenv.create_vec_env("probe", train["num_actors"]))
    agent = runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)
    agent.restore(str(args.resume))
    agent.init_tensors()
    agent.obs = agent.env_reset()
    agent.update_epoch()
    return agent


def inspect_batch(agent, name, network, work, idx, mask):
    data = network.dataset[idx]
    if mask == "local":
        # The sole interior reset falls in the first sequence of the inspected logical batch.
        data["dones"].reshape(-1, 16)[0, 7] = 1
    trace = {"rows": len(data["returns"]), "inputs": inputs(data)}
    assert trace["rows"] == [98304, 98304, 98304, 163840][idx]
    scale = agent.scaler.get_scale() if name == "actor" else 1.
    model = network.model
    arrays = {}

    def observe(module, items, output):
        trace["normalized"] = digest(items[0]["obs"])
        for key, value in output.items():
            if isinstance(value, torch.Tensor):
                arrays["out/" + key] = value.detach().cpu()
            elif isinstance(value, tuple):
                for i, tensor in enumerate(value):
                    arrays[f"out/{key}/{i}"] = tensor.detach().cpu()

    def before_clip(key):
        def collect(gradient):
            arrays["raw/" + key] = gradient.detach().cpu() / scale
        return collect

    model.register_forward_hook(observe)
    for key, param in model.named_parameters():
        param.register_hook(before_clip(key))
    updates = []
    network.optimizer.register_step_post_hook(lambda *_: updates.append(1))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    trace["entry"] = torch.cuda.memory_allocated()
    result = work(data)
    trace["peak"] = torch.cuda.max_memory_allocated()
    trace["reserved"] = torch.cuda.max_memory_reserved()
    trace["steps"] = len(updates)
    trace["stats"] = inputs(dict(model.named_buffers()))
    trace["scaler"] = agent.scaler.state_dict()
    trace["adam_steps"] = sorted({int(entry["step"]) for entry in network.optimizer.state.values()})
    if name == "actor":
        arrays["loss/aggregates"] = torch.tensor([float(torch.as_tensor(result[i]).detach()) for i in (0, 1, 2, 3, 4, 5, 8)])
        arrays["loss/entropies"] = torch.tensor(result[-1]["entropies"])
        trace["clip_fraction_complement"] = result[-1]["on_policy_contrib"]
        trace["e_clip"] = agent.e_clip
        arrays["old_logp"] = data["old_logp_actions"].detach().cpu()
    else:
        arrays["loss/critic"] = torch.tensor(result)
    for key, param in model.named_parameters():
        if param.grad is not None:
            arrays["grad/" + key] = param.grad.detach().cpu()
            arrays["parameter/" + key] = param.detach().cpu()
    print(name, "peak MiB", trace["peak"] / 2**20, "reserved", trace["reserved"] / 2**20, "Adam", trace["steps"])
    assert trace["steps"] == 1 and all(torch.isfinite(v).all() for v in arrays.values())
    return trace, arrays


def probe(agent, args):
    networks = {"critic": agent.central_value_net, "actor": agent}
    result = {"kind": "synthetic", "mask": args.mask, "idx": args.index, "rows": args.rows}
    arrays = {}
    if args.cycle:
        steps = {key: [] for key in networks}
        sizes = {key: [] for key in networks}
        for key, item in networks.items():
            item.optimizer.register_step_post_hook(lambda *_, k=key: steps[k].append(1))
            item.model.register_forward_pre_hook(
                lambda _, items, k=key: sizes[k].append(len(items[0]["obs"])) if torch.is_grad_enabled() else None
            )
        outcome = agent.train_epoch()
        assert agent.curr_frames == 393216
        assert all(seq == [98304, 98304, 98304, 163840] * 2 for seq in sizes.values())
        result.update(steps={k: len(v) for k, v in steps.items()}, sizes=sizes, seconds=outcome[2],
                      lr=agent.last_lr, kl=[float(k) for k in outcome[8]], scaler=agent.scaler.state_dict())
        result["buffers"] = {name: inputs(dict(net.model.named_buffers())) for name, net in networks.items()}
        result["adam_steps"] = {
            name: sorted({int(s["step"]) for s in net.optimizer.state.values()}) for name, net in networks.items()
        }
        path = Path(agent.experiment_dir) / "cuda.jsonl"
        for row in map(json.loads, path.read_text().splitlines()):
            if row["phase"] in ("after_actor", "after_critic"):
                name = row["phase"][6:]
                result[name] = {"peak": row["peak_allocated"], "reserved": row["peak_reserved"]}
                print(name, "peak MiB", row["peak_allocated"] / 2**20, "reserved", row["peak_reserved"] / 2**20)
        assert result["steps"] == {"actor": 8, "critic": 8}
    else:
        agent.train_epoch()
        for key, work in (("critic", agent.central_value_net.train_critic), ("actor", agent.train_actor_critic)):
            item = networks[key]
            result[key], arrays[key] = inspect_batch(agent, key, item, work, args.index, args.mask)
            item.dataset.update_values_dict(None)
    return result, arrays


def difference(x, y):
    x, y = x.double().ravel(), y.double().ravel()
    delta = x - y
    relative = delta.norm() / max(float(x.norm()), 1e-12)
    return {"different": int((x != y).sum()), "max_abs": float(delta.abs().max()), "rel_l2": float(relative),
            "cosine": float(torch.cosine_similarity(x, y, dim=0)) if x.norm() and y.norm() else None,
            "sq_diff": float(delta.square().sum()), "sq_ref": float(x.square().sum())}


def compare(result, arrays, base):
    expected = json.loads(base.read_text())
    assert all(result[k] == expected[k] for k in ("mask", "idx"))
    checks = []
    if arrays:
        reference = torch.load(base.with_suffix(".pt"), map_location="cpu", weights_only=True)
        for name, values in arrays.items():
            trace = result[name]
            assert all(trace[k] == expected[name][k] for k in (
                "inputs", "normalized", "rows", "steps", "stats", "scaler", "adam_steps"))
            if name == "actor":
                old = values.pop("old_logp")
                if "old_logp" in reference[name]:
                    assert torch.equal(old, reference[name].pop("old_logp"))
                # This comparison is done after recording memory peaks. Use the
                # same CUDA exp, dtype and strict clip comparisons as the trainer.
                old = old.cuda()
                epsilon = trace["e_clip"]

                def clip_decision(outputs, old=old, epsilon=epsilon):
                    ratio = torch.exp(old - outputs["out/prev_neglogp"].cuda())
                    return (ratio < 1. + epsilon) & (ratio > 1. - epsilon)

                orig, tested = clip_decision(reference[name]), clip_decision(values)
                assert float(orig.float().mean()) == expected[name]["clip_fraction_complement"]
                assert float(tested.float().mean()) == trace["clip_fraction_complement"]
                trace["clip_mask_changed"] = int((orig != tested).sum())
                trace["clip_mask_fraction"] = trace["clip_mask_changed"] / len(old)
                checks.append(trace["clip_mask_fraction"] <= .001)
                print("PPO threshold differences", trace["clip_mask_changed"], "/", len(old))
            assert values.keys() == reference[name].keys()
            details = {key: difference(reference[name][key], value) for key, value in values.items()}
            trace["differences"] = details
            for kind in ("loss", "out", "raw", "grad", "parameter"):
                rows = [v for k, v in details.items() if k.startswith(kind + "/")]
                relative = (sum(v["sq_diff"] for v in rows) / max(sum(v["sq_ref"] for v in rows), 1e-24)) ** .5
                maximum = max(v["max_abs"] for v in rows)
                trace[kind] = {"max_abs": maximum, "rel_l2": relative}
                print(name, kind, "max abs", maximum, "relative L2", relative)
                checks.append(relative <= .005)
                if kind == "raw":
                    before = sum(v["sq_ref"] for v in rows) ** .5
                    after = sum(float(v.double().square().sum()) for k, v in values.items() if k.startswith("raw/")) ** .5
                    trace["gradient_norm"] = {"reference": before, "candidate": after}
                    checks.append((before > 1.) == (after > 1.))
                if kind in ("grad", "parameter"):
                    checks.append(maximum <= .001)
                if kind == "loss":
                    checks.extend(torch.allclose(reference[name][key], value, atol=1e-4, rtol=.002)
                                  for key, value in values.items() if key.startswith("loss/"))
    else:
        checks.extend(result[k] == expected[k] for k in ("sizes", "steps", "scaler", "lr", "buffers", "adam_steps"))
        result["kl_delta"] = [abs(a - b) for a, b in zip(result["kl"], expected["kl"], strict=True)]
        checks.append(max(result["kl_delta"]) < .001)
    return all(checks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resume", required=True, type=Path)
    ap.add_argument("--mask", choices=("none", "dense", "sparse", "local"), default="dense")
    ap.add_argument("--index", type=int, choices=(0, 3), default=3)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--cycle", action="store_true")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--reference", type=Path)
    args = ap.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        agent = make_agent(args, tmp)
        result, arrays = probe(agent, args)
        agent.writer.close()
    if args.reference:
        result["matched"] = compare(result, arrays, args.reference)
    elif arrays:
        torch.save(arrays, args.output.with_suffix(".pt"))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.reference:
        assert result["matched"], "numerical accuracy or optimizer mismatch"
    # train_epoch calls torch.cuda.empty_cache() before each PhysX sampling phase, so
    # cached segments return to the driver. Only live allocations bound the solver.
    for name, allocated in (("actor", 2546), ("critic", 2684)):
        assert result[name]["peak"] <= allocated * 2**20, "live GPU memory over budget"
