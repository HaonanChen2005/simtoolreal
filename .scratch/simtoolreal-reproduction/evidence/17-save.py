"""Preserve a read-only, authenticated M6S checkpoint and its training records."""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from deployment.wuji_sapg import WujiSapgPlayer
from simtoolreal_shared.robot_profile import load_robot_profile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retained_lines(path, epoch):
    return [line for line in path.read_text().splitlines(keepends=True)
            if line.endswith("\n") and json.loads(line)["epoch"] <= epoch]


def motion_prefix(path, epochs):
    lines = retained_lines(path, epochs[-1])
    if len(lines) != len(epochs):
        raise ValueError("Missing or repeated motion records before this checkpoint")
    for line, epoch in zip(lines, epochs, strict=True):
        item = json.loads(line)
        if (not item["complete"] or item["epoch"] != epoch or item["policy_steps"] != 16 * epoch
                or item["steps"] != 16 or item["worlds_per_group"] != 4096
                or [group["group"] for group in item["groups"]] != list(range(6))):
            raise ValueError(f"Motion records disagree with epoch {epoch}")
    return "".join(lines)


def check_weights(path, cfg, expected, run_id, profile):
    player = WujiSapgPlayer(cfg, path, profile=profile, group_id=0)
    action = player.get_normalized_action(torch.zeros(1, 134))
    value = player.get_value(torch.zeros(1, 156))
    if action.shape != (1, 27) or value.shape != (1, 1) or not (
        torch.isfinite(action).all() and action.abs().max() <= 1 and torch.isfinite(value).all()
    ):
        raise ValueError("Invalid inference output")
    state = torch.load(path, map_location="cpu", weights_only=True)[0]
    if bool(state.get("recovery_only", False)) != (expected["kind"] == "recovery"):
        raise ValueError("The checkpoint role differs from its recorded kind")
    critic = state["central_value_train"]
    env = state["env_state"]
    epoch = expected["epoch"]
    if not (
        state["lineage"] == {"attempt_id": run_id, "experiment_id": expected["experiment_id"]}
        and player.frame == critic["frame"] == expected["frame"] == epoch * 393216
        and player.epoch == critic["epoch"] == epoch
        and env["policy_steps"] == 16 * epoch and env["success_tolerance"] == expected["success_tolerance"]
        and expected["log_frame"] == (epoch - 1) * 393216
        and math.isfinite(expected["mean_reward"])
    ):
        raise ValueError("Policy, critic, curriculum, lineage or training counts differ")
    summary = {"policy_steps": env["policy_steps"], "group_id": 0,
               "action_shape": list(action.shape), "value_shape": list(value.shape)}
    for name, optimizer in (("actor", state["optimizer"]), ("critic", critic["optimizer"])):
        steps = [int(s["step"]) for s in optimizer["state"].values()]
        if not steps or min(steps) < 1 or any(
            not torch.isfinite(x).all() for part in optimizer["state"].values()
            for x in part.values() if isinstance(x, torch.Tensor)
        ):
            raise ValueError(f"Invalid {name} optimizer")
        summary[name + "_adam"] = {"parameters": len(steps), "min_step": min(steps), "max_step": max(steps)}
    return summary


def preserve(run, epoch, kind, source):
    manifest = json.loads((run / "run.json").read_text())
    cfg = run / "resolved.yaml"
    config = yaml.safe_load(cfg.read_text())
    usd = Path(config["env"]["assets"]["m6s_usd"])
    if manifest["check_only"] or manifest["run_id"] != run.name or any(
        digest(path) != manifest[key + "_sha256"] for key, path in (
            ("config", cfg), ("asset", usd), ("model", usd.with_name("model.json"))
        )
    ):
        raise ValueError("Invalid run or changed inputs")
    experiment = manifest["experiment"]
    logs = run / experiment
    epoch_rows = retained_lines(logs / "epochs.jsonl", epoch)
    saved_rows = retained_lines(logs / "checkpoints.jsonl", epoch)
    record = json.loads(epoch_rows[-1])
    selected, = [r for r in map(json.loads, saved_rows) if r["epoch"] == epoch and r["kind"] == kind]
    if record["epoch"] != epoch or any(
        record[k] != selected[k] for k in ("experiment_id", "attempt_id", "frame")
    ):
        raise ValueError("Epoch and checkpoint disagree")
    relative = Path(selected["path"])
    if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != experiment:
        raise ValueError("Checkpoint path outside the experiment")
    target = run / "verified" / f"epoch-{epoch:06d}-{kind}" / run.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        base = Path(tmp) / run.name
        dest = base / relative
        dest.parent.mkdir(parents=True)
        shutil.copyfile(source or run / relative, dest)
        if digest(dest) != selected["sha256"]:
            raise ValueError("The requested version was replaced or the file is corrupt")
        shutil.copytree(run / ".hydra", base / ".hydra")
        for name in ("resolved.yaml", "run.json"):
            shutil.copyfile(run / name, base / name)
        for name, lines in (("epochs", epoch_rows), ("checkpoints", saved_rows)):
            (base / experiment / (name + ".jsonl")).write_text("".join(lines))
        if config["agent"]["params"]["config"].get("motion_telemetry"):
            prefix = motion_prefix(run / "motion.jsonl", [json.loads(line)["epoch"] for line in epoch_rows])
            (base / "motion.jsonl").write_text(prefix)
        for name in ("resume.jsonl", "restore-state.jsonl"):
            if (logs / name).is_file():
                shutil.copyfile(logs / name, base / experiment / name)
        for name in ("cuda.jsonl", "pause.jsonl"):
            if (logs / name).is_file():
                (base / experiment / name).write_text("".join(retained_lines(logs / name, epoch)))
        profile = load_robot_profile("m6s-wuji", m6s_usd=usd)
        proof = check_weights(dest, base / ".hydra/config.yaml", {**record, "kind": kind}, run.name, profile)
        proof.update({**selected, **record, "source_run": str(run), "stored": str(target / relative),
                      "config_sha256": manifest["config_sha256"], "commit": manifest["commit"]})
        (base / "verified.json").write_text(json.dumps(proof, indent=2) + "\n")
        files = sorted(p for p in base.rglob("*") if p.is_file())
        (base / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(base)}\n" for p in files))
        for path in base.rglob("*"):
            path.chmod(0o555 if path.is_dir() else 0o444)
        base.rename(target)
        target.chmod(0o555)
    print(json.dumps(proof, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--kind", choices=["best", "last", "history", "recovery"], required=True)
    parser.add_argument("--source", type=Path, help="Existing copy with the exact recorded digest")
    args = parser.parse_args()
    preserve(args.run.resolve(), args.epoch, args.kind, args.source)
