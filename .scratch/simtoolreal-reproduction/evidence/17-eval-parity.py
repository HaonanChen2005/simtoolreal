"""Read-only CPU reproduction of SAPG deployment actions and values from one verified source."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from deployment.wuji_sapg import WujiSapgPlayer
from simtoolreal_shared.robot_profile import load_robot_profile


def tensor_hash(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def evaluate(root, rows):
    info = json.loads((root / "verified.json").read_text())
    checkpoint = root / info["path"]
    with checkpoint.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == info["sha256"]
    obs = torch.load(checkpoint, weights_only=True, map_location="cpu")[0]["obs"]
    cfg = yaml.safe_load((root / ".hydra/config.yaml").read_text())
    params = cfg["agent"]["params"]
    if rows:
        for net in (params["network"], params["config"]["central_value_config"]["network"]):
            net["activation_chunk_rows"] = rows
        params["config"]["motion_telemetry"] = True
    profile = load_robot_profile("m6s-wuji", m6s_usd=cfg["env"]["assets"]["m6s_usd"])
    # Reuse the 24,576 recorded readings in order. This is not an environment trajectory.
    width = 1536
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "candidate.yaml"
        source.write_text(yaml.safe_dump(cfg))
        player = WujiSapgPlayer(source, checkpoint, profile=profile, group_id=0, num_envs=width)
        actions, values = [], []
        for t in range(16):
            if t in (4, 11):
                player.reset(torch.arange(width) % 3 == 1)
            block = slice(t * width, (t + 1) * width)
            actions.append(player.get_normalized_action(obs["obs"][block, :-1]))
            values.append(player.get_value(obs["states"][block, :-1]))
        assert torch.isfinite(torch.cat(actions)).all() and torch.isfinite(torch.cat(values)).all()
        return {"rows": rows, "epoch": info["epoch"], "checkpoint": info["sha256"],
                "group_id": 0, "actions": tensor_hash(torch.cat(actions)), "values": tensor_hash(torch.cat(values)),
                "examples": 16 * width, "reset_at": [4, 11]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--reference", type=Path)
    args = ap.parse_args()
    result = evaluate(args.root, args.rows)
    if args.reference:
        reference = json.loads(args.reference.read_text())
        assert all(v == reference[k] for k, v in result.items() if k != "rows")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
