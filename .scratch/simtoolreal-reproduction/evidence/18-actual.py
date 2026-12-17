"""Audit two preserved checkpoints across a real M6S resume, without running Kit."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from rl_games.common.checkpoint_log import CheckpointLog

from dextoolbench.figure7 import training_curve


def read_snapshot(root):
    info = json.loads((root / "verified.json").read_text())
    path = root / info["path"]
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
            raise ValueError(f"Changed checkpoint {path}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)[0]
    if (state["epoch"], state["frame"], state["lineage"]["attempt_id"]) != (info["epoch"], info["frame"], root.name):
        raise ValueError("Mismatched archive identity")
    report = {"sha256": info["sha256"], "file": str(path), "epoch": state["epoch"], "frame": state["frame"],
              "lineage": state["lineage"], "scaler": state["scaler"], "course_steps": state["env_state"]["policy_steps"],
              "tolerance": state["env_state"]["success_tolerance"], "state_sha256": CheckpointLog.state_hashes(state)}
    for name, model, optimizer in (
        ("actor", state["model"], state["optimizer"]),
        ("critic", state["assymetric_vf_nets"], state["central_value_train"]["optimizer"]),
    ):
        tensors = [*model.values(),
                   *(t for group in optimizer["state"].values() for t in group.values() if isinstance(t, torch.Tensor))]
        if not all(torch.isfinite(t).all() for t in tensors):
            raise ValueError(f"Nonfinite {name} weights, buffers, or optimizer")
        norms = {k: float(v) for k, v in model.items() if k.endswith(".count")}
        report[name] = {"tensors": len(model), "all_finite": True, "normalization_counts": norms,
                        "adam_steps": sorted({int(row["step"]) for row in optimizer["state"].values()}),
                        "lr": optimizer["param_groups"][0]["lr"]}
    return info, report


def audit(parent, child):
    first, source = read_snapshot(parent)
    last, result = read_snapshot(child)
    logs = child / "0_m6s_wuji_sapg"
    resume = json.loads((logs / "resume.jsonl").read_text())
    transfer = json.loads((logs / "restore-state.jsonl").read_text())
    if transfer["source"] != source["state_sha256"] or transfer["source"] != transfer["restored"]:
        raise ValueError("Source and live restore-state checks disagree")
    if resume["parent"]["path"] != source["file"] or resume["parent"]["sha256"] != first["sha256"]:
        raise ValueError("Recorded source differs from the selected parent")
    curve = training_curve(logs, checkpoint_sha256=last["sha256"])
    prefix = training_curve(parent / "0_m6s_wuji_sapg", checkpoint_sha256=first["sha256"])
    if len(curve) != last["epoch"] or len(prefix) != first["epoch"] or curve[:len(prefix)] != prefix:
        raise ValueError("Parent prefix or training count changed")
    if any(r["attempt_id"] != child.name for r in curve[len(prefix):]):
        raise ValueError("Unexpected interaction lineage")
    for key in ("model", "assymetric_vf_nets", "optimizer", "central_value_train"):
        if source["state_sha256"][key] == result["state_sha256"][key]:
            raise ValueError(f"No update after recovery for {key}")
    return {"parent": source, "restored_matches": sorted(transfer["restored"]),
            "first_resumed_epoch": curve[first["epoch"]], "child": result, "unique_epochs": len(curve)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("child", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.parent.resolve(), args.child.resolve()), indent=2))
