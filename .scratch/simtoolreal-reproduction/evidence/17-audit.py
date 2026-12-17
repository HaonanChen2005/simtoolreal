"""Read a completed launch, its process guard and offline W&B record. No simulation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal.datastore import DataStore


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_tracking(record, manifest):
    # The SDK generates protobuf classes for the installed protobuf major version.
    record_type = vars(wandb_internal_pb2)["Record"]
    archive = DataStore()
    archive.open_for_scan(str(record))
    matched = False
    histories = 0
    statistics = 0
    attachments = 0
    exit_code = None
    while chunk := archive.scan_data():
        entry = record_type.FromString(chunk)
        if entry.HasField("run"):
            stored = {item.key: json.loads(item.value_json) for item in entry.run.config.update}
            keys = ("commit", "experiment", "config_sha256", "asset_sha256", "model_sha256", "check_only")
            if entry.run.run_id != manifest["run_id"] or entry.run.project != manifest["project"]:
                raise ValueError("W&B experiment identity mismatch")
            if not all(stored[k] == manifest[k] for k in keys):
                raise ValueError("W&B configuration hashes or versions differ")
            if stored["num_envs"] != 24576 or stored["expl_reward_coef_scale"] != 0.005:
                raise ValueError("Unexpected W&B training scale")
            matched = True
        if entry.HasField("files"):
            attachments += len(entry.files.files)
        if entry.HasField("exit"):
            exit_code = entry.exit.exit_code
        histories += int(entry.HasField("history"))
        statistics += int(entry.HasField("stats"))
    return {
        "record_sha256": digest(record), "tracking_matched": matched, "history_records": histories,
        "stats_records": statistics, "file_records": attachments, "sdk_exit": exit_code,
    }


def audit(run):
    monitor = run.with_name(run.name + "-monitor")
    manifest = json.loads((run / "run.json").read_text())
    if manifest["run_id"] != run.name:
        raise ValueError("Output directory does not match the W&B run")
    cfg = yaml.safe_load((run / "resolved.yaml").read_text())
    env, params = cfg["env"], cfg["agent"]["params"]
    usd = Path(env["assets"]["m6s_usd"])
    for name, path in (("config", run / "resolved.yaml"), ("asset", usd), ("model", usd.with_name("model.json"))):
        if digest(path) != manifest[name + "_sha256"]:
            raise ValueError(f"File changed: {path}")
    train = params["config"]
    if train["train_dir"] != str(run) or train["full_experiment_name"] != manifest["experiment"]:
        raise ValueError("Weight destination differs from the saved configuration")
    launch = json.loads((monitor / "launch.json").read_text())
    result = json.loads((monitor / "exit.json").read_text())
    with (monitor / "resources.csv").open() as f:
        rows = list(csv.DictReader(f))
    extrema = {}
    for key in rows[0].keys() - {"timestamp"}:
        valid = [row for row in rows if row[key].strip().isdigit()]
        if valid:
            pick = min if key in ("available_kib", "gpu_free_mib") else max
            row = pick(valid, key=lambda r: int(r[key]))
            extrema[key] = [int(row[key]), row["timestamp"]]
    events = monitor / "memory.events"
    peak = monitor / "memory.peak"
    output = {
        **manifest, **result,
        "started": launch["started"],
        "memory_max_bytes": launch["memory_max_bytes"],
        "memory_peak_bytes": int(peak.read_text()) if peak.is_file() else None,
        "memory_events": dict(line.split() for line in events.read_text().splitlines()) if events.is_file() else None,
        "samples": len(rows),
        "sample_extrema": extrema,
        "console_sha256": digest(monitor / "console.log"),
        "resources_sha256": digest(monitor / "resources.csv"),
        "checkpoints": [str(p.relative_to(run)) for p in sorted(run.rglob("*.pth"))],
        "tensorboard_files": [str(p.relative_to(run)) for p in sorted(run.rglob("events.out.tfevents.*"))],
    }
    record = run / manifest["wandb_dir"] / f"run-{run.name}.wandb"
    output.update(read_tracking(record, manifest))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(audit(parser.parse_args().run.resolve()), indent=2, sort_keys=True))
