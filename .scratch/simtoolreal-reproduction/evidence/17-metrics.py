"""Compare real completed epochs, the local TensorBoard stream and an offline W&B archive."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal.datastore import DataStore

SERIES = ("info/epochs", "rewards/step", "losses/a_loss", "losses/c_loss", "losses/cval_loss", "info/kl")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def recorded_rows(run, manifest):
    db = DataStore()
    db.open_for_scan(str(run / manifest["wandb_dir"] / f"run-{run.name}.wandb"))
    output = {key: [] for key in SERIES}
    record_type = vars(wandb_internal_pb2)["Record"]
    while chunk := db.scan_data():
        record = record_type.FromString(chunk)
        if record.HasField("history"):
            row = {item.key or "/".join(item.nested_key): item.value_json for item in record.history.item}
            for key in SERIES:
                if key in row:
                    output[key].append((int(json.loads(row["global_step"])), json.loads(row[key])))
    return output


def summarize(values):
    return {"min": min(values), "median": median(values), "max": max(values)}


def audit(run):
    manifest = json.loads((run / "run.json").read_text())
    if manifest["check_only"] or manifest["run_id"] != run.name:
        raise ValueError("Expected an actual attempt")
    directory = run / manifest["experiment"]
    rows = read_rows(directory / "epochs.jsonl")
    report = {"rows": len(rows), "first": rows[0], "last": rows[-1]}
    start = 0
    if (directory / "resume.jsonl").exists():
        resume, = read_rows(directory / "resume.jsonl")
        restore, = read_rows(directory / "restore-state.jsonl")
        parent = resume["parent"]
        if parent["sha256"] != manifest["checkpoint_sha256"] or parent["path"] != manifest["checkpoint"]:
            raise ValueError("Launcher and trainer parent differ")
        if restore["source"] != restore["restored"]:
            raise ValueError("Restored state differs from the checkpoint")
        start = parent["epoch"]
        report.update(parent=parent, matched_state_fields=sorted(restore["source"]))
    for i, row in enumerate(rows, start + 1):
        if (row["epoch"], row["log_frame"], row["frame"], row["attempt_id"]) != (
            i, (i - 1) * 393216, i * 393216, run.name
        ):
            raise ValueError(f"Incorrect training counts or ID at {i}")
    events = EventAccumulator(str(directory / "summaries"), size_guidance={"scalars": 0}).Reload()
    local = {k: {v.step: v.value for v in events.Scalars(k)} for k in events.Tags()["scalars"]}
    for key, field in (("info/epochs", "epoch"), ("rewards/step", "mean_reward")):
        if local[key] != {r["log_frame"]: r[field] for r in rows if r[field] is not None}:
            raise ValueError(f"TensorBoard and epoch log disagree: {key}")
    report["nonfinite"] = [
        [key, step] for key, values in local.items() for step, value in values.items() if not math.isfinite(value)
    ]
    metrics = {}
    report["metrics"] = metrics
    for key, series in recorded_rows(run, manifest).items():
        matches = sum(math.isclose(float(y), local[key].get(x, math.nan), rel_tol=1e-6, abs_tol=1e-8) for x, y in series)
        metrics[key] = {
            "tensorboard": len(local[key]), "wandb": len(series), "matched": matches,
            "wandb_last_step": series[-1][0] if series else None,
        }
    if (directory / "cuda.jsonl").is_file():
        memory = read_rows(directory / "cuda.jsonl")
        live = {r["epoch"]: r for r in memory if r["phase"] == "before_reclaim"}
        sampled = [r for r in memory if r["phase"] == "before_sampling"]
        if any(r["allocated"] != live[r["epoch"]]["allocated"] for r in sampled):
            raise ValueError("Live allocation changed during cache release")
        report["returned_mib"] = summarize([(live[r["epoch"]]["reserved"] - r["reserved"]) / 2**20 for r in sampled])
        physics = [r["physics"] for r in memory if r.get("physics")]
        if physics:
            report["solver_samples"] = len(physics)
            report["latest_step_counters"] = {
                key: summarize([r[key] for r in physics]) for key in sorted(physics[0])
            }
        report["phase_free_mib"] = {
            key: summarize([r["free"] / 2**20 for r in memory if r["phase"] == key])
            for key in sorted({r["phase"] for r in memory})
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(audit(parser.parse_args().run.resolve()), indent=2))
