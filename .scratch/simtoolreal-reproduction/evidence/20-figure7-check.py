"""Cross-check a measured Figure 7 against TensorBoard, trial files and CPU replay."""

import argparse
import csv
import hashlib
import json
from itertools import groupby
from math import isclose
from pathlib import Path
from statistics import fmean

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TRAIN = Path.home() / "Desktop/simtoolreal-integration/outputs/spec-tickets/17"
STEPS = 24576 * 16


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(record):
    path = Path(record["path"])
    assert digest(path) == record["sha256"], path
    return path


def segment(attempt, selected):
    folder = TRAIN / attempt / "0_m6s_wuji_sapg"
    (event_path,) = (folder / "summaries").glob("events.out.tfevents.*")
    tb = EventAccumulator(str(event_path), size_guidance={"scalars": 0}).Reload()
    log = folder / "epochs.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    for key, field in (("info/epochs", "epoch"), ("rewards/step", "mean_reward")):
        assert [(x.step, x.value) for x in tb.Scalars(key)] == [
            (row["log_frame"], row[field]) for row in rows if row[field] is not None
        ], (attempt, key)
    for chosen, recorded in zip(selected, rows[: len(selected)], strict=True):
        assert chosen == {k: "" if v is None else str(v) for k, v in recorded.items()}
    return {
        "attempt": attempt,
        "epochs_used": [int(selected[0]["epoch"]), int(selected[-1]["epoch"])],
        "epochs_logged": len(rows),
        "rewards_logged": len(tb.Scalars("rewards/step")),
        "last_training_step": int(selected[-1]["frame"]),
        "events": str(event_path),
        "events_sha256": digest(event_path),
        "epochs_sha256": digest(log),
    }


def summary(point, rows, epoch):
    run = point["run_id"]
    proof_path = Path(__file__).with_name(f"20-{run}.json")
    proof = json.loads(proof_path.read_text())
    report = json.loads(checked(point["report"]).read_text())
    plan = json.loads(checked(point["plan"]).read_text())
    assert proof["run_id"] == run == plan["run_id"] == report["campaign"]["run_id"]
    assert all(point[k] == plan[k] for k in ("inputs", "policy", "trial_seeds"))
    assert point["campaign"] == report["campaign"]
    for key, source_record in plan["inputs"].items():
        assert proof["sha256"][key] == source_record["sha256"]
        checked(source_record)
    assert proof["scope"] == plan["scope"] == report["scope"] == "checkpoint"
    assert proof["seed"] == 42 and plan["trial_seeds"] == [42] and proof["group_id"] == plan["policy"]["group_id"] == 0
    assert (
        point["plan"]["sha256"] == proof["sha256"]["plan"] and point["report"]["sha256"] == proof["sha256"]["campaign"]
    )
    assert all(point[key] == value for key, value in proof["epoch_log"].items())
    assert epoch == {key: "" if value is None else str(value) for key, value in proof["epoch_log"].items()}
    assert len(rows) == len(proof["tasks"]) == 24 and {r["task"] for r in rows} == set(proof["tasks"])
    progress = []
    warmup = after = steps = terminal = 0
    for row in rows:
        task = row["task"]
        (trial,) = report["tasks"][task]["trials"]
        assert trial["trial"] == 1 and all(str(v) == row[k] for k, v in trial.items())
        assert (
            row["frame"] == epoch["frame"]
            and row["epoch"] == epoch["epoch"]
            and row["attempt_id"] == epoch["attempt_id"]
        )
        assert trial["threshold_m"] == 0.015 and trial["comparison"] == "<="
        cpu = proof["tasks"][task]
        source = Path(trial["source"])
        assert digest(source) == cpu["source_sha256"] == row["source_sha256"] == report["sources"][str(source)]
        data = json.loads(source.read_text())
        assert data["run"]["git_commit"] == proof["evaluation_commit"] and not data["run"]["local_changes"]
        hits = [x["arrival_policy_step"] for x in data["goal_trace"] if x["arrival_policy_step"] is not None]
        assert hits == cpu["arrival_steps"] and len(hits) == trial["goals_reached"]
        warmup += int(0 in hits)
        after += sum(i > 0 for i in hits)
        steps += trial["policy_steps"]
        terminal += int("terminal_frame" in trial)
        assert trial["total_goals"] == cpu["goal_count"]
        progress.append(100 * len(hits) / trial["total_goals"])
        assert isclose(progress[-1], trial["progress_pct"])
    assert terminal == 24 * proof.get("terminal_poses_verified", False)
    assert (warmup, after, steps) == (proof["warmup_hits"], proof["post_warmup_hits"], proof["decisions"])
    assert isclose(fmean(progress), point["mean_progress_pct"]) and isclose(
        fmean(progress), proof["overall"]["mean_progress_pct"]
    )
    return {
        "run": run,
        "epoch": point["epoch"],
        "frame": point["frame"],
        "reward": point["mean_reward"],
        "tasks": len(rows),
        "mean_progress_pct": fmean(progress),
        "warmup_hits": warmup,
        "post_warmup_hits": after,
        "policy_steps": steps,
        "terminal_frames": terminal,
        "evaluation_commit": proof["evaluation_commit"],
        "cpu_replay_sha256": digest(proof_path),
        "checkpoint_sha256": proof["sha256"]["checkpoint"],
        "termination_reasons": report["overall"]["termination_reasons"],
    }


def audit(path):
    assert __debug__ and path.name == "figure7.json"
    figure = json.loads(path.read_text())
    files = {checked(x).name: Path(x["path"]) for x in figure["files"]}
    assert figure["steps_per_epoch"] == STEPS
    with files["epochs.csv"].open() as fp:
        curve = list(csv.DictReader(fp))
    for i, row in enumerate(curve, 1):
        assert (int(row["epoch"]), int(row["log_frame"]), int(row["frame"])) == (i, (i - 1) * STEPS, i * STEPS)
    segments = [segment(key, list(rows)) for key, rows in groupby(curve, key=lambda row: row["attempt_id"])]
    with files["trials.csv"].open() as fp:
        rows = list(csv.DictReader(fp))
    plotted = [p["epoch"] for p in figure["points"]]
    assert len(plotted) >= 2 and plotted == sorted(set(plotted)) and plotted[-1] == len(curve)
    assert {p["run_id"] for p in figure["points"]} == {r["run_id"] for r in rows}
    selected = []
    for point in figure["points"]:
        subset = [r for r in rows if r["run_id"] == point["run_id"]]
        selected.append(summary(point, subset, curve[point["epoch"] - 1]))
    assert len(selected) * 24 == len(rows) and len({p["evaluation_commit"] for p in selected}) == 1
    return {
        "points": selected,
        "figure_sha256": digest(path),
        "epochs": len(curve),
        "reward_points": sum(row["mean_reward"] != "" for row in curve),
        "segments": segments,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O for source and curve checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    print(json.dumps(audit(parser.parse_args().figure), indent=2, allow_nan=False))
