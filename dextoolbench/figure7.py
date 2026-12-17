"""Align SAPG epoch logs and DexToolBench evaluations by training interactions."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from statistics import fmean

from dextoolbench.eval_inputs import B20_SHA256, InputFile, check_evaluation_output

STEPS_PER_EPOCH = 24_576 * 16


def _rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _archive(logs: Path, digest: str) -> dict:
    for row in _rows(logs / "checkpoints.jsonl"):
        if row["sha256"] == digest:
            return row
    raise ValueError(f"{logs}: no training checkpoint for SHA-256 {digest}")


def _candidate_archive(logs: Path, digest: str) -> dict:
    archive = _archive(logs, digest)
    if archive["kind"] == "recovery":
        raise ValueError("A recovery checkpoint can only be used to resume training")
    if archive["kind"] not in {"best", "last", "history", "final", "final_epoch", "final_frame", "manual"}:
        raise ValueError("Unrecognized checkpoint role")
    return archive


def training_curve(logs: Path, *, checkpoint_sha256: str) -> list[dict]:
    """Read the training branch through one exact archive, including null rewards."""
    return _branch(logs.resolve(), checkpoint_sha256, set())


def _check_restored_state(logs: Path, resume: dict) -> None:
    """Use the before/after digests recorded by CheckpointLog.resumed."""
    path = logs / "restore-state.jsonl"
    if not path.is_file():
        raise ValueError(f"Missing restore evidence: {path}")
    state, = _rows(path)
    source = state.get("source")
    required = {"model", "assymetric_vf_nets", "optimizer", "central_value_train", "env_state",
                "scaler", "trackers", "epoch", "frame", "last_mean_rewards", "resume_config"}
    if (
        any(state.get(k) != resume[k] for k in ("experiment_id", "attempt_id"))
        or not isinstance(source, dict) or not required.issubset(source) or source != state.get("restored")
        or any(not isinstance(s, str) or not re.fullmatch("[0-9a-f]{64}", s) for s in source.values())
        or any(source[k] != hashlib.sha256(json.dumps(resume["parent"][k]).encode()).hexdigest()
               for k in ("epoch", "frame"))
    ):
        raise ValueError(f"{path}: incomplete or mismatched restored training state")


def _branch(logs: Path, digest: str, visited: set[Path], inputs: dict | None = None) -> list[dict]:
    if logs in visited:
        raise ValueError(f"Cyclic training lineage at {logs}")
    visited.add(logs)
    archive = _archive(logs, digest)
    result = []
    experiment = logs.parent.name
    resume_path = logs / "resume.jsonl"
    launch_path = logs.parent / "run.json"
    if resume_path.exists():
        resume, = _rows(resume_path)
        parent = resume["parent"]
        experiment = resume["experiment_id"]
        launch = InputFile.read(launch_path).json_object()
        if (
            launch.get("checkpoint_load_mode") != "resume" or launch.get("run_id") != logs.parent.name
            or launch.get("checkpoint") != parent["path"] or launch.get("checkpoint_sha256") != parent["sha256"]
        ):
            raise ValueError(f"{resume_path}: resume launch differs from the recorded parent")
        _check_restored_state(logs, resume)
        # Each attempt has a distinct Hydra directory. The selected archive can
        # be an explicit .old backup, whose original rolling path has changed.
        source = InputFile.verify(parent).resolve()
        root = next((p for p in source.parents if p.name == parent["attempt_id"]), None)
        if root is None or resume["attempt_id"] != logs.parent.name:
            raise ValueError(f"{resume_path}: invalid parent or attempt")
        if inputs is not None:
            _check_training_run(root, inputs)
        result = _branch(root / logs.name, parent["sha256"], visited, inputs)
        if result[-1]["experiment_id"] != experiment or any(
            result[-1][key] != parent[key] for key in ("attempt_id", "epoch", "frame")
        ):
            raise ValueError(f"{resume_path}: inconsistent parent checkpoint")
    elif launch_path.exists() and InputFile.read(launch_path).json_object().get("checkpoint"):
        raise ValueError(f"{launch_path}: a launch with a checkpoint requires a resume record")
    for row in _rows(logs / "epochs.jsonl"):
        epoch = len(result) + 1
        reward, tolerance = row["mean_reward"], row["success_tolerance"]
        if (
            row["attempt_id"] != logs.parent.name
            or row["experiment_id"] != experiment
            or type(row["epoch"]) is not int or row["epoch"] != epoch
            or type(row["log_frame"]) is not int or row["log_frame"] != (epoch - 1) * STEPS_PER_EPOCH
            or type(row["frame"]) is not int or row["frame"] != epoch * STEPS_PER_EPOCH
            or type(tolerance) not in (float, int) or not 0.01 <= tolerance <= 0.075
            or reward is not None and (type(reward) not in (float, int) or not math.isfinite(reward))
        ):
            raise ValueError(f"{logs}: invalid counts, IDs or metrics at epoch {epoch}")
        result.append(row)
        if epoch == archive["epoch"]:
            if any(row[key] != archive[key] for key in ("experiment_id", "attempt_id", "frame")):
                raise ValueError(f"{logs}: training log and checkpoint disagree")
            return result
    raise ValueError(f"{logs}: no epoch corresponding to the selected checkpoint")


def _check_training_config(path: Path, resolved: Path, name: str) -> None:
    from omegaconf import OmegaConf
    import yaml

    hydra = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    effective = yaml.safe_load(resolved.read_text())
    cfg = effective["agent"]["params"]["config"]
    env = effective["env"]
    if (
        cfg["name"] != name or env["assets"]["robot_profile"] != "m6s-wuji"
        or env["scene"]["num_envs"] != 24576 or cfg["num_actors"] != 24576
        or cfg["expl_coef_block_size"] != 4096 or cfg["horizon_length"] != 16
        or cfg["minibatch_size"] != 98304 or cfg["central_value_config"]["minibatch_size"] != 98304
        or env["assets"]["object_urdf"] or env["reset"]["fixed_trajectory_file"]
        or env["reset"].get("fixed_goal_pose") is not None
        or env["termination"]["eval_success_tolerance"] is not None
    ):
        raise ValueError("Expected full-scale M6S SAPG training on procedural tools and random goals")
    # Hydra serializes the three spaces before Gym restores their integers.
    # The launcher fills in the seed and output directory afterwards.
    for key in ("action_space", "observation_space", "state_space", "seed"):
        hydra["env"].pop(key, None)
        env.pop(key, None)
    for config in (hydra, effective):
        config["agent"]["params"]["config"].pop("train_dir", None)
    if hydra != effective:
        raise ValueError("Hydra policy configuration disagrees with resolved.yaml")


def _check_training_run(run_dir: Path, inputs: dict) -> tuple[InputFile, InputFile]:
    run = InputFile.read(run_dir / "run.json")
    resolved = InputFile.read(run_dir / "resolved.yaml")
    launch = run.json_object()
    if (
        launch["run_id"] != run_dir.name or launch["check_only"] is not False
        or launch.get("diagnostic_only") or launch.get("test_only")
        or launch["task"] != "Isaacsimenvs-SimToolReal-M6S-Direct-v0"
        or launch["agent"] != "rl_games_sapg_cfg_entry_point"
        or launch["experiment"] != "0_m6s_wuji_sapg"
        or launch["asset_sha256"] != inputs["m6s_usd"]["sha256"]
        or launch["model_sha256"] != inputs["model"]["sha256"]
        or launch["config_sha256"] != resolved.sha256
    ):
        raise ValueError("Training launch, robot or policy differs from the selected checkpoint")
    _check_training_config(run_dir / ".hydra/config.yaml", Path(resolved.path), launch["experiment"])
    return run, resolved


def training_binding(inputs: dict, policy: dict) -> dict:
    """Identify the exact Hydra launch, recorded archive and corresponding epoch."""
    config = InputFile.verify(inputs["config"])
    if config.parent.name != ".hydra" or config.name != "config.yaml":
        raise ValueError("Use the original training run's .hydra/config.yaml")
    run_dir = config.parents[1]
    if (policy["diagnostic_only"] is not False or policy.get("test_only")
            or type(policy["group_id"]) is not int or policy["group_id"] != 0):
        raise ValueError("Expected the trained leader policy")
    run, resolved = _check_training_run(run_dir, inputs)
    for key in ("checkpoint", "m6s_usd", "model"):
        InputFile.verify(inputs[key])
    logs = run_dir / "0_m6s_wuji_sapg"
    digest = inputs["checkpoint"]["sha256"]
    curve = _branch(logs.resolve(), digest, set(), inputs)
    archive = _candidate_archive(logs, digest)
    if (
        any(archive[k] != policy[k] for k in ("epoch", "frame"))
        or any(archive[k] != policy["lineage"][k] for k in ("attempt_id", "experiment_id"))
    ):
        raise ValueError("Loaded policy does not match its training checkpoint")
    return dict(run=asdict(run), resolved=asdict(resolved), archive=archive, epoch=curve[-1])


def _comparison(campaigns: list[Path]) -> tuple[list[dict], list[dict], list[dict]]:
    from dextoolbench.eval_m6s import campaign_report

    if len(campaigns) < 2:
        raise ValueError("Figure 7 needs at least two complete checkpoint campaigns")
    points, trials = [], []
    for path in campaigns:
        source = InputFile.read(path)
        plan = InputFile.read(path.with_name("plan.json"))
        selected = plan.json_object()
        if selected["scope"] != "checkpoint":
            raise ValueError("Only checkpoint evaluations belong in Figure 7")
        report = campaign_report(selected)
        if report != source.json_object():
            raise ValueError(f"{path}: campaign summary differs from raw trials")
        training = selected["policy"]["training"]
        epoch = training["epoch"]
        points.append(dict(
            **epoch, run_id=selected["run_id"], report=asdict(source), plan=asdict(plan),
            inputs=selected["inputs"], policy=selected["policy"], trial_seeds=selected["trial_seeds"],
            campaign=report["campaign"],
            mean_progress_pct=fmean(item["mean_progress_pct"] for item in report["tasks"].values()),
        ))
        for task, item in report["tasks"].items():
            for row in item["trials"]:
                trials.append(dict(
                    task=task, run_id=selected["run_id"], frame=epoch["frame"],
                    epoch=epoch["epoch"], attempt_id=epoch["attempt_id"], **row,
                    source_sha256=report["sources"][row["source"]],
                ))
    points.sort(key=lambda r: r["epoch"])
    trials.sort(key=lambda r: (r["epoch"], r["task"], r["trial"]))
    last = points[-1]
    logs = Path(last["policy"]["training"]["run"]["path"]).parent / "0_m6s_wuji_sapg"
    curve = training_curve(logs, checkpoint_sha256=last["inputs"]["checkpoint"]["sha256"])
    for key in ("epoch", "run_id"):
        if len({p[key] for p in points}) != len(points):
            raise ValueError(f"Duplicate {key} in Figure 7")
    for p in points:
        if (
            p["policy"]["training"]["epoch"] != curve[p["epoch"] - 1]
            or p["trial_seeds"] != last["trial_seeds"]
            or any(p["campaign"][k] != last["campaign"][k] for k in ("git_commit", "code_sha256", "z_offset_m"))
            or any(p["inputs"][k]["sha256"] != last["inputs"][k]["sha256"]
                   for k in ("dataset", "m6s_usd", "model"))
        ):
            raise ValueError("Different training branch, trial seeds, robot, dataset or evaluation conditions")
    if sum(row["mean_reward"] is not None for row in curve) < 2:
        raise ValueError("Insufficient completed-episode rewards for a curve")
    return curve, points, trials


def _warmup_only(trials: list[dict], run_id: str) -> bool:
    hits = [row for row in trials if row["run_id"] == run_id and row["goals_reached"]]
    for row in hits:
        if row["goals_reached"] != 1:
            return False
        source = InputFile.verify(dict(path=row["source"], sha256=row["source_sha256"]))
        trace = json.loads(source.read_text()).get("goal_trace") or []
        arrivals = [t.get("arrival_policy_step") for t in trace
                    if t.get("trial") == row["trial"] and t.get("goal_index") == 1]
        if arrivals != [0] or type(arrivals[0]) is not int:
            return False
    return bool(hits)


def _label_progress(axis, points: list[dict], trials: list[dict]) -> list[str]:
    # Keep the full percentage axis, even when all observed progress is below 1%.
    # Use axes coordinates so early checkpoints can share an x pixel in long runs.
    marked = points if len(points) <= 6 else [points[0], points[-1]]
    labels, placed = [], []
    for point in marked:
        frame, pct = point["frame"], point["mean_progress_pct"]
        label = f"e{point['epoch']}   {pct:.3f}%"
        if _warmup_only(trials, point["run_id"]):
            label += "*"
        x = min(0.87, max(0.13, frame / axis.get_xlim()[1]))
        y = (pct - axis.get_ylim()[0]) / (axis.get_ylim()[1] - axis.get_ylim()[0])
        slots = [v / 10 for v in range(1, 10) if abs(v / 10 - y) >= 0.067]
        free = [v for v in slots if all(v != b or abs(x - a) > 0.26 for a, b in placed)]
        placed.append((x, min(free, key=lambda v: abs(v - y))))
        axis.annotate("", (frame, pct), xytext=placed[-1], textcoords="axes fraction", zorder=3,
                      arrowprops=dict(arrowstyle="-", color="#569987", lw=0.9, shrinkB=5))
        axis.text(*placed[-1], label, transform=axis.transAxes, ha="center", va="center", zorder=4,
                  color="#175d50", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=1.8))
        labels.append(label)
    return labels


def _draw(path: Path, curve: list[dict], points: list[dict], trials: list[dict]) -> None:
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    cjk = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font = FontProperties(fname=cjk) if cjk.is_file() else FontProperties()
    labels = (
        ("程序化工具平均回合奖励", "DexToolBench 平均任务进度", "累计训练环境交互步数")
        if cjk.is_file() else ("Mean episode reward", "Mean DexToolBench progress", "Training interactions")
    )
    fig = Figure(figsize=(12, 4.4), layout="constrained")
    left, right = fig.subplots(1, 2, sharex=True)
    fig.suptitle("M6S / Wuji   ·   SAPG   ·   " + points[-1]["experiment_id"], fontsize=14)
    left.plot([r["frame"] for r in curve], [r["mean_reward"] for r in curve],
              color="#146c94", linewidth=1.6, marker="." if len(curve) < 30 else None)
    right.plot([r["frame"] for r in points], [r["mean_progress_pct"] for r in points],
               color="#217460", linewidth=1.8, marker="o", markersize=5)
    right.set_ylim(-2, 102)
    right.yaxis.set_major_formatter(PercentFormatter(100))
    for axis, label in zip((left, right), labels[:2], strict=True):
        axis.set_xlabel(labels[-1], fontproperties=font, labelpad=8)
        axis.set_title(label, fontproperties=font, fontsize=12, pad=10)
        axis.grid(axis="y", color="#dfe6eb")
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(0, curve[-1]["frame"] * 1.04)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    annotations = _label_progress(right, points, trials)
    if any(label.endswith("*") for label in annotations):
        note = "* 仅在零动作预热时到达目标" if cjk.is_file() else "* All hits occurred in the zero-action warm-up"
        right.set_xlabel(labels[-1] + "\n" + note, fontproperties=font, labelpad=8, linespacing=1.65)
        annotations.append(note)
    fig.savefig(path, dpi=170, metadata={"Description": " | ".join(annotations)})


def plot(campaigns: list[Path], output_dir: Path) -> None:
    """Compare complete checkpoint campaigns without selecting or changing weights."""
    check_evaluation_output(output_dir, capture_video=False)
    curve, points, trials = _comparison(campaigns)
    output_dir.mkdir(parents=True)
    for name, rows in (("epochs.csv", curve), ("trials.csv", trials)):
        with (output_dir / name).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    _draw(output_dir / "figure7.png", curve, points, trials)
    result = dict(
        points=points, steps_per_epoch=STEPS_PER_EPOCH,
        files=[asdict(InputFile.read(output_dir / name)) for name in ("epochs.csv", "trials.csv", "figure7.png")],
    )
    (output_dir / "figure7.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def _review(notes: dict) -> InputFile:
    fields = ("reward_trend", "progress_trend", "tolerance", "grasp", "lift", "manipulation",
              "convergence", "selection_reason", "first_run")
    changes = notes.get("adjustments")
    if (
        any(not isinstance(notes.get(key), str) or not notes[key].strip() for key in fields)
        or not isinstance(changes, list)
        or any(not isinstance(text, str) or not text.strip() for text in changes)
    ):
        raise ValueError("Provide the complete convergence review and adjustment history")
    first = InputFile.read(Path(notes["first_run"]))
    launch = first.json_object()
    if (
        launch.get("task") != "Isaacsimenvs-SimToolReal-M6S-Direct-v0"
        or launch.get("check_only") is not False or launch.get("run_id") != Path(first.path).parent.name
    ):
        raise ValueError("Expected the initial training run.json")
    return first


def _candidates(points: list[dict]) -> list[dict]:
    fields = ("run_id", "frame", "mean_reward", "mean_progress_pct", "success_tolerance", "report")
    return [{key: point[key] for key in fields} for point in points]


def selection_record(*, figure: Path, run_id: str, review: Path) -> dict:
    """Record an explicit decision. Do not rank candidates or control training."""
    source = InputFile.read(figure)
    result = source.json_object()
    if result["steps_per_epoch"] != STEPS_PER_EPOCH or len(result["files"]) != 3:
        raise ValueError("Missing Figure 7 tables or plot")
    for file in result["files"]:
        InputFile.verify(file)
    _, points, _ = _comparison([InputFile.verify(p["report"]) for p in result["points"]])
    if points != result["points"]:
        raise ValueError("Figure 7 points disagree with the original evaluations")
    choice, = [p for p in points if p["run_id"] == run_id]
    review_source = InputFile.read(review)
    notes = review_source.json_object()
    first = _review(notes)
    return dict(
        scope="checkpoint", platform="m6s-wuji", group_id=choice["policy"]["group_id"],
        run_id=run_id, frame=choice["frame"], epoch=choice["epoch"], policy=choice["policy"],
        inputs=choice["inputs"], figure=asdict(source), review=notes,
        first_run=asdict(first), review_source=asdict(review_source),
        candidates=_candidates(points),
    )


def freeze(*, figure: Path, run_id: str, review: Path, output_dir: Path) -> None:
    """Copy a deliberately selected, loadable archive, leaving original files intact."""
    from deployment.wuji_sapg import WujiSapgPlayer
    from simtoolreal_shared.robot_profile import load_robot_profile

    check_evaluation_output(output_dir, capture_video=False)
    if output_dir.exists():
        raise FileExistsError(f"Select a new policy directory: {output_dir}")
    record = selection_record(figure=figure, run_id=run_id, review=review)
    inputs = record["inputs"]
    profile = load_robot_profile(record["platform"], m6s_usd=inputs["m6s_usd"]["path"])
    player = WujiSapgPlayer(
        inputs["config"]["path"], inputs["checkpoint"]["path"], profile=profile, group_id=0
    )
    if not player.has_optimizer_updates:
        raise ValueError("Cannot freeze diagnostic weights or an archive without both optimizer updates")
    if (
        not player.lineage or player.lineage != record["policy"]["lineage"]
        or (player.epoch, player.frame) != (record["epoch"], record["frame"])
    ):
        raise ValueError("Loaded SAPG checkpoint differs from the selected evaluation")
    output_dir.mkdir(parents=True)
    for key, name in (("config", "config.yaml"), ("checkpoint", "model.pth")):
        dest = output_dir / name
        with Path(inputs[key]["path"]).open("rb") as src, dest.open("xb") as stream:
            shutil.copyfileobj(src, stream)
        inputs[key]["path"] = str(dest.resolve())
        InputFile.verify(inputs[key])
    with (output_dir / "policy.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)


def read_frozen_policy(path: Path) -> dict:
    """Recheck the exact selected robot, policy, dataset, decision and candidate."""
    path = Path(path).resolve(strict=True)
    record = InputFile.read(path).json_object()
    chart = json.loads(InputFile.verify(record["figure"]).read_text())
    selected, = [point for point in chart["points"] if point["run_id"] == record["run_id"]]
    review = json.loads(InputFile.verify(record["review_source"]).read_text())
    if (
        record["platform"] != "m6s-wuji" or record["scope"] != "checkpoint"
        or any(d.get("test_only") or d.get("diagnostic_only")
               for d in (record, record["policy"], record["inputs"], *record["inputs"].values()))
        or record["candidates"] != _candidates(chart["points"]) or len(chart["points"]) < 2
        or record["inputs"]["dataset"]["sha256"] != B20_SHA256
        or record["inputs"]["checkpoint"]["sha256"] != record["policy"]["training"]["archive"]["sha256"]
        or record["group_id"] != 0 or record["policy"]["group_id"] != 0
        or record["policy"]["diagnostic_only"] is not False or record["epoch"] <= 0
        or record["frame"] != record["epoch"] * STEPS_PER_EPOCH
        or any(record[k] != selected[k] for k in ("epoch", "frame", "policy"))
        or review != record["review"] or asdict(_review(review)) != record["first_run"]
    ):
        raise ValueError("Frozen policy does not match the reviewed checkpoint")
    for key in ("config", "checkpoint", "m6s_usd", "model", "dataset"):
        source = record["inputs"][key]
        actual = InputFile.verify(source)
        if source["sha256"] != selected["inputs"][key]["sha256"]:
            raise ValueError(f"Frozen {key} differs from the selected version")
        if key in ("config", "checkpoint") and actual.parent != path.parent:
            raise ValueError(f"Expected the frozen copy of {key}")
    # Read the frozen weights, but retain the provenance of the reviewed training branch.
    training = record["policy"]["training"]
    if training_binding(selected["inputs"], record["policy"]) != training:
        raise ValueError("Frozen policy differs from its reviewed training history")
    return record


def formal_binding(inputs: dict, policy: dict, *, frozen: dict | None, run_id: str, episodes: int) -> dict:
    """Require the reviewed policy and a new, ten-trial formal simulation campaign."""
    if not frozen or episodes != 10:
        raise ValueError("Formal simulation requires the frozen policy and 10 episodes per task")
    choice = read_frozen_policy(InputFile.verify(frozen))
    if (
        run_id in {candidate["run_id"] for candidate in choice["candidates"]}
        or any(inputs[k] != record for k, record in choice["inputs"].items())
        or any(policy.get(k) != value for k, value in choice["policy"].items() if k != "training")
    ):
        raise ValueError("The formal campaign must use the selected policy, inputs and a new run ID")
    return {**choice["policy"], "frozen_policy": frozen}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(required=True)
    chart = commands.add_parser("plot", help="Plot comparable checkpoint summaries from eval_m6s")
    chart.add_argument("--campaign", dest="campaigns", type=Path, nargs="+", required=True)
    chart.add_argument("--output-dir", type=Path, required=True)
    chart.set_defaults(operation=plot)
    select = commands.add_parser("freeze", help="Copy the explicitly selected and reviewed policy")
    select.add_argument("--figure", type=Path, required=True)
    select.add_argument("--run-id", required=True)
    select.add_argument("--review", type=Path, required=True)
    select.add_argument("--output-dir", type=Path, required=True)
    select.set_defaults(operation=freeze)
    args = vars(parser.parse_args())
    try:
        args.pop("operation")(**args)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
