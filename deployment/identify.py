"""Compare recorded M6S/Wuji responses offline. Writes a new JSON report only."""

import argparse
import hashlib
import json
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from dextoolbench.data_paths import check_report_output
from simtoolreal_shared.robot_profile import load_robot_profile


def rms(x):
    return np.sqrt(np.mean(x**2, axis=0))


def times(values, *, repeated=False):
    t = np.asarray(values)
    if (
        t.ndim != 1
        or len(t) < 2
        or t.dtype.kind != "i"
        or t[0] < 0
        or np.any(np.diff(t) < (0 if repeated else 1))
    ):
        raise ValueError("Expected increasing elapsed nanoseconds")
    return t


def joint_data(stream, names, samples, unit):
    sent = times(stream["sent_ns"])
    requested = times(stream["request_ns"], repeated=True)
    if requested.shape != sent.shape or np.any(requested > sent):
        raise ValueError("Each dispatched command must identify its previous request")
    t = times(stream["sample_ns"])
    if samples[0] < max(t[0], sent[0]) or samples[-1] > t[-1]:
        raise ValueError("Feedback or command history does not cover the comparison interval")
    if len(stream["names"]) != len(names) or set(stream["names"]) != set(names) or stream["unit"] != unit:
        raise ValueError(f"Expected one {unit} column per joint in {names}")
    columns = [stream["names"].index(name) for name in names]
    scale = np.pi / 180 if stream["unit"] == "deg" else 1.0

    def read(key, n):
        x = np.asarray(stream[key])
        if x.shape != (n, len(names)) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} samples")
        return x[:, columns] * scale

    def align(x):
        return np.column_stack([np.interp(samples - t[0], t - t[0], row) for row in x.T])

    return read("target", len(sent)), align(read("position", len(t))), align(read("velocity", len(t)))


def response(stream, names, plan, samples, data, reference=None, baseline=None):
    target, position, velocity = data
    sent = np.asarray(stream["sent_ns"])
    lags = plan["lags_ns"]
    first = plan.get("feedback_before_send", False)
    if type(first) is not bool or (first and samples[0] == sent[0]):
        raise ValueError("Feedback must have a known preceding command")
    side = "left" if first else "right"
    applied = target[np.searchsorted(sent, samples, side=side) - 1]
    errors = position - applied
    # Each candidate lag uses the same feedback samples, without pre-run padding.
    use = samples - sent[0] >= lags[-1] + int(first)
    if "lag_window_ns" in plan:
        start, end = times(plan["lag_window_ns"])
        use &= (samples >= start) & (samples <= end)
    if use.sum() < 2:
        raise ValueError("Lag search leaves fewer than two feedback samples")
    scores = np.stack(
        [
            rms(position[use] - target[np.searchsorted(sent, samples[use] - lag, side=side) - 1])
            for lag in lags
        ]
    )
    best = np.argmin(scores, axis=0)
    unique = np.isclose(scores, scores.min(axis=0), atol=1e-12, rtol=1e-9).sum(axis=0) == 1
    span = np.ptp(applied[use], axis=0)
    moving = (np.ptp(position[use], axis=0) > 0) & (span > 0)
    tracking = rms(errors)
    maximum = np.max(abs(errors), axis=0)
    peak = np.max(abs(velocity), axis=0)
    delay = (sent - stream["request_ns"]) / 1e6
    result = {
        "send_hz": (len(sent) - 1) * 1e9 / (sent[-1] - sent[0]),
        "feedback_hz": (len(stream["sample_ns"]) - 1)
        * 1e9
        / (stream["sample_ns"][-1] - stream["sample_ns"][0]),
        "lag_interval_ns": samples[use][[0, -1]].tolist(),
        "comparison_samples": len(samples),
        "lag_samples": int(use.sum()),
        "request_to_send_ms": {"p50": np.median(delay), "p95": np.percentile(delay, 95), "max": delay.max()},
        "joints": {
            name: {
                "tracking_rmse_rad": tracking[j],
                "tracking_max_rad": maximum[j],
                "peak_speed_rad_s": peak[j],
                "target_span_rad": span[j],
                "response_lag_ms": lags[best[j]] / 1e6 if unique[j] and moving[j] else None,
                "lag_at_upper_limit": bool(best[j] == len(lags) - 1) if unique[j] and moving[j] else None,
            }
            for j, name in enumerate(names)
        },
    }
    if reference is not None:
        dq = rms(position - reference[1])
        dv = rms(velocity - reference[2])
        for j, (name, metrics) in enumerate(result["joints"].items()):
            lag, observed = metrics["response_lag_ms"], baseline["joints"][name]["response_lag_ms"]
            metrics["residual"] = {
                "position_rmse_rad": dq[j],
                "velocity_rmse_rad_s": dv[j],
                "response_lag_delta_ms": None if None in (lag, observed) else lag - observed,
                "tracking_rmse_delta_rad": tracking[j] - baseline["joints"][name]["tracking_rmse_rad"],
            }
    return result


def contact(stream, samples, baseline):
    t = times(stream["sample_ns"])
    active = np.asarray(stream["active"])
    if active.dtype.kind != "b" or active.shape != t.shape or samples[0] < t[0] or samples[-1] > t[-1]:
        raise ValueError("Incomplete tool contact flags")
    active = active[np.searchsorted(t, samples, side="right") - 1]
    force = None
    if stream["normal_n"] is not None:
        n = np.asarray(stream["normal_n"])
        if n.shape != t.shape or n.dtype.kind not in "fiu" or not np.isfinite(n).all() or np.any(n < 0):
            raise ValueError("Invalid tool normal force")
        force = np.interp(samples - t[0], t - t[0], n)
    onset = samples[active][0] / 1e6 if active.any() and not active[0] else None
    duration = np.diff(samples)[active[:-1]].sum() / 1e6
    result = {
        "start_active": bool(active[0]),
        "end_active": bool(active[-1]),
        "onset_ms": onset,
        "duration_ms": duration,
        "peak_normal_n": None if force is None else force.max(),
    }
    if baseline is not None:
        observed, ref_force = baseline
        start = observed["onset_ms"]
        result["residual"] = {
            "onset_delta_ms": None if None in (onset, start) else onset - start,
            "duration_delta_ms": duration - observed["duration_ms"],
            "normal_rmse_n": None if ref_force is None or force is None else rms(force - ref_force),
        }
    return result, force


def vision(traces, report):
    # Use the same independent displacements and capture times as the #26 review.
    from deployment.tracking_review import measure

    reference = traces["reference"]["vision"]
    truth = reference["truth"]
    valid = set.intersection(
        *(
            {r["rgb_stamp_ns"] for r in trace["vision"]["rows"] if r["pose"] is not None}
            for trace in traces.values()
        )
    )
    paired = dict(
        truth,
        static_rgb_stamp_ns=[t for t in truth["static_rgb_stamp_ns"] if t in valid],
        motion=[
            m for m in truth["motion"] if m["rgb_stamp_ns"] in valid and truth["origin_rgb_stamp_ns"] in valid
        ],
    )
    report["paired_vision_samples"] = {
        "static": len(paired["static_rgb_stamp_ns"]),
        "motion": len(paired["motion"]),
    }
    for role, trace in traces.items():
        stream = trace["vision"]
        meta, rows = stream["meta"], stream["rows"]
        if meta["schedule"] != "capture" or [r["rgb_stamp_ns"] for r in rows] != [
            r["rgb_stamp_ns"] for r in reference["rows"]
        ]:
            raise ValueError("Vision traces must share the capture schedule")
        metrics = measure(meta, rows, truth)
        metrics["losses"] = dict(Counter(r["loss"] for r in rows if r["loss"] is not None))
        report[role]["vision"] = metrics
        matched = measure(meta, rows, paired)
        if role == "reference":
            paired_reference = matched
            continue
        observed = report["reference"]["vision"]
        residual = metrics["residual"] = {
            "latency_p95_ms": metrics["latency_ms"]["p95"] - observed["latency_ms"]["p95"],
            "valid_hz": metrics["valid_hz"] - observed["valid_hz"],
        }
        for part in ("jitter", "motion"):
            for name, unit in (("position", "mm"), ("angle", "deg")):
                key = f"{name}_{unit}"
                residual[f"{part}_{name}_rms_{unit}"] = (
                    matched[part][key]["rms"] - paired_reference[part][key]["rms"]
                    if matched[part] and paired_reference[part]
                    else None
                )


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require_text(record, *keys):
    for key in keys:
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Missing {key}")


def check_scope(plan, batch, source):
    """Bind the provided data-use record. Authenticity and scope remain with site staff."""
    if (
        type(plan["diagnostic_only"]) is not bool
        or batch.get("diagnostic_only", False) is not plan["diagnostic_only"]
    ):
        raise ValueError("Declaration of diagnostic data does not match batch")
    require_text(plan, "batch_id", "run_id", "clock", "rationale")
    if plan["retraining"] not in ("review", "requested", "unchanged"):
        raise ValueError("Expected retraining status review, requested or unchanged")
    require_text(batch, "tool_id")
    if not isinstance(batch["task_ids"], list) or not batch["task_ids"]:
        raise ValueError("Missing task_ids")
    if plan["diagnostic_only"]:
        return
    require_text(
        batch,
        "site_signoff",
        "device_inventory",
        "deployment_version",
        "checkpoint",
        "sim2sim_report",
        "tracking_report",
        "c_release",
        "safety_record",
        "fault_record",
        "timing_record",
    )
    if not isinstance(batch["open_items"], list):
        raise TypeError("Missing open_items")
    scope = json.loads(source("analysis_scope").read_text())
    inputs = plan["inputs"]
    expected = {
        "batch_id": plan["batch_id"],
        "run_id": plan["run_id"],
        "site_signoff": batch["site_signoff"],
        "permitted_use": "offline_identification",
        "batch_sha256": inputs["batch"]["sha256"],
        "reference_sha256": inputs["reference"]["sha256"],
    }
    if any(scope.get(k) != v for k, v in expected.items()):
        raise ValueError("The data-use record does not identify this batch, run and export")
    for key in ("command_feedback_log", "contact_log", "vision_log"):
        require_text(batch, key)
        if source(key) != (source("batch").parent / batch[key]).resolve() or (
            scope[key + "_sha256"] != inputs[key]["sha256"]
        ):
            raise ValueError(f"{key} does not match the batch and data-use record")


def compare(path):
    plan = json.loads(path.read_text())
    inputs = plan["inputs"]
    if type(plan["sync_error_ns"]) is not int or plan["sync_error_ns"] < 0 or times(plan["lags_ns"])[0] != 0:
        raise ValueError("Specify clock uncertainty and search lags starting at zero")

    @cache
    def source(key):
        data = (path.parent / inputs[key]["path"]).resolve(strict=True)
        if not data.is_file() or file_digest(data) != inputs[key]["sha256"]:
            raise ValueError(f"{key} sha256 mismatch")
        return data

    batch = json.loads(source("batch").read_text())
    if batch["batch_id"] != plan["batch_id"]:
        raise ValueError("Mismatched batch_id")
    check_scope(plan, batch, source)
    for key in inputs:
        source(key)
    usd = source("usd")
    if source("model") != usd.with_name("model.json"):
        raise ValueError("The assembly and model.json must match")
    robot = load_robot_profile("m6s-wuji", m6s_usd=usd)
    traces = {key: json.loads(source(key).read_text()) for key in ("reference", "before", "after")}
    for role, trace in traces.items():
        for field in ("batch_id", "run_id", "clock", "diagnostic_only"):
            if trace[field] != plan[field]:
                raise ValueError(f"{role} {field} mismatch")
        if role != "reference" and trace["config_sha256"] != inputs[role + "_config"]["sha256"]:
            raise ValueError(f"{role} replay config sha256 mismatch")
    config = [json.loads(source(key + "_config").read_text()) for key in ("before", "after")]
    changes = {}
    for section in ("model", "domain_randomization"):
        before, after = (c[section] for c in config)
        for name in sorted(before.keys() | after.keys()):
            if before.get(name) != after.get(name):
                changes[f"{section}.{name}"] = {"before": before.get(name), "after": after.get(name)}
    report = {role: {} for role in traces}
    report.update({key: batch[key] for key in ("tool_id", "task_ids", "checkpoint", "site_signoff")})
    report.update(
        {
            key: plan[key]
            for key in (
                "batch_id",
                "run_id",
                "clock",
                "sync_error_ns",
                "lags_ns",
                "diagnostic_only",
                "rationale",
                "retraining",
                "inputs",
            )
        }
    )
    report["lag_window_ns"] = plan.get("lag_window_ns")
    report["feedback_before_send"] = plan.get("feedback_before_send", False)
    report.update(
        batch=batch,
        plan_sha256=file_digest(path),
        batch_sha256=plan["inputs"]["batch"]["sha256"],
        changes=changes,
        repeat_if_retrained=[17, 18, 20, 21, 23, 27, 28],
    )
    for group, names in (("arm", robot.arm_names), ("hand", robot.hand_names)):
        original = traces["reference"][group]
        samples = times(original["sample_ns"])
        ref = None
        for role, trace in traces.items():
            stream = trace[group]
            unit = robot.arm_unit if role == "reference" and group == "arm" else "rad"
            data = joint_data(stream, names, samples, unit)
            if ref is not None and (
                stream["sent_ns"] != original["sent_ns"]
                or not np.allclose(data[0], ref[0], rtol=0, atol=1e-7)
            ):
                raise ValueError("Replay must use the same dispatched commands and timestamps")
            report[role][group] = response(
                stream, names, plan, samples, data, ref, report["reference"].get(group)
            )
            if role == "reference":
                ref = data
    samples = times(traces["reference"]["contact"]["sample_ns"])
    observed = None
    for role, trace in traces.items():
        result = contact(trace["contact"], samples, observed)
        report[role]["contact"] = result[0]
        if role == "reference":
            observed = result
    if not plan["diagnostic_only"] or any(t.get("vision") is not None for t in traces.values()):
        if any(not t.get("vision") for t in traces.values()):
            raise ValueError("Missing matched vision records")
        if (
            not plan["diagnostic_only"]
            and traces["reference"]["vision"]["meta"].get("diagnostic_only") is not False
        ):
            raise ValueError("Missing non-diagnostic #26 vision source")
        vision(traces, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        check_report_output(args.output)
        result = compare(args.plan)
        report = json.dumps(result, indent=2, allow_nan=False)
        with args.output.open("x") as f:
            f.write(report + "\n")
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
