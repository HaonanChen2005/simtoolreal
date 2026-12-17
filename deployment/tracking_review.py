"""Measure a timed task-frame tool stream. Reference motion is supplied independently."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def _stats(values):
    return {
        "rms": float(np.sqrt(np.mean(np.square(values)))),
        "p50": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def measure(meta, rows, reference=None):
    """Count valid updates after the first observation over the whole observed interval."""
    if len(rows) != meta["frames"] or len(rows) < 2:
        raise ValueError("Incomplete tracking stream")
    unpaced = meta.get("schedule") == "unpaced"
    first = rows[0]
    for i, row in enumerate(rows):
        stamp = row["rgb_stamp_ns"]
        depth = row["depth_stamp_ns"]
        previous = rows[i - 1]
        if (
            row["frame"] != i
            or type(stamp) is not int
            or type(depth) is not int
            or stamp < 0
            or depth < 0
            or (
                i
                and (
                    stamp <= previous["rgb_stamp_ns"]
                    or depth <= previous["depth_stamp_ns"]
                    or row["ready_ns"] <= previous["ready_ns"]
                )
            )
            or not row["release_ns"] <= row["started_ns"] <= row["ready_ns"]
            or (not unpaced and row["release_ns"] - first["release_ns"] != stamp - first["rgb_stamp_ns"])
        ):
            raise ValueError(f"Invalid capture or replay clock at frame {i}")
        pose = row["pose"]
        if (pose is None) != (row["loss"] is not None) or (
            pose is not None
            and (len(pose) != 7 or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1.0) > 1e-4)
        ):
            raise ValueError(f"Invalid tracking result at frame {i}")
    valid = [r["pose"] is not None for r in rows]
    elapsed = (rows[-1]["ready_ns"] - rows[0]["ready_ns"]) / 1e9
    hz = sum(valid[1:]) / elapsed
    attempted = [r for r in rows if r["loss"] != "superseded"]
    result = {
        "frames": len(rows),
        "valid": sum(valid),
        "source_hz": (len(rows) - 1) * 1e9 / (rows[-1]["rgb_stamp_ns"] - rows[0]["rgb_stamp_ns"]),
        "valid_hz": None if unpaced else hz,
        "meets_30_hz": None if unpaced else hz >= 30,
        "superseded": len(rows) - len(attempted),
        "throughput_hz": len(rows) * 1e9 / (rows[-1]["ready_ns"] - rows[0]["started_ns"])
        if unpaced
        else None,
        "processing_ms": _stats([(r["ready_ns"] - r["started_ns"]) / 1e6 for r in attempted]),
        "latency_ms": None
        if unpaced
        else _stats([(r["ready_ns"] - r["release_ns"]) / 1e6 for r in attempted]),
        "jitter": None,
        "motion": None,
    }
    if reference is None:
        return result
    if reference.get("manifest_sha256") != meta["manifest_sha256"] or not reference.get("description"):
        raise ValueError("Reference must identify this release and its independent measurement")
    poses = {r["rgb_stamp_ns"]: r["pose"] for r in rows}
    still = reference["static_rgb_stamp_ns"]
    origin = reference["origin_rgb_stamp_ns"]
    timestamps = [*still, *(item["rgb_stamp_ns"] for item in reference["motion"])]
    if any(type(t) is not int or t not in poses for t in [origin, *timestamps]) or len(
        set(timestamps)
    ) != len(timestamps):
        raise ValueError("Use distinct reference samples matching the RGB capture clock")
    static = np.array([poses[t] for t in still if poses[t] is not None])
    if len(static) >= 2:
        xyz = static[:, :3]
        rotations = Rotation.from_quat(static[:, 3:])
        result["jitter"] = {
            "requested": len(still),
            "valid": len(static),
            "position_mm": _stats(1e3 * np.linalg.norm(xyz - xyz.mean(axis=0), axis=1)),
            "angle_deg": _stats(np.rad2deg((rotations * rotations.mean().inv()).magnitude())),
        }
    start = poses[origin]
    distances, angles = [], []
    for target in reference["motion"]:
        xyz, quat = (np.asarray(target[key], dtype=float) for key in ("delta_xyz_m", "delta_xyzw"))
        if (
            xyz.shape != (3,)
            or quat.shape != (4,)
            or not np.isfinite(xyz).all()
            or not np.isfinite(quat).all()
            or abs(np.linalg.norm(quat) - 1) > 1e-4
        ):
            raise ValueError("Expected a finite task-frame displacement and unit xyzw quaternion")
        end = poses[target["rgb_stamp_ns"]]
        if end is None or start is None:
            continue
        delta = np.subtract(end[:3], start[:3])
        rotation = Rotation.from_quat(end[3:]) * Rotation.from_quat(start[3:]).inv()
        distances.append(1e3 * np.linalg.norm(delta - xyz))
        angles.append(np.rad2deg((rotation * Rotation.from_quat(quat).inv()).magnitude()))
    if distances:
        result["motion"] = {
            "requested": len(reference["motion"]),
            "valid": len(distances),
            "position_mm": _stats(distances),
            "angle_deg": _stats(angles),
        }
    return result


def make_replay(meta, rows, *, feedback, paired=False):
    """Replay measured vision delay with 60 Hz or frame-paired synthetic feedback."""
    measure(meta, rows)
    if meta.get("schedule") == "unpaced":
        raise ValueError("Unpaced throughput has no acquisition clock for ROS playback")
    origin = rows[0]["release_ns"]
    samples = {}
    for row in rows:
        if row["loss"] == "superseded":
            continue
        delivery = row["ready_ns"] - origin
        samples[delivery] = {
            "tracking": {
                "source_offset_ns": row["release_ns"] - origin,
                "pose": row["pose"],
                "frame": row["frame"],
                "loss": row["loss"],
            }
        }
        if paired:
            delay = (row["ready_ns"] - row["release_ns"]) / 1e6
            samples[delivery]["feedback"] = dict(feedback, offset_ms=-delay)
    if not paired:
        for i in range(int((rows[-1]["ready_ns"] - origin) * 60 / 1e9) + 2):
            samples.setdefault(round(i * 1e9 / 60), {})["feedback"] = feedback
    return {
        "synthetic_feedback": "paired" if paired else "60hz",
        "manifest_sha256": meta["manifest_sha256"],
        "T_W_R": meta["calibration"]["T_W_R"],
        "goals": meta["goals"],
        "box_size_m": meta["box_size_m"],
        "tail_ms": 20,
        "samples": [{"at_ms": ns / 1e6, **sample} for ns, sample in sorted(samples.items())],
    }


def main():
    """Write one measurement or one offline replay input to stdout."""
    import argparse
    import json
    from pathlib import Path

    from deployment.tool_tracking import TrackingSource
    from dextoolbench.prepare_sources import sha256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--reference", type=Path, help="Independent task-frame displacement references.")
    options.add_argument(
        "--feedback",
        type=Path,
        help="Emit a ROS replay with this synthetic joint state.",
    )
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Pair the feedback clock with vision for a control run.",
    )
    args = parser.parse_args()
    if args.paired and not args.feedback:
        parser.error("--paired requires --feedback")
    meta, *rows = map(json.loads, args.trace.read_text().splitlines())
    source = TrackingSource(Path(meta["source"]), meta["version"])
    if any(meta.get(k) != v for k, v in source.metadata.items()):
        parser.error("Tracking metadata differs from the verified release")
    synthetic = meta["schedule"] == "synthetic_30hz"
    lead = 120 if synthetic else 0
    if (
        meta["schedule"] not in ("capture", "synthetic_30hz", "unpaced")
        or (synthetic and not meta["diagnostic_only"])
        or meta["repeat_first"] != lead
        or len(rows) != len(source.timestamps) + lead
    ):
        parser.error("Playback schedule does not match the recording")
    for i, row in enumerate(rows):
        index = max(0, i - lead)
        pair = source.timestamps[index]
        clock = (round(i * 1e9 / 30),) * 2 if synthetic else pair
        if (
            row["source_frame"] != index
            or (row["source_rgb_stamp_ns"], row["source_depth_stamp_ns"]) != pair
            or (row["rgb_stamp_ns"], row["depth_stamp_ns"]) != clock
        ):
            parser.error(f"Frame {i} does not match the recording or schedule")
    if args.feedback:
        result = make_replay(
            meta,
            rows,
            feedback=json.loads(args.feedback.read_text()),
            paired=args.paired,
        )
        result["feedback_sha256"] = sha256(args.feedback)
    else:
        reference = json.loads(args.reference.read_text()) if args.reference else None
        result = measure(meta, rows, reference)
        result["reference_sha256"] = sha256(args.reference) if args.reference else None
        result["bootstrap_ms"] = meta["bootstrap_ns"] / 1e6
    result["trace_sha256"] = sha256(args.trace)
    result.update(
        {
            k: meta[k]
            for k in (
                "manifest_sha256",
                "task",
                "version",
                "recording_id",
                "diagnostic_only",
                "schedule",
                "occlude_frame",
                "lose_depth_frame",
            )
        }
    )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
