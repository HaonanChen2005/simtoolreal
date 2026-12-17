"""Causal RGB-D tool tracking in the task frame, independent of ROS and the camera SDK."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from dextoolbench.data_paths import check_output
from dextoolbench.prepare_sources import sha256
from dextoolbench.reconstruct_mesh import FULL_MESH, read_mask, read_rgbd
from dextoolbench.reprocess_local import process_recording
from dextoolbench.target_trajectory import _transform_poses
from dextoolbench.track_poses import (
    REVISION,
    SETTINGS,
    WEIGHTS,
    _bounded_crop_rendering,
    _camera_pose,
    _depth_registration,
    _estimator,
)

# Provisional replay limits. They have not been calibrated on a ZED.
MIN_IOU = 0.5
MIN_DEPTH_FRACTION = 0.5
MAX_Z_ERROR_MM = 30.0


class ToolTracker:
    """Consume one aligned colour, optical depth and visible tool mask at a time."""

    def __init__(
        self,
        estimator,
        mesh: Path,
        *,
        K,
        size_wh,
        T_R_C,
        T_W_R,
        max_pair_skew_ns,
        registration_selector=None,
    ):
        from dextoolbench.pose_review import CameraView

        self.registration_selector = registration_selector
        self.estimator = estimator
        self.estimator.pose_last = None
        self.K = np.asarray(K, dtype=float)
        self.transforms = [np.asarray(t, dtype=float) for t in (T_R_C, T_W_R)]
        self.shape = tuple(reversed(size_wh))
        self.view = CameraView(mesh, self.K, self.shape)
        self.max_pair_skew_ns = max_pair_skew_ns
        self.previous = (-1, -1)

    def observe(self, rgb_stamp_ns, depth_stamp_ns, *, rgb, depth_m, mask):
        row = {"rgb_stamp_ns": rgb_stamp_ns, "depth_stamp_ns": depth_stamp_ns}
        if any(type(t) is not int or t < 0 for t in (rgb_stamp_ns, depth_stamp_ns)):
            return self._loss(row, "invalid_stamp")
        if rgb_stamp_ns <= self.previous[0] or depth_stamp_ns <= self.previous[1]:
            return self._loss(row, "out_of_order")
        if abs(rgb_stamp_ns - depth_stamp_ns) > self.max_pair_skew_ns:
            return self._loss(row, "pair_skew")
        self.previous = (rgb_stamp_ns, depth_stamp_ns)
        return self._estimate(row, rgb, depth_m, mask)

    def _loss(self, row, reason):
        self.estimator.pose_last = None
        return {**row, "loss": reason, "pose": None}

    def prime(self, rgb, depth_m, mask):
        """Initialise before replay. This pre-roll never publishes a sample."""
        self.estimator.pose_last = None
        return self._estimate({}, rgb, depth_m, mask)

    def _estimate(self, row, rgb, depth_m, mask):
        if (
            not all(isinstance(frame, np.ndarray) for frame in (rgb, depth_m, mask))
            or rgb.shape != (*self.shape, 3)
            or rgb.dtype != np.uint8
            or depth_m.dtype.kind != "f"
            or depth_m.shape != self.shape
            or not np.isfinite(depth_m).all()
            or (depth_m < 0).any()
            or mask.shape != self.shape
            or mask.dtype != bool
        ):
            return self._loss(row, "invalid_rgbd")
        pixels = int(mask.sum())
        if not pixels:
            return self._loss(row, "no_visible_mask")
        if np.count_nonzero(mask & (depth_m > 0)) < max(4, MIN_DEPTH_FRACTION * pixels):
            return self._loss(row, "insufficient_depth")
        if self.estimator.pose_last is None:
            row["method"] = "register"
            matrix = self.estimator.register(
                K=self.K,
                rgb=rgb,
                depth=depth_m,
                ob_mask=mask,
                iteration=SETTINGS["register_iterations"],
            )
            if self.registration_selector and matrix is not None and self.estimator.pose_last is not None:
                matrix, review = self.registration_selector(self.estimator, self.K, depth_m, mask, matrix)
                row["registration_rank"] = review["selected_rank"]
        else:
            row["method"] = "track"
            matrix = self.estimator.track_one(
                K=self.K, rgb=rgb, depth=depth_m, iteration=SETTINGS["track_iterations"]
            )
        camera = _camera_pose(matrix)
        if camera is None or self.estimator.pose_last is None:
            return self._loss(row, "invalid_camera_pose")
        _, evidence = self.view.compare(camera, depth_m, mask)
        row.update(evidence)
        if evidence["loss"]:
            return self._loss(row, evidence["loss"])
        if evidence["iou"] < MIN_IOU:
            return self._loss(row, "occluded")
        if evidence["median_abs_z_mm"] > MAX_Z_ERROR_MM:
            return self._loss(row, "inconsistent_depth")
        world = np.array([camera])
        for transform in self.transforms:
            world = _transform_poses(world, transform)
        return {**row, "pose": world[0].tolist()}


class TrackingSource:
    """Read a sealed C release. Only its RGB-D and masks feed the pose estimator."""

    def __init__(self, recording: Path, version: str):
        manifest = process_recording(recording, version, "verify")
        work = manifest.parents[1]
        release = json.loads(manifest.read_text())
        source = json.loads((work / "sources.json").read_text())
        self.demo = work / "demo"
        self.mesh = work / FULL_MESH
        self.metadata = {
            **{
                k: source[k]
                for k in (
                    "stage",
                    "task",
                    "version",
                    "diagnostic_only",
                    "recording_id",
                    "recording_manifest_sha256",
                    "batch_id",
                    "source",
                    "tool",
                    "size_wh",
                    "timebase",
                    "K",
                    "calibration",
                )
            },
            "manifest_sha256": sha256(manifest),
            "mesh_sha256": sha256(self.mesh),
            "box_size_m": release["grasp_size_m"],
            "goals": json.loads((work / "trajectories/world-01.json").read_text())["goals"],
        }
        with (recording / "frames.csv").open(newline="") as file:
            self.timestamps = [
                (int(r["rgb_stamp_ns"]), int(r["depth_stamp_ns"])) for r in csv.DictReader(file)
            ]

    def frame(self, index):
        name = f"frame_{index:04d}.png"
        return *read_rgbd(self.demo, name), read_mask(self.demo, name)


def track_recording(
    recording: Path,
    version: str,
    output: Path,
    *,
    foundationpose: Path,
    diagnostic_30hz=False,
    occlude_frame=None,
    lose_depth_frame=None,
    unpaced=False,
):
    """Register once, then emit one JSON line per source frame at its recorded cadence."""
    source = TrackingSource(recording, version)
    check_output(output, source.demo.parents[5])
    if output.exists() or output.resolve() != output.absolute():
        raise FileExistsError(output)
    data = source.metadata
    calibration = data["calibration"]
    if diagnostic_30hz and not data["diagnostic_only"]:
        raise ValueError("Synthetic cadence is only available for diagnostic inputs")
    if diagnostic_30hz and unpaced:
        raise ValueError("Select either a timed diagnostic or unpaced throughput")
    schedule = "unpaced" if unpaced else ("synthetic_30hz" if diagnostic_30hz else "capture")
    lead = 120 if diagnostic_30hz else 0
    count = len(source.timestamps) + lead
    faults = [i for i in (occlude_frame, lose_depth_frame) if i is not None]
    if any(not 0 <= i < count for i in faults) or len(faults) != len(set(faults)):
        raise ValueError("Choose distinct fault frames within the playback")
    with TemporaryDirectory() as tmp:
        model = _estimator(foundationpose, source.mesh, Path(tmp))
        tracker = ToolTracker(
            model,
            source.mesh,
            K=data["K"],
            size_wh=data["size_wh"],
            T_R_C=calibration["T_R_C"],
            T_W_R=calibration["T_W_R"],
            max_pair_skew_ns=data["timebase"]["max_pair_skew_ns"],
            registration_selector=_depth_registration(source.mesh, 12),
        )
        with _bounded_crop_rendering(32), output.open("x", buffering=1) as file:
            before = time.monotonic_ns()
            initial = tracker.prime(*source.frame(0))
            header = {
                **data,
                "bootstrap": initial,
                "bootstrap_ns": time.monotonic_ns() - before,
                "frames": count,
                "schedule": schedule,
                "repeat_first": lead,
                "occlude_frame": occlude_frame,
                "lose_depth_frame": lose_depth_frame,
                "foundationpose": {
                    "commit": REVISION,
                    "weights_sha256": WEIGHTS,
                    **SETTINGS,
                    "registration_candidates": 12,
                    "render_batch_size": 32,
                },
                "screen": {
                    "min_iou": MIN_IOU,
                    "min_depth_fraction": MIN_DEPTH_FRACTION,
                    "max_z_error_mm": MAX_Z_ERROR_MM,
                },
            }
            print(json.dumps(header, allow_nan=False), file=file)
            epoch = time.monotonic_ns()
            for i in range(count):
                index = max(0, i - lead)
                rgb_source, depth_source = source.timestamps[index]
                if diagnostic_30hz:
                    stamp = depth_stamp = round(i * 1e9 / 30)
                    release = epoch + stamp
                else:
                    stamp, depth_stamp = rgb_source, depth_source
                    release = epoch + (stamp - source.timestamps[0][0])
                if unpaced:
                    release = time.monotonic_ns()
                delay = release - time.monotonic_ns()
                if delay > 0:
                    time.sleep(delay / 1e9)
                started = time.monotonic_ns()
                if not unpaced and i + 1 < count:
                    next_release = epoch + (
                        round((i + 1) * 1e9 / 30)
                        if diagnostic_30hz
                        else source.timestamps[i + 1][0] - source.timestamps[0][0]
                    )
                    if next_release <= started:
                        # A newer frame has arrived. Keep the gap in the trace, never publish this old pair.
                        row = {
                            "frame": i,
                            "release_ns": release,
                            "started_ns": started,
                            "ready_ns": time.monotonic_ns(),
                            "source_frame": index,
                            "source_rgb_stamp_ns": rgb_source,
                            "source_depth_stamp_ns": depth_source,
                            "rgb_stamp_ns": stamp,
                            "depth_stamp_ns": depth_stamp,
                            "loss": "superseded",
                            "pose": None,
                        }
                        print(json.dumps(row, allow_nan=False), file=file)
                        continue
                rgb, depth, mask = source.frame(index)
                if i == occlude_frame:
                    # Cover the right 80% of tool pixels with a nearer rectangular plane.
                    cut = int(np.quantile(np.nonzero(mask)[1], 0.2))
                    rgb[:, cut:] = [104, 96, 87]
                    depth[:, cut:] = 0.5 * np.median(depth[mask & (depth > 0)])
                    mask[:, cut:] = False
                if i == lose_depth_frame:
                    depth[mask] = 0
                row = tracker.observe(stamp, depth_stamp, rgb=rgb, depth_m=depth, mask=mask)
                row.update(
                    frame=i,
                    release_ns=release,
                    started_ns=started,
                    ready_ns=time.monotonic_ns(),
                )
                row.update(
                    source_frame=index,
                    source_rgb_stamp_ns=rgb_source,
                    source_depth_stamp_ns=depth_source,
                )
                print(json.dumps(row, allow_nan=False), file=file)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recording", "output", "foundationpose"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--diagnostic-30hz",
        action="store_true",
        help="Repeat the first synthetic RGB-D image for 4 s before a 30 Hz replay.",
    )
    parser.add_argument(
        "--unpaced",
        action="store_true",
        help="Measure continuous throughput with no pacing or ROS playback.",
    )
    parser.add_argument("--occlude-frame", type=int)
    parser.add_argument("--lose-depth-frame", type=int)
    track_recording(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
