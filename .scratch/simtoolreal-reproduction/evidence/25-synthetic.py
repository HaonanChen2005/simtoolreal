"""Generate a diagnostic RGB-D clip. No ZED images, B data or robot state."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from dextoolbench.local_recordings import import_recording
from dextoolbench.prepare_sources import sha256

TASK = "hammer/mallet_hammer/swing_down"
WIDTH, HEIGHT = 640, 480
FOCAL = 820
TIMES_MS = [
    0,
    49,
    104,
    158,
    212,
    259,
    331,
    385,
    451,
    500,
    551,
    606,
    669,
    719,
    778,
    834,
    889,
    963,
    1012,
    1079,
    1136,
    1190,
    1260,
    1311,
]
LIFT_MM = [
    0,
    0,
    1,
    10,
    21,
    35,
    49,
    62,
    76,
    91,
    107,
    121,
    135,
    146,
    153,
    158,
    158,
    155,
    146,
    134,
    120,
    102,
    83,
    65,
]


def render(source, index, lift):
    """Orthogonal boxes projected into a pinhole camera looking down at the table."""
    v, u = np.indices((HEIGHT, WIDTH))
    ray = np.stack(((u - 320) / FOCAL, (v - 240) / FOCAL, np.ones_like(v)), axis=2)
    z = np.full((HEIGHT, WIDTH), 1000.0)
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    rgb[:] = [170, 166, 157]
    rgb[(u + 2 * v) % 61 < 2] += 3
    solids = [
        ((-150, -17, 959), (-24, 17, 997), [21, 50, 97]),
        ((-27, -12, 964), (111, 12, 991), [219, 117, 26]),
        ((82, -52, 952), (141, 52, 1000), [235, 126, 19]),
        ((78, -71, 951), (145, -52, 1000), [24, 37, 43]),
        ((78, 52, 951), (145, 71, 1000), [24, 37, 43]),
        ((-144, -18, 957), (-136, 18, 998), [237, 150, 44]),
        ((-36, -18, 957), (-26, 18, 998), [237, 150, 44]),
    ]
    offset = np.array([0, 0, -lift])
    for low, high, color in solids:
        with np.errstate(divide="ignore"):
            t0, t1 = (low + offset) / ray, (high + offset) / ray
        near = np.minimum(t0, t1)
        start = near.max(axis=2)
        hit = (start < z) & (start < np.maximum(t0, t1).min(axis=2))
        z[hit] = start[hit]
        rgb[hit] = (
            np.array(color) * np.where(near[hit].argmax(axis=1) == 2, 1, 0.68)[:, None]
        )
    name = f"frame_{index:04d}.png"
    Image.fromarray(rgb).save(source / "rgb" / name)
    Image.fromarray(np.rint(z).astype(np.uint16)).save(source / "depth" / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "fixture"
    for subdir in ("rgb", "depth", "original"):
        (source / subdir).mkdir(parents=True)
    for i, lift in enumerate(LIFT_MM):
        render(source, i, lift)
    (source / "cam_K.txt").write_text(f"{FOCAL} 0 320\n0 {FOCAL} 240\n0 0 1\n")
    (source / "frames.csv").write_text(
        "frame_id,rgb_stamp_ns,depth_stamp_ns\n"
        + "".join(
            f"frame_{i:04d},{t * 1_000_000},{t * 1_000_000}\n"
            for i, t in enumerate(TIMES_MS)
        )
    )
    shutil.copyfile(__file__, source / "original/generator.py")
    metadata = {
        "schema_version": 1,
        "source_type": "local_zed2i",
        "diagnostic_only": True,
        "task": TASK,
        "recording_id": "synthetic-01",
        "batch_id": "diagnostic-only",
        "started_at": "2026-12-18T00:00:00+08:00",
        "camera_model": "ZED 2i",
        "camera_serial": "NO-CAMERA",
        "capture_software": "synthetic pinhole projection",
        "conditions": "Synthetic RGB-D and timestamps. No camera or hardware.",
        "task_direction": "Synthetic translation above a table. No actual task.",
        "original_recording": "original/generator.py",
        "tool": {
            "make_model": "procedural mallet",
            "match": "substitute",
            "differences": "cuboids only",
        },
        "timebase": {
            "source": "camera_capture",
            "clock": "synthetic",
            "max_pair_skew_ns": 0,
        },
        "camera": {
            "size_wh": [WIDTH, HEIGHT],
            "camera_frame": "synthetic_optical",
            "axes": "x_right_y_down_z_forward",
            "projection": "rectified_pinhole",
            "depth_aligned_to": "left_rectified_rgb",
            "depth_unit": "mm",
            "depth_representation": "optical_z",
            "depth_invalid": 0,
        },
        "calibration": {
            "camera_serial": "NO-CAMERA",
            "camera_frame": "synthetic_optical",
            "robot_frame": "synthetic_base",
            "world_frame": "synthetic_world",
            "position_unit": "m",
            "quaternion_order": "xyzw",
            "extrinsic_status": "independent",
            "intrinsics_source": "original/generator.py",
            "extrinsic_source": "original/generator.py",
            "table_source": "original/generator.py",
            "table_z_world_m": 0.45,
            "T_R_C": [[1, 0, 0, 0.13], [0, -1, 0, -0.21], [0, 0, -1, 1], [0, 0, 0, 1]],
            "T_W_R": [[0, -1, 0, 0.21], [1, 0, 0, 0.18], [0, 0, 1, 0.45], [0, 0, 0, 1]],
        },
    }
    (source / "recording.json").write_text(json.dumps(metadata, indent=2))
    recording = import_recording(source, output)
    prompts = {
        "task": TASK,
        "recording_manifest_sha256": sha256(recording / "manifest.json"),
        "first_rgb_sha256": sha256(recording / "rgb/frame_0000.png"),
        "object": [[242, 241, 1], [417, 226, 1]],
    }
    (output / "vision.json").write_text(json.dumps(prompts, indent=2))
    print(recording)


if __name__ == "__main__":
    main()
