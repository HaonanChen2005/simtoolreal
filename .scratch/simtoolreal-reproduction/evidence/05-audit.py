"""Verify the B claw hammer run against the full-frame Issue 04 ray caster."""

import argparse
import json
import runpy
import subprocess
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.font_manager import FontProperties
from PIL import Image
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import WORK_ROOT, check_output
from dextoolbench.prepare_sources import sha256
from dextoolbench.reconstruct_mesh import FULL_MESH
from dextoolbench.track_poses import DEFAULT_TASK, tracking_inputs

ROOT = WORK_ROOT / "B/derived" / DEFAULT_TASK / "v1"
EVIDENCE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text())


def check_movie(movie):
    metadata = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,avg_frame_rate,nb_read_frames,duration",
            "-of",
            "json",
            str(movie),
        ]
    )
    stream = json.loads(metadata)["streams"][0]
    assert int(stream["nb_read_frames"]) == 495
    assert stream["avg_frame_rate"] == "30/1"
    assert (stream["width"], stream["height"]) == (960, 540)
    print("Decoded", stream)


def compare_first(T):
    check = load(ROOT / "visible_check/first_hit.json")["Visible surface"]
    ref = np.asarray(check["T_C_H"])
    np.testing.assert_allclose(ref, np.load(ROOT / "visible_check/T_C_H_visible.npy"))
    change_mm = 1000 * (T[:3, 3] - ref[:3, 3])
    angle = np.degrees(Rotation.from_matrix(T[:3, :3] @ ref[:3, :3].T).magnitude())
    print(
        "04 visible surface IoU, median |dz| mm",
        check["first_hit_iou"],
        check["abs_z_error_mm"]["median"],
    )
    print(
        "05 minus 04 in C (mm)",
        change_mm,
        "norm mm",
        np.linalg.norm(change_mm),
        "rotation deg",
        angle,
    )


def draw(poses, checks, samples, figure):
    # Full-frame rays from the earlier independent review, without the tracking
    # implementation's image crop. Do not run the fitting step or change a pose.
    original = runpy.run_path(str(EVIDENCE / "04-depth.py"))
    scene = original["scene_for"](trimesh.load_mesh(ROOT / FULL_MESH, process=False))
    demo = ROOT / "demo"
    K = np.loadtxt(demo / "cam_K.txt")
    v, u = np.indices((540, 960))
    rays = np.stack(
        ((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), axis=-1
    )
    font = FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), facecolor="#f9f8f4")
    fig.subplots_adjust(
        left=0.03, right=0.97, bottom=0.07, top=0.835, hspace=0.38, wspace=0.08
    )
    fig.text(
        0.03,
        0.94,
        "羊角锤 · 相机坐标系下的位姿复核",
        fontproperties=font,
        size=19,
        color="#172932",
    )
    fig.text(
        0.03,
        0.892,
        "B  /  v1     ·     495 帧     ·     相对时间按 30 Hz 估算     ·     深度误差仅统计有效重叠像素",
        fontproperties=font,
        size=11,
        color="#42555f",
    )
    for x, color, label in [
        (0.675, "#018b80", "SAM 2 可见掩码"),
        (0.83, "#ae6206", "完整网格投影"),
    ]:
        fig.text(x, 0.94, "━━  " + label, fontproperties=font, color=color, size=12)
    for ax, (i, label) in zip(axes.flat, samples):
        q = checks[i]
        name = f"frame_{i:04d}.png"
        rgb = np.asarray(Image.open(demo / "rgb" / name))
        mask = np.asarray(Image.open(demo / "masks" / name).convert("L")) > 0
        depth = np.asarray(Image.open(demo / "depth" / name)) / 1000
        T = np.eye(4)
        T[:3, 3] = poses[i, :3]
        T[:3, :3] = Rotation.from_quat(poses[i, 3:]).as_matrix()
        if i == 0:
            compare_first(T)
        z, _ = original["cast"](scene, T, rays)
        hit = np.isfinite(z) & (z > 0)
        ok = hit & mask & (depth > 0)
        delta = 1000 * (z - depth)[ok]
        iou = (mask & hit).sum() / (mask | hit).sum()
        median, p95 = np.percentile(np.abs(delta), [50, 95])
        assert ok.sum() == q["overlap_pixels"]
        np.testing.assert_allclose(
            [iou, median, p95],
            [q["iou"], q["median_abs_z_mm"], q["p95_abs_z_mm"]],
            atol=1e-6,
        )
        edge = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)[ok] <= 3
        large = np.abs(delta) > 100
        print(
            f"{i:04d}  IoU={iou:.6f}  overlap={ok.sum()}  median |dz|={median:.4f} mm  signed median={np.median(delta):.4f} mm  P95={p95:.4f} mm  |dz|>100 mm={large.sum()} (within 3 px of SAM boundary={(large & edge).sum()})"
        )
        ax.imshow(rgb, interpolation="nearest")
        ax.contour(mask, [0.5], colors="#25f2cd", linewidths=1.15)
        ax.contour(hit, [0.5], colors="#ffbd46", linewidths=1.25)
        y, x = np.nonzero(mask | hit)
        cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
        ax.set(xlim=(cx - 98, cx + 98), ylim=(cy + 72, cy - 72))
        ax.set_axis_off()
        ax.set_title(
            f"{label}    ·    {i:04d}    /    {i / 30:.2f} s",
            loc="left",
            pad=8,
            fontproperties=font,
            fontsize=11.5,
            color="#182d36",
        )
        ax.text(
            0,
            -0.092,
            f"IoU {iou:.3f}     中位数 {median:.2f} mm     P95 {p95:.1f} mm",
            transform=ax.transAxes,
            fontproperties=font,
            size=10,
            color="#405464",
        )
    if figure:
        check_output(figure, ROOT)
        with figure.open("xb") as output:
            fig.savefig(output, format="png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="fp-03")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    run = ROOT / "tracking" / args.run
    data, checks = load(run / "poses.json"), load(run / "reprojection.json")
    metadata = load(run / "run.json")
    assert metadata["output_dir"] == str(run)
    assert metadata["poses_sha256"] == sha256(run / "poses.json")
    assert (
        metadata["git_commit"]
        and metadata["code_sha256"]["dextoolbench/track_poses.py"]
    )
    print("Tracking run", json.dumps(metadata, indent=2))
    assert data["inputs"] == tracking_inputs(ROOT)
    assert data["timebase"] == {"source": "nominal_fps", "fps": 30}
    assert (data["transform"], data["position_unit"], data["quaternion_order"]) == (
        "T_C_H",
        "m",
        "xyzw",
    )
    assert "poses_robot" not in data and not data["lost_frames"]
    assert len(checks) == 495 and [c["frame"] for c in checks] == list(range(495))
    assert all(c["loss"] is None for c in checks)
    np.testing.assert_array_equal(data["timestamps_s"], np.arange(495) / 30)
    np.testing.assert_array_equal(
        data["timestamps_s"], [q["timestamp_s"] for q in checks]
    )
    poses = np.array(data["poses_cam"])
    assert (
        poses.shape == (495, 7) and np.isfinite(poses).all() and (poses[:, 2] > 0).all()
    )
    np.testing.assert_allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-12)
    print(
        "B v1 495 aligned RGB-D, masks, timestamps and xyz+xyzw camera poses. Loss flags:",
        len(data["lost_frames"]),
    )
    print(
        "Timebase",
        data["timebase"],
        "first/last (s)",
        data["timestamps_s"][0],
        data["timestamps_s"][-1],
    )
    print("Source hashes and input identity", json.dumps(data["inputs"], indent=2))
    print("FoundationPose", json.dumps(data["foundationpose"], indent=2))
    for path in sorted(run.iterdir()):
        print(sha256(path), path.name)
    check_movie(run / "reprojection.mp4")
    for field in ("iou", "overlap_pixels", "median_abs_z_mm", "p95_abs_z_mm"):
        values = [row[field] for row in checks]
        print(field, "min / median / max", np.percentile(values, [0, 50, 100]))
    iou = min(checks, key=lambda row: row["iou"])
    median = max(checks, key=lambda row: row["median_abs_z_mm"])
    p95 = max(checks, key=lambda row: row["p95_abs_z_mm"])
    samples = [
        (0, "首帧"),
        (data["lift_frame"], "已抬起"),
        (494, "末帧"),
        (iou["frame"], "轮廓 IoU 最低"),
        (median["frame"], "深度误差中位数最高"),
        (p95["frame"], "深度误差 P95 最高"),
    ]
    draw(poses, checks, samples, args.figure)


if __name__ == "__main__":
    main()
