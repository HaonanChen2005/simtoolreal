"""Check the hammer export against depth and official data, then render the replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import trimesh
from matplotlib import animation
from matplotlib import pyplot as plt
from PIL import Image
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import OFFICIAL_DATA, OFFICIAL_TRAJECTORIES, WORK_ROOT
from dextoolbench.prepare_sources import sha256
from dextoolbench.reconstruct_mesh import FULL_MESH

TASK = "hammer/claw_hammer/swing_down"
WORK = WORK_ROOT / "B/derived" / TASK / "v1"


def load(path: Path):
    return json.loads(path.read_text())


def check_table(calibration: dict) -> None:
    depth_path = WORK / "demo/depth/frame_0000.png"
    assert sha256(depth_path) == calibration["table_depth_sha256"]
    depth = np.asarray(Image.open(depth_path)) / 1000
    K = np.loadtxt(WORK / "demo/cam_K.txt")
    transform = np.asarray(calibration["T_W_R"]) @ calibration["T_R_C"]
    for region in (
        calibration["table_roi_xyxy_px"],
        [750, 360, 900, 403],
        [290, 458, 450, 525],
    ):
        x, y, right, bottom = region
        v, u = np.mgrid[y:bottom, x:right]
        z = depth[v, u]
        points = np.stack(
            ((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z), axis=-1
        )
        points = points[z > 0]
        height = points @ transform[2, :3] + transform[2, 3]
        axis = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][-1]
        tilt = np.rad2deg(np.arccos(np.clip(abs(axis @ transform[2, :3]), 0, 1)))
        print(
            f"Depth ROI {region}: {len(points)} samples, z P5/P50/P95 {np.percentile(height, [5, 50, 95])} m, normal tilt {tilt:.3f} deg"
        )
        if region == calibration["table_roi_xyxy_px"]:
            np.testing.assert_allclose(
                np.median(height), calibration["table_z_world_m"], atol=1e-9
            )


def check_poses(trajectory: dict) -> None:
    calibration = trajectory["calibration"]
    camera_path = WORK / "tracking" / trajectory["tracking_run"] / "poses.json"
    assert sha256(camera_path) == trajectory["tracking_poses_sha256"]
    camera = np.asarray(load(camera_path)["poses_cam"])
    official = np.asarray(load(OFFICIAL_DATA / TASK / "poses.json"))
    official_world = load(OFFICIAL_TRAJECTORIES / f"{TASK}.json")
    robot = np.asarray(trajectory["poses_robot"])
    world = np.asarray(trajectory["poses_world"])
    offline = np.asarray(calibration["T_R_C"])
    example = offline.copy()
    example[:3, 3] += [0.03, -0.03, 0]
    offsets = np.asarray(calibration["historical_robot_offset_m"])
    for label, transform, offset in (
        ("offline", offline, np.zeros(3)),
        ("offline with historical correction", offline, offsets),
        ("example", example, np.zeros(3)),
        ("offline reversed", np.linalg.inv(offline), np.zeros(3)),
    ):
        position = (
            transform @ np.column_stack((camera[:, :3], np.ones(len(camera)))).T
        ).T[:, :3]
        angle = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_quat(
            camera[:, 3:]
        )
        errors_mm = np.linalg.norm(position + offset - official[:, :3], axis=1) * 1000
        degrees = np.rad2deg(
            (Rotation.from_quat(official[:, 3:]).inv() * angle).magnitude()
        )
        print(
            f"{label}: start/median/last position error (mm) {errors_mm[0]:.3f}/{np.median(errors_mm):.3f}/{errors_mm[-1]:.3f}, rotation (deg) {degrees[0]:.3f}/{np.median(degrees):.3f}/{degrees[-1]:.3f}"
        )
        if label == "offline with historical correction":
            np.testing.assert_allclose(robot[:, :3], position + offset, atol=1e-12)
            np.testing.assert_allclose(
                Rotation.from_quat(robot[:, 3:]).as_matrix(),
                angle.as_matrix(),
                atol=1e-12,
            )
    np.testing.assert_allclose(
        world[:, :3] - robot[:, :3], np.tile([0, 0.8, 0], (len(world), 1)), atol=1e-12
    )
    np.testing.assert_allclose(world[0], trajectory["start_pose"], atol=1e-12)
    print("Start R", robot[0].tolist())
    print("Start W", world[0].tolist())
    print("Official start W", official_world["start_pose"])
    for frame in [0, *trajectory["goal_frames"][:1], len(world) - 1]:
        angle = Rotation.from_quat(world[frame, 3:])
        print(
            f"W axes {frame}, +x {angle.as_matrix()[:, 0]}, +y {angle.as_matrix()[:, 1]}"
        )
    flip = Rotation.from_rotvec([np.pi, 0, 0])
    error_if_flipped = (
        Rotation.from_quat(official[0, 3:]).inv()
        * Rotation.from_quat(robot[0, 3:])
        * flip
    ).magnitude()
    print(
        f"Start rotation error with another 180 deg handle roll: {np.rad2deg(error_if_flipped):.3f} deg"
    )
    frames = trajectory["goal_frames"]
    first = frames[0]
    above = np.asarray(trajectory["height_above_table_m"])
    assert not np.any(above[:first] > 0.10) and above[first] > 0.10
    assert frames == list(range(first, len(world), 10))
    np.testing.assert_allclose(trajectory["goals"], world[frames], atol=1e-12)
    np.testing.assert_allclose(
        trajectory["goal_grid_s"], trajectory["goal_timestamps_s"], atol=1e-12
    )
    print(
        f"Lift threshold: frame {first - 1} {above[first - 1] * 100:.3f} cm, frame {first} {above[first] * 100:.3f} cm"
    )
    print(f"Goals {len(frames)} at 3 Hz, frames", frames)
    print("Source times", trajectory["goal_timestamps_s"])
    print(
        f"Last goal frame {frames[-1]}, last raw frame {len(world) - 1} retained in poses_world"
    )


def replay(trajectory: dict, output: Path) -> None:
    poses = np.asarray(trajectory["poses_world"])
    frames = trajectory["goal_frames"]
    last = len(poses) - 1
    table = trajectory["calibration"]["table_z_world_m"]
    mesh = trimesh.load_mesh(WORK / FULL_MESH, process=False)
    assert isinstance(mesh, trimesh.Trimesh)
    vertices = np.asarray(mesh.vertices)[:: max(1, len(mesh.vertices) // 6000)]

    def draw(rgb, world, frame: int) -> None:
        rgb.clear()
        world.clear()
        background = WORK / "demo/rgb" / f"frame_{frame:04}.png"
        with Image.open(background) as image:
            rgb.imshow(image)
        if frame == 0:
            u, v, right, bottom = trajectory["calibration"]["table_roi_xyxy_px"]
            rgb.add_patch(
                plt.Rectangle(
                    (u, v), right - u, bottom - v, fill=False, color="cyan", linewidth=1
                )
            )
        rgb.set_axis_off()
        if frame == 0:
            stage = "Start pose"
        elif frame in frames:
            stage = f"Goal {frames.index(frame) + 1}/{len(frames)}"
        else:
            stage = "Last source frame"
        rgb.set_title(
            f"{stage}\nFrame {frame:03} | {trajectory['timestamps_s'][frame]:.3f} s",
            fontsize=10,
        )
        p = poses[frame, :3]
        r = Rotation.from_quat(poses[frame, 3:])
        xyz = r.apply(vertices) + p
        world.scatter(*xyz.T, s=1, color="#db7626")
        world.plot(*poses[frames, :3].T, linewidth=0.65, color="#7992a8", alpha=0.65)
        for axis, color in zip(np.eye(3) * 0.05, ("r", "g", "b")):
            world.plot(*np.stack((p, r.apply(axis) + p)).T, color=color, linewidth=1.4)
        x, y = np.meshgrid([-0.24, 0.25], [-0.19, 0.20])
        world.plot_surface(x, y, np.full_like(x, table), color="#63a1b0", alpha=0.18)
        world.set(
            xlim=(-0.25, 0.30),
            ylim=(-0.19, 0.28),
            zlim=(0.47, 0.93),
            xlabel="X (m)",
            ylabel="Y (m)",
            zlabel="Z (m)",
        )
        world.set_box_aspect((0.55, 0.47, 0.46), zoom=0.82)
        world.set_xticks([-0.2, 0, 0.2])
        world.set_yticks([-0.1, 0, 0.2])
        world.set_zticks([0.5, 0.7, 0.9])
        world.tick_params(labelsize=8)
        world.view_init(elev=24, azim=-68)

    fig = plt.figure(figsize=(12, 7), layout="constrained")
    for index, frame in enumerate([0, frames[0], frames[-1], last]):
        draw(
            fig.add_subplot(2, 4, index + 1),
            fig.add_subplot(2, 4, index + 5, projection="3d"),
            frame,
        )
    fig.savefig(output / "keyframes.png", dpi=135)
    plt.close(fig)

    fig = plt.figure(figsize=(11, 5), layout="constrained")
    rgb = fig.add_subplot(1, 2, 1)
    world = fig.add_subplot(1, 2, 2, projection="3d")
    writer = animation.FFMpegWriter(
        fps=3, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]
    )
    with writer.saving(fig, str(output / "replay.mp4"), dpi=100):
        for frame in [0] * 3 + frames + [last] * 3:
            draw(rgb, world, frame)
            writer.grab_frame()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--replay-dir", type=Path, required=True)
    args = parser.parse_args()
    matplotlib.use("Agg")
    data = load(args.trajectory)
    print("Trajectory SHA-256", sha256(args.trajectory))
    check_table(data["calibration"])
    check_poses(data)
    args.replay_dir.mkdir()
    replay(data, args.replay_dir)


if __name__ == "__main__":
    main()
