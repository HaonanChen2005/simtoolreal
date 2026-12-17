"""Recheck the frozen flat-spatula input from raw depth and a full mesh."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import check_output
from dextoolbench.pose_review import CameraView
from dextoolbench.prepare_sources import sha256
from dextoolbench.reconstruct_mesh import FULL_MESH, read_mask, read_rgbd
from dextoolbench.reprocess_official import TRACKING_RUN, read_json
from dextoolbench.track_poses import reconstruction_source, replay_digests

TASK = "spatula/flat_spatula/flip_over"
AUDIT_SHA256 = "f27c4a9cf46eb57b075eb5c9f022fa65fe9c2f6f35cd57ab6a0aa29af3b604f3"
SAMPLES = (0, 101, 117, 132, 137, 140, 199, 241, 242, 352, 564)
ROWS, COLS = 7, 6


def outline(rgb, mask, hit):
    image = rgb.copy()
    for region, color in ((mask, (48, 239, 195)), (hit, (255, 172, 33))):
        lines, _ = cv2.findContours(
            region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(image, lines, -1, color, 1, cv2.LINE_AA)
    return image


def tile(image, region, label, width=226, height=147):
    v, u = np.nonzero(region)
    crop = image[
        max(0, v.min() - 10) : v.max() + 11, max(0, u.min() - 10) : u.max() + 11
    ]
    scale = min((width - 4) / crop.shape[1], (height - 23) / crop.shape[0], 1.0)
    canvas = np.full((height, width, 3), 245, np.uint8)
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    x, y = (width - crop.shape[1]) // 2, (height - 20 - crop.shape[0]) // 2
    canvas[y : y + crop.shape[0], x : x + crop.shape[1]] = crop
    cv2.putText(
        canvas,
        label,
        (5, height - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (20, 26, 32),
        1,
        cv2.LINE_AA,
    )
    return canvas


def blade(mask, hit, edge_distances):
    # In this recording the blade is always at the left end of the tool.
    # Use one fixed band of its observed horizontal span in every frame.
    _, u = np.nonzero(mask)
    left = u.min() + int(np.ptp(u) * 0.10)
    right = u.min() + int(np.ptp(u) * 0.31)
    band = np.s_[:, left:right]
    projection = hit[band]
    columns = np.flatnonzero(projection.any(axis=0))
    upper = projection[:, columns].argmax(axis=0)
    lower = hit.shape[0] - 1 - projection[::-1, columns].argmax(axis=0)
    distances = np.r_[
        edge_distances[upper, columns + left], edge_distances[lower, columns + left]
    ]
    return (
        float(hit[band].sum() / mask[band].sum()),
        float((hit & mask)[band].sum() / mask[band].sum()),
        len(columns),
        float(np.median(distances)),
    )


def load(work):
    track = work / "tracking" / TRACKING_RUN
    poses = read_json(track / "poses.json")
    run = read_json(track / "run.json")
    assert run["poses_sha256"] == sha256(track / "poses.json")
    assert run["replay_sha256"] == replay_digests(track, poses)
    assert not poses["lost_frames"]
    return poses, json.loads((track / "reprojection.json").read_text())


def review(root, output):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    check_output(output, root)
    audit = root / "B/audits/b09-v1.json"
    assert sha256(audit) == AUDIT_SHA256
    rejected = read_json(audit)["tasks"][TASK]
    assert (
        rejected["version"] == "b09-v3" and rejected["status"] == "failed_visual_review"
    )
    old = root / "B/derived" / TASK / "b09-v3"
    work = old.with_name("b20-v1")
    original, baseline = load(old)
    refined, recorded = load(work)
    assert (
        refined["refinement"]["source_poses_sha256"]
        == rejected["files"]["tracking"]["sha256"]
    )
    assert refined["timestamps_s"] == original["timestamps_s"]
    assert len(recorded) == len(baseline) == len(refined["poses_cam"]) == 565
    assert reconstruction_source(old) == reconstruction_source(work)
    for name in ("sources.json", "demo/masks/segment.json"):
        assert read_json(old / name)["sha256"] == read_json(work / name)["sha256"]

    demo = work / "demo"
    K = np.loadtxt(demo / "cam_K.txt")
    view = CameraView(reconstruction_source(work) / FULL_MESH, K, (540, 960))
    output.mkdir(parents=True, exist_ok=False)
    rotation = Rotation.from_quat(np.asarray(refined["poses_cam"])[:, 3:])
    position = np.asarray(refined["poses_cam"])[:, :3]
    records, samples, grid = [], [], []
    for i, pose in enumerate(refined["poses_cam"]):
        name = f"frame_{i:04d}.png"
        rgb, depth = read_rgbd(demo, name)
        mask = read_mask(demo, name)
        z, row = view.compare(pose, depth, mask)
        assert not row["loss"] and row["median_abs_z_mm"] < 100
        assert recorded[i] == {
            "frame": i,
            "timestamp_s": refined["timestamps_s"][i],
            **row,
        }
        old_z, old_row = view.compare(original["poses_cam"][i], depth, mask)
        assert baseline[i] == {
            "frame": i,
            "timestamp_s": original["timestamps_s"][i],
            **old_row,
        }
        # Deliberately reverse the local blade normal at the same handle centre.
        # This is a comparison after fitting. It never changes the retained pose.
        reversed_pose = (
            pose[:3]
            + (rotation[i] * Rotation.from_euler("x", 180, degrees=True))
            .as_quat()
            .tolist()
        )
        _, other = view.compare(reversed_pose, depth, mask)
        hit, old_hit = np.isfinite(z), np.isfinite(old_z)
        # Intensity edges are a post-fit check. They can also come from the
        # background, so report both the distances and the number of columns.
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 25, 65, L2gradient=True)
        field = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
        old_width, old_coverage, old_count, old_px = blade(mask, old_hit, field)
        width, coverage, count, px = blade(mask, hit, field)
        common = hit & mask & (depth > 0)
        diff = depth - z
        outlier = common & (np.abs(diff) > 0.10)
        prev = max(0, i - 1)
        records.append(
            {
                "frame": i,
                "iou": row["iou"],
                "median_abs_z_mm": row["median_abs_z_mm"],
                "p95_abs_z_mm": row["p95_abs_z_mm"],
                "overlap_pixels": row["overlap_pixels"],
                "pixels_over_100_mm": int(outlier.sum()),
                "measured_z_outliers_median_mm": float(np.median(depth[outlier]) * 1000)
                if outlier.any()
                else None,
                "rendered_z_outliers_median_mm": float(np.median(z[outlier]) * 1000)
                if outlier.any()
                else None,
                "blade_width_ratio": width,
                "blade_coverage": coverage,
                "edge_columns": count,
                "edge_distance_px": px,
                "step_mm": float(1000 * np.linalg.norm(position[i] - position[prev])),
                "step_deg": float(
                    np.rad2deg((rotation[i] * rotation[prev].inv()).magnitude())
                ),
                "old_iou": old_row["iou"],
                "old_median_abs_z_mm": old_row["median_abs_z_mm"],
                "old_blade_width_ratio": old_width,
                "old_blade_coverage": old_coverage,
                "old_edge_columns": old_count,
                "old_edge_distance_px": old_px,
                "roll180_iou": other["iou"],
                "roll180_median_abs_z_mm": other["median_abs_z_mm"],
            }
        )
        image = outline(rgb, mask, hit)
        grid.append(
            tile(
                image,
                mask | hit,
                f"#{i}    {row['iou']:.3f}    {row['median_abs_z_mm']:.1f} mm",
            )
        )
        if len(grid) == ROWS * COLS or i == 564:
            grid.extend([np.full_like(grid[0], 245)] * (ROWS * COLS - len(grid)))
            sheet = np.vstack(
                [np.hstack(grid[k : k + COLS]) for k in range(0, len(grid), COLS)]
            )
            assert cv2.imwrite(
                str(output / f"sheet-{i // (ROWS * COLS):02d}.png"), sheet[:, :, ::-1]
            )
            grid = []
        if i in SAMPLES:
            residual = rgb.copy()
            residual[common & (abs(diff) < 0.03)] = (70, 205, 100)
            residual[common & (diff >= 0.03)] = (220, 90, 50)
            residual[common & (diff <= -0.03)] = (32, 105, 235)
            region = mask | hit | old_hit
            samples.append(
                np.hstack(
                    [
                        tile(rgb, region, f"RGB   #{i}", 290, 175),
                        tile(
                            outline(rgb, mask, old_hit),
                            region,
                            f"b09-v3   {old_row['iou']:.3f}   {old_row['median_abs_z_mm']:.1f} mm",
                            290,
                            175,
                        ),
                        tile(
                            image,
                            region,
                            f"b20-v1   {row['iou']:.3f}   {row['median_abs_z_mm']:.1f} mm",
                            290,
                            175,
                        ),
                        tile(residual, region, f"Depth   #{i}", 290, 175),
                    ]
                )
            )
    assert cv2.imwrite(str(output / "20-flat-flip.png"), np.vstack(samples)[:, :, ::-1])
    with (output / "20-frames.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Rechecked {len(records)} frames and both original and refined replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review(args.root, args.out)
