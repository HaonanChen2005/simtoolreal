"""Read-only checks for Issue 02. Run from the repository with PYTHONPATH=."""

import ast
import csv
import hashlib
import json
import pickletools
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from dextoolbench.data_paths import (
    OFFICIAL_ARCHIVES,
    OFFICIAL_DATA,
    OFFICIAL_POLICY,
    OFFICIAL_TRAJECTORIES,
    REPO,
    WORK_ROOT,
)
from dextoolbench.prepare_sources import TASKS, inspect_demo, sha256
from dextoolbench.process_poses import process_poses

TASK = "hammer/claw_hammer/swing_down"
ASSETS = REPO / "assets/urdf/dextoolbench"
SAMPLE = OFFICIAL_DATA / TASK
WORK = WORK_ROOT / "B/derived" / TASK / "v1"


def inventory():
    """Compare the local assets and trajectories to the recorded HTTP HEAD responses."""
    with Path(__file__).with_name("02-downloads.tsv").open() as f:
        urls = {r["task"]: r for r in csv.DictReader(f, delimiter="\t")}
    assert set(urls) == {*TASKS, "pretrained_policy"}
    assert all(row["http"] == "200" and int(row["bytes"]) > 0 for row in urls.values())
    print("Archive bytes for 24 demos:", sum(int(urls[t]["bytes"]) for t in TASKS))
    parts = {}
    for task in TASKS:
        category, name, action = task.split("/")
        folder = ASSETS / category / name
        for suffix in (".urdf", "_decomposed.urdf"):
            robot = ET.parse(folder / (name + suffix))
            for mesh in robot.findall(".//mesh"):
                assert (folder / mesh.attrib["filename"]).stat().st_size > 0
        parts[name] = len(robot.findall(".//collision/geometry/mesh"))
        assert parts[name] > 0
        scene = ASSETS / "environments" / (task + ".urdf")
        assert ET.parse(scene).getroot().tag == "robot"
        sequence = json.loads((OFFICIAL_TRAJECTORIES / (task + ".json")).read_text())
        poses = np.array([sequence["start_pose"], *sequence["goals"]])
        assert len(poses) > 1 and poses.shape[1] == 7 and np.isfinite(poses).all()
        assert np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5)
        print(
            f"{category}/{name}/{action}: {parts[name]} hulls, {len(poses) - 1} goals"
        )
    assert len(TASKS) == 24 and len(parts) == 12
    print("Total collision mesh references:", sum(parts.values()))


def tree_digest(files):
    lines = "".join(f"{digest}  {name}\n" for name, digest in sorted(files.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def compare_archives():
    """Check each original against the retained release archives, when available."""
    for relative in ("dextoolbench/data/" + TASK, "pretrained_policy"):
        archive = OFFICIAL_ARCHIVES / (relative + ".zip")
        if not archive.is_file():
            print("Original ZIP unavailable:", archive)
            continue
        with ZipFile(archive) as zipped:
            files = [m for m in zipped.infolist() if not m.is_dir()]
            for member in files:
                unpacked = (REPO / relative).parent / member.filename
                with zipped.open(member) as source:
                    expected = hashlib.file_digest(source, "sha256").hexdigest()
                assert sha256(unpacked) == expected, unpacked
        print(
            archive.name,
            archive.stat().st_size,
            sha256(archive),
            "matching files:",
            len(files),
        )


def policy():
    config = OFFICIAL_POLICY / "config.yaml"
    model = OFFICIAL_POLICY / "model.pth"
    cfg = yaml.safe_load(config.read_text())
    print("Policy:", cfg["task"]["name"], cfg["task"]["env"]["asset"]["kukaAllegro"])
    print("Recurrent layer:", cfg["train"]["params"]["network"]["rnn"])
    print("Privileged actions:", cfg["task"]["env"]["privilegedActions"])
    # Inspect the PyTorch archive without executing its pickle.
    with ZipFile(model) as checkpoint:
        assert checkpoint.testzip() is None
        metadata = next(p for p in checkpoint.namelist() if p.endswith("/data.pkl"))
        tokens = [
            (op.name, value)
            for op, value, _ in pickletools.genops(checkpoint.read(metadata))
        ]
        assert ("BINUNICODE", "a2c_network.mu.weight") in tokens
        assert ("BINUNICODE", "a2c_network.rnn.rnn.weight_ih_l0") in tokens
        print("Checkpoint metadata:", metadata)
        for key in ("epoch", "frame"):
            index = tokens.index(("BINUNICODE", key))
            operation, value = tokens[index + 2]
            assert operation in ("BININT", "LONG1") and isinstance(value, int)
            print(key, value)
        print("Checkpoint members:", len(checkpoint.namelist()))
    for path in (config, model):
        print(path.relative_to(REPO), path.stat().st_size, sha256(path))


def sample():
    info = inspect_demo(SAMPLE)
    files = info.pop("sha256")
    assert info["frame_count"] == 495 and info["size_wh"] == [960, 540]
    assert len(files) == 1486
    print("RGB-D:", info)
    print("Raw input files:", len(files), tree_digest(files))
    saved = json.loads((WORK / "sources.json").read_text())
    assert saved["sha256"] == files
    for name, digest in files.items():
        copied = WORK / "demo" / name
        assert not copied.samefile(SAMPLE / name) and sha256(copied) == digest
    masks = sorted((SAMPLE / "masks").glob("*.png"))
    assert [m.stem for m in masks] == [
        f"frame_{i:04}" for i in range(info["frame_count"])
    ]
    refs = {
        str(p.relative_to(SAMPLE)): sha256(p) for p in [*masks, SAMPLE / "poses.json"]
    }
    print("Official reference files:", len(refs), tree_digest(refs))
    assert set(files) | set(refs) == {
        str(p.relative_to(SAMPLE)) for p in SAMPLE.rglob("*") if p.is_file()
    }
    for path in (
        SAMPLE / "cam_K.txt",
        SAMPLE / "rgb/frame_0000.png",
        SAMPLE / "depth/frame_0000.png",
        SAMPLE / "poses.json",
        OFFICIAL_TRAJECTORIES / (TASK + ".json"),
    ):
        print(path.relative_to(REPO), sha256(path))
    depth = cv2.imread(str(SAMPLE / "depth/frame_0000.png"), cv2.IMREAD_UNCHANGED)
    hammer = cv2.imread(str(masks[0]), cv2.IMREAD_GRAYSCALE) > 0
    assert depth.dtype == np.uint16 and depth.shape == hammer.shape
    print(
        "First depth frame: nonzero fraction, median mm, masked median mm:",
        (depth > 0).mean(),
        np.median(depth[depth > 0]),
        np.median(depth[hammer & (depth > 0)]),
    )
    histogram = np.zeros(65536, dtype=np.int64)
    for frame in sorted((SAMPLE / "depth").glob("*.png")):
        image = cv2.imread(str(frame), cv2.IMREAD_UNCHANGED)
        assert image.shape == depth.shape and image.dtype == np.uint16
        histogram += np.bincount(image.ravel(), minlength=65536)
    print("Depth pixels, zero pixels:", histogram.sum(), histogram[0])
    histogram[0] = 0
    print(
        "Nonzero depth median in mm:",
        np.searchsorted(histogram.cumsum(), histogram.sum() / 2),
    )
    poses = json.loads((SAMPLE / "poses.json").read_text())
    sequence = json.loads((OFFICIAL_TRAJECTORIES / (TASK + ".json")).read_text())
    print("Official robot poses:", np.shape(poses))
    print(
        "First frame at threshold:",
        next(i for i, pose in enumerate(poses) if pose[2] >= 0.65),
    )
    assert process_poses(poses, 0.65, 10) == sequence
    print(
        "Official start and goals reproduced in memory:",
        len(sequence["goals"]),
        "goals",
    )
    return np.array(info["K"]), masks, poses


def compare_extrinsics(K, masks, poses):
    """Compare two published candidates. This is not an independent calibration."""
    viewer = REPO / "dextoolbench/visualize_demo.py"
    # Read the literal matrix without importing the interactive viewer or Isaac Gym.
    assignment = next(
        node
        for node in ast.parse(viewer.read_text()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "T_R_C"
    )
    T_view = np.array(ast.literal_eval(assignment.value.args[0]))
    example = REPO.parent / "simtoolreal_FoundationPose/calibration/T_RC_example.txt"
    T_example = np.loadtxt(example)
    print("T_R_C from viewer:", T_view.tolist())
    print("T_R_C from example:", T_example.tolist())
    print("Translation difference in metres:", (T_view - T_example)[:3, 3].tolist())
    mesh = trimesh.load_mesh(
        ASSETS / "hammer/claw_hammer/claw_hammer.obj",
        process=False,
        skip_materials=True,
    )
    assert len(masks) == len(poses)
    # FoundationPose a775233, process_all_human_videos.py:314-318,356-360.
    # Undo the fixed robot-frame translation before projecting a saved pose.
    candidates = (
        ("viewer", T_view, [0, 0, 0]),
        ("example", T_example, [0, 0, 0]),
        ("viewer + historical pose offset", T_view, [0.005, 0.0, 0.010]),
    )
    for label, T_RC, offset in candidates:
        scores = []
        for mask, pose in zip(masks, poses):
            reference = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE) > 0
            T_RO = np.eye(4)
            T_RO[:3, 3] = np.subtract(pose[:3], offset)
            T_RO[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
            T_CO = np.linalg.solve(T_RC, T_RO)
            vertices = mesh.vertices @ T_CO[:3, :3].T + T_CO[:3, 3]
            assert np.all(vertices[:, 2] > 0)
            projected = vertices @ K.T
            pixels = np.rint(projected[:, :2] / projected[:, 2:]).astype(np.int32)
            silhouette = np.zeros(reference.shape, dtype=np.uint8)
            for triangle in pixels[mesh.faces]:
                cv2.fillConvexPoly(silhouette, triangle, 1)
            scores.append(
                np.logical_and(silhouette, reference).sum()
                / np.logical_or(silhouette, reference).sum()
            )
        print(
            f"{label} IoU: n={len(scores)}, first={scores[0]:.6f}, "
            f"median={np.median(scores):.6f}, last={scores[-1]:.6f}"
        )


if __name__ == "__main__":
    inventory()
    compare_archives()
    policy()
    compare_extrinsics(*sample())
