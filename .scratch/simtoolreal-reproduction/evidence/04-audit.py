"""Run with PYTHONPATH=. and the Issue 04 SAM 2 interpreter after mesh.sh review."""

import hashlib
import json
import subprocess

import numpy as np
from PIL import Image

from dextoolbench.data_paths import OFFICIAL_DATA, REPO, WORK_ROOT
from dextoolbench.mesh_geometry import grasp_box, grasp_corners, transform
from dextoolbench.prepare_sources import prepare_demo, sha256
from dextoolbench.reconstruct_mesh import (
    REVISIONS,
    SAM2_SHA256,
    check_masks,
    check_orbit,
    part_points,
    verify_object,
)

TASK = "hammer/claw_hammer/swing_down"
TOOLS = REPO / ".cache/issue04"


def tree_digest(files):
    # Same sorted digest format as the input audit of Issue 02.
    lines = "".join(f"{digest}  {name}\n" for name, digest in sorted(files.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def check_model_files():
    for repo, sha in REVISIONS.items():
        folder = TOOLS / "src" / repo
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=folder, text=True
        ).strip()
        assert rev == sha
        subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=folder, check=True)
        print(repo, rev, "tracked files unchanged")
    models = json.loads((REPO / "dextoolbench/sam3d_weights.json").read_text())
    print(models["repository"], models["revision"])
    expected = {
        f"checkpoints/hf/{name}": value for name, value in models["sha256"].items()
    }
    expected["checkpoints/sam2_hiera_large.pt"] = SAM2_SHA256
    expected["torch/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth"] = (
        "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"
    )
    expected[
        "hfhome/hub/models--Ruicheng--moge-vitl/snapshots/"
        "ad326bfb61facd6c52b5a825bc1e34d7c97d9672/model.pt"
    ] = "da96b09a0485a3c45a5aa455e67743c8b4efc4dd8437c1f2aa93c2b4303d957f"
    for name, reference in expected.items():
        path = TOOLS / name
        assert sha256(path) == reference, path
        print(reference, path.stat().st_size, name)


def check_demo(work):
    sample = OFFICIAL_DATA / TASK
    sources = json.loads((work / "sources.json").read_text())
    refs = {
        str(p.relative_to(sample)): sha256(p)
        for p in [*(sample / "masks").glob("*.png"), sample / "poses.json"]
    }
    # Pin the two independent tree digests recorded in the Issue 02 audit.
    for name, files, expected in [
        (
            "Raw input files",
            sources["sha256"],
            "c6efdb22bd620525c96ab54872cad1015fb7836f3c89045d9cd84251d8e1ec7f",
        ),
        (
            "Official reference files",
            refs,
            "a3e8f618490b2e3dcc3b9226a26bad0a754b07a9d342b1ad57289c5460a5aa05",
        ),
    ]:
        line = f"{name}: {len(files)} {tree_digest(files)}"
        assert tree_digest(files) == expected, line
        print("Same as Issue 02:", line)

    masks = verify_object(work / "demo")
    assert not (work / "demo/poses.json").exists()
    assert len(masks["sha256"]) == sources["frame_count"] == 495
    areas, scores = [], []
    for name in sorted(masks["sha256"]):
        local = work / "demo/masks" / name
        original = sample / "masks" / name
        assert not local.samefile(original)
        with Image.open(local) as image:
            pred = np.asarray(image.convert("L"))
        assert ((pred == 0) | (pred == 255)).all()
        pred = pred > 0
        with Image.open(original) as image:
            ref = np.asarray(image.convert("L")) > 0
        areas.append(int(pred.sum()))
        scores.append((pred & ref).sum() / (pred | ref).sum())
    print(
        "B masks",
        len(areas),
        "nonempty",
        np.count_nonzero(areas),
        "area range",
        min(areas),
        max(areas),
    )
    print(
        "B mask vs official mask IoU (reference only):",
        "first",
        scores[0],
        "median",
        np.median(scores),
        "last",
        scores[-1],
    )
    print("Object clicks [u, v, label]", masks["points_xy_label"])
    print("B mask digest", tree_digest(masks["sha256"]))


def check_outputs(work):
    mesh = work / "mesh"
    orbit = work / "orbit"
    names, _, poses = check_orbit(orbit)
    assert len(names) == 120
    np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-6)
    config = json.loads(
        (REPO / "dextoolbench/prompts/claw_hammer_swing_down.json").read_text()
    )
    assert config["task"] == TASK
    assert config["object"] == verify_object(work / "demo")["points_xy_label"]
    for part in ["handle", "head"]:
        directory = mesh / f"{part}_masks"
        record = json.loads((directory / "segment.json").read_text())
        assert record["points_xy_label"] == config[part]
        assert record["sha256"] == check_masks(orbit, directory)
        print(
            part,
            len(names),
            "clicks [u, v, label]",
            record["points_xy_label"],
            "mask digest",
            tree_digest(record["sha256"]),
        )
    counts = []
    for name in names:
        with Image.open(mesh / "handle_masks" / name) as h, Image.open(
            mesh / "head_masks" / name
        ) as t, Image.open(orbit / "depth" / name) as z:
            handle, head = (
                np.asarray(h.convert("L")) > 0,
                np.asarray(t.convert("L")) > 0,
            )
            valid = np.asarray(z) > 0
            counts.append(
                [(handle & valid).sum(), (head & valid).sum(), (head & handle).sum()]
            )
    counts = np.asarray(counts)
    assert (counts[:, :2] > 0).all()
    print("Minimum per-view valid pixels (handle, head)", counts[:, :2].min(0))
    print("Total overlap of both parts in pixels", counts[:, 2].sum())
    reconstruction = json.loads(
        (work / "reconstruction/reconstruction.json").read_text()
    )
    assert reconstruction["segmentation_sha256"] == sha256(
        work / "demo/masks/segment.json"
    )
    print(
        "Reconstructed frame",
        reconstruction["frame"],
        "median depth m",
        reconstruction["depth_median_m"],
    )
    print(
        "Model scale",
        reconstruction["scale_m_per_model_unit"],
        "peak torch bytes",
        reconstruction["peak_torch_bytes"],
    )
    box = json.loads((mesh / "grasp_box.json").read_text())
    # Reconstruct the physical box again from the masks, in the measured
    # frame, without trusting the lengths or centroid in the exported JSON.
    change = np.load(mesh / "T_H_H0.npy")
    np.testing.assert_allclose(change, box["T_H_H0"], atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(change[:3, :3]), 1.0, atol=1e-8)
    np.testing.assert_allclose(change[:3, :3].T @ change[:3, :3], np.eye(3), atol=1e-8)
    np.testing.assert_allclose(np.load(mesh / "T_C_H.npy"), box["T_C_H"], atol=1e-9)
    measured = np.linalg.inv(change) @ np.load(mesh / "T_H_W.npy")
    points = part_points(orbit, mesh / "handle_masks")
    original = grasp_box(transform(measured, points))
    corners = transform(change, grasp_corners(original))
    delta = np.linalg.norm(corners[:, None] - grasp_corners(box)[None, :], axis=-1)
    assert delta.min(axis=1).max() < 1e-7
    print("Max reconstructed grasp corner error (m)", delta.min(axis=1).max())
    np.testing.assert_allclose(np.array(box["policy_scale"]) * 0.04, box["size_m"])
    print("Grasp box (m) and transforms", json.dumps(box, indent=2))
    print("Measurements", (work / "review/measurements.json").read_text())
    for path in sorted(
        [
            *(mesh / "mesh_handle_frame").rglob("*"),
            *mesh.glob("*.npy"),
            *mesh.glob("*.json"),
            *mesh.glob("*.txt"),
            *(work / "review").glob("*"),
            *(work / "visible_check").glob("*"),
            orbit / "mesh_orbit.mp4",
            work / "reconstruction/mesh/mesh.obj",
        ]
    ):
        if path.is_file():
            print(sha256(path), path.relative_to(work))


if __name__ == "__main__":
    check_model_files()
    work = prepare_demo(OFFICIAL_DATA, WORK_ROOT, TASK, "v1")
    print("Verified work directory", work)
    check_demo(work)
    check_outputs(work)
