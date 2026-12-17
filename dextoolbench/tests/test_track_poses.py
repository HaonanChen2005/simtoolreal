"""Public boundaries of the offline camera-frame tracking pipeline."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
from PIL import Image

from dextoolbench.prepare_sources import prepare_demo


@pytest.fixture
def work(tmp_path):
    task = "hammer/claw_hammer/swing_down"
    raw = tmp_path / "official" / task
    for stream in ("rgb", "depth"):
        (raw / stream).mkdir(parents=True)
    (raw / "cam_K.txt").write_text("50 0 3\n0 50 2\n0 0 1\n")
    for i in range(3):
        name = f"frame_{i:04d}.png"
        Image.new("RGB", (6, 4), (42, 0, i)).save(raw / "rgb" / name)
        Image.fromarray(np.full((4, 6), 875 + i, dtype=np.uint16)).save(
            raw / "depth" / name
        )
    return prepare_demo(tmp_path / "official", tmp_path / "work", task, "v1")


def test_changed_depth_is_rejected_before_tracking(work):
    from dextoolbench.track_poses import tracking_inputs

    Image.new("I;16", (6, 4), 1234).save(work / "demo/depth/frame_0001.png")
    with pytest.raises(ValueError, match="frame_0001"):
        tracking_inputs(work)


@pytest.mark.parametrize("field", ["version", "depth_unit", "task", "K", "output"])
def test_different_source_version_or_units_cannot_be_published(work, field):
    from dextoolbench.track_poses import tracking_inputs

    path = work / "sources.json"
    record = json.loads(path.read_text())
    record[field] = "different"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=field):
        tracking_inputs(work)


@pytest.fixture
def reconstructed(work):
    trimesh = pytest.importorskip("trimesh")
    from trimesh.visual import TextureVisuals

    from dextoolbench.prepare_sources import sha256
    from dextoolbench.reconstruct_mesh import REVISIONS, SAM2, SAM2_SHA256

    demo = work / "demo"
    masks = demo / "masks"
    masks.mkdir()
    for png in (demo / "rgb").glob("*.png"):
        Image.new("L", (6, 4), 255).save(masks / png.name)
    segment = masks / "segment.json"
    segment.write_text(
        json.dumps(
            {
                "frame": "frame_0000",
                "commit": REVISIONS[SAM2],
                "sources_sha256": sha256(work / "sources.json"),
                "checkpoint_sha256": SAM2_SHA256,
                "size_wh": [6, 4],
                "sha256": {p.name: sha256(p) for p in masks.glob("*.png")},
            }
        )
    )
    raw = work / "reconstruction/mesh/mesh.obj"
    obj = work / "mesh/mesh_handle_frame/mesh_handle_frame.obj"
    mesh = trimesh.creation.box(extents=[0.12, 0.08, 0.05])
    mesh.visual = TextureVisuals(
        uv=np.zeros((8, 2)), image=Image.new("RGB", (4, 4), "red")
    )
    for target in (raw, obj):
        target.parent.mkdir(parents=True)
        mesh.export(target)
    (work / "reconstruction/reconstruction.json").write_text(
        json.dumps(
            {
                "frame": "frame_0000",
                "depth_unit": "mm",
                "depth_median_m": 0.875,
                "mesh_sha256": sha256(raw),
                "K_px": np.loadtxt(demo / "cam_K.txt").tolist(),
                "segmentation_sha256": sha256(segment),
            }
        )
    )
    (work / "mesh/grasp_box.json").write_text(
        json.dumps(
            {
                "frame": "H",
                "mesh_sha256": sha256(obj),
                "T_W_H": np.eye(4).tolist(),
                "head_center_W_m": [0.04, 0, 0],
                "reference_urdf": "claw_hammer_decomposed.urdf",
            }
        )
    )
    return work


def test_camera_tracking_identifies_the_complete_handle_frame_mesh(reconstructed):
    from dextoolbench.prepare_sources import sha256
    from dextoolbench.track_poses import tracking_inputs

    data = tracking_inputs(reconstructed)
    assert data["frame_count"] == 3 and data["depth_unit"] == "mm"
    assert data["tool_frame"] == "H"
    assert data["mesh_sha256"] == sha256(
        reconstructed / "mesh/mesh_handle_frame/mesh_handle_frame.obj"
    )
    assert data["initial_mask_sha256"] == sha256(
        reconstructed / "demo/masks/frame_0000.png"
    )


def test_two_demo_tracks_can_use_one_versioned_asset(reconstructed, tmp_path):
    from dextoolbench.prepare_sources import sha256
    from dextoolbench.track_poses import mesh_source_record, tracking_inputs

    task = "hammer/claw_hammer/swing_side"
    official = tmp_path / "official"
    shutil.copytree(official / "hammer/claw_hammer/swing_down", official / task)
    other = prepare_demo(official, tmp_path / "work", task, "v1")
    masks = other / "demo/masks"
    shutil.copytree(reconstructed / "demo/masks", masks)
    record_path = masks / "segment.json"
    segment = json.loads(record_path.read_text())
    segment["sources_sha256"] = sha256(other / "sources.json")
    record_path.write_text(json.dumps(segment))
    record = mesh_source_record(reconstructed)
    (other / "mesh_source.json").write_text(json.dumps(record))

    recipient = tracking_inputs(other)
    assert recipient["task"] == task
    assert recipient["mesh_source_task"] == "hammer/claw_hammer/swing_down"
    assert recipient["segmentation_sha256"] == sha256(record_path)
    assert recipient["mesh_sha256"] == tracking_inputs(reconstructed)["mesh_sha256"]

    (reconstructed / "mesh/grasp_box.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed asset"):
        tracking_inputs(other)


def test_camera_tracking_accepts_an_independent_handle_frame(reconstructed):
    from dextoolbench.track_poses import tracking_inputs

    path = reconstructed / "mesh/grasp_box.json"
    box = json.loads(path.read_text())
    del box["reference_urdf"]
    path.write_text(json.dumps(box))
    assert tracking_inputs(reconstructed)["tool_frame"] == "H"


@pytest.mark.parametrize(
    ("relative", "key", "wrong"),
    [
        ("demo/masks/segment.json", "frame", "frame_0001"),
        ("reconstruction/reconstruction.json", "segmentation_sha256", "other-mask"),
        ("reconstruction/reconstruction.json", "K_px", np.eye(3).tolist()),
        ("reconstruction/reconstruction.json", "depth_unit", "m"),
        ("reconstruction/reconstruction.json", "depth_median_m", 1.875),
        ("mesh/grasp_box.json", "mesh_sha256", "other-mesh"),
        ("mesh/grasp_box.json", "frame", "H0"),
        ("mesh/grasp_box.json", "head_center_W_m", [-0.04, 0, 0]),
        ("mesh/grasp_box.json", "reference_urdf", "mallet_hammer_decomposed.urdf"),
    ],
)
def test_registration_rejects_inconsistent_exports(reconstructed, relative, key, wrong):
    from dextoolbench.track_poses import tracking_inputs

    path = reconstructed / relative
    data = json.loads(path.read_text())
    data[key] = wrong
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=path.name):
        tracking_inputs(reconstructed)


@pytest.mark.parametrize("name", ["other_mesh", "other_texture", "shift", "mirrored"])
def test_tool_must_be_the_same_textured_rigid_reconstruction(reconstructed, name):
    from dextoolbench.prepare_sources import sha256
    from dextoolbench.track_poses import tracking_inputs

    folder = reconstructed / "mesh"
    obj = folder / "mesh_handle_frame/mesh_handle_frame.obj"
    grasp = folder / "grasp_box.json"
    box = json.loads(grasp.read_text())
    if name == "other_mesh":
        obj.write_text(obj.read_text().replace("0.06000000", "0.16000000"))
        box["mesh_sha256"] = sha256(obj)
    elif name == "other_texture":
        Image.new("RGB", (4, 4), "blue").save(obj.with_name("material_0.png"))
    elif name == "shift":
        box["T_W_H"][2][3] = 0.02
    else:
        box["T_W_H"][1][1] = -1
    grasp.write_text(json.dumps(box))
    with pytest.raises(ValueError, match="mesh|texture|rigid"):
        tracking_inputs(reconstructed)


class DepthTracker:
    """FoundationPose boundary with a known 90 degree rotation about optical +Z."""

    pose_last: np.ndarray | int | None = np.eye(4)

    def register(self, *, K, rgb, depth, ob_mask, iteration):
        return self.track_one(K=K, rgb=rgb, depth=depth * ob_mask, iteration=iteration)

    def track_one(self, *, K, rgb, depth, iteration):
        T = np.eye(4)
        T[:2, :2] = [[0, -1], [1, 0]]
        T[:3, 3] = [rgb[0, 0, 0] / 1000.0, rgb[0, 0, 2] / 1000.0, depth[0, 0]]
        return T


def test_camera_poses_are_metric_xyzw_at_original_frame_times(reconstructed):
    from dextoolbench.track_poses import track_frames

    result = track_frames(reconstructed / "demo", DepthTracker(), fps=30)
    assert result["timebase"] == {"source": "nominal_fps", "fps": 30}
    assert result["timestamps_s"] == pytest.approx([0, 1 / 30, 2 / 30])
    assert result["poses_cam"][0] == pytest.approx(
        [0.042, 0, 0.875, 0, 0, 0.707107, 0.707107]
    )
    assert result["poses_cam"][2] == pytest.approx(
        [0.042, 0.002, 0.877, 0, 0, 0.707107, 0.707107]
    )
    assert result["lost_frames"] == []
    assert "poses_robot" not in result


def test_later_registration_seeds_both_directions_without_reordering_frames(
    reconstructed,
):
    from dextoolbench.track_poses import track_frames

    class OrderedTracker(DepthTracker):
        pose_last = None

        def register(self, *, K, rgb, depth, ob_mask, iteration):
            assert rgb[0, 0, 2] == 1
            self.pose_last = 1
            return super().track_one(
                K=K, rgb=rgb, depth=depth * ob_mask, iteration=iteration
            )

        def track_one(self, *, K, rgb, depth, iteration):
            assert self.pose_last == 1
            self.pose_last = int(rgb[0, 0, 2])
            return super().track_one(K=K, rgb=rgb, depth=depth, iteration=iteration)

    result = track_frames(
        reconstructed / "demo", OrderedTracker(), fps=30, registration_frame=1
    )
    assert [pose[1] for pose in result["poses_cam"]] == pytest.approx([0, 0.001, 0.002])
    assert result["lost_frames"] == []


@pytest.mark.parametrize(
    "bad", [None, np.full((4, 4), np.nan), np.diag([-1, 1, 1, 1]), np.eye(4)]
)
def test_lost_tracking_keeps_the_frame_and_never_substitutes_a_pose(reconstructed, bad):
    from dextoolbench.track_poses import track_frames

    demo = reconstructed / "demo"
    (demo / "poses.json").write_text(json.dumps([[10, 20, 30, 0, 0, 0, 1]] * 3))

    class Lost(DepthTracker):
        def track_one(self, *, rgb, **kwargs):
            if rgb[0, 0, 2] == 1:
                return bad
            return super().track_one(rgb=rgb, **kwargs)

    result = track_frames(demo, Lost(), fps=25)
    assert result["timestamps_s"] == pytest.approx([0, 0.04, 0.08])
    assert result["poses_cam"][1] is None
    assert result["lost_frames"][0]["frame"] == 1
    assert result["lost_frames"][0]["reason"]
    assert all(p is None or p[0] != 10 for p in result["poses_cam"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("fps", [0, -1, float("inf"), float("nan")])
def test_invalid_nominal_timebase_is_rejected(reconstructed, fps):
    from dextoolbench.track_poses import track_frames

    with pytest.raises(ValueError, match="fps"):
        track_frames(reconstructed / "demo", DepthTracker(), fps=fps)


@pytest.mark.parametrize("kind", ["empty", "no_support", "uninitialized"])
def test_guessed_translation_is_not_a_valid_registration(reconstructed, kind):
    from dextoolbench.track_poses import track_frames

    demo = reconstructed / "demo"
    tracker = DepthTracker()
    if kind == "empty":
        Image.new("L", (6, 4)).save(demo / "masks/frame_0000.png")
    if kind == "no_support":
        Image.new("I;16", (6, 4)).save(demo / "depth/frame_0000.png")
    if kind == "uninitialized":
        # The upstream estimator can return a translation without a tracking state.
        tracker.pose_last = None
    result = track_frames(demo, tracker, fps=30)
    assert result["poses_cam"] == [None, None, None]
    assert result["lost_frames"][0] == {"frame": 0, "reason": "registration_failed"}
    assert result["lost_frames"][2] == {"frame": 2, "reason": "no_tracking_state"}


def test_reprojection_uses_the_first_visible_surface_and_valid_mask_depth_only(
    reconstructed,
):
    pytest.importorskip("open3d")
    from dextoolbench.pose_review import CameraView

    # The camera looks straight at the front face, 25 mm ahead of the origin.
    camera = CameraView(
        reconstructed / "mesh/mesh_handle_frame/mesh_handle_frame.obj",
        np.loadtxt(reconstructed / "demo/cam_K.txt"),
        (4, 6),
    )
    mask = np.ones((4, 6), bool)
    mask[:, 0] = False
    depth = np.full((4, 6), 0.870)
    depth[0, 1] = 0
    rendered, measurements = camera.compare([0, 0, 0.9, 0, 0, 0, 1], depth, mask)
    assert np.allclose(rendered, 0.875)
    assert measurements["overlap_pixels"] == 19
    assert measurements["iou"] == pytest.approx(5 / 6)
    assert measurements["median_abs_z_mm"] == pytest.approx(5, abs=0.001)
    assert measurements["p95_abs_z_mm"] == pytest.approx(5, abs=0.001)


@pytest.mark.parametrize(
    ("x", "z", "reason"),
    [
        (2, 0.875, "no_mask_overlap"),
        (0, 0, "insufficient_depth"),
        (0, 2, "inconsistent_depth"),
    ],
)
def test_valid_matrix_can_still_lose_the_tool(reconstructed, x, z, reason):
    pytest.importorskip("open3d")
    from dextoolbench.pose_review import CameraView

    camera = CameraView(
        reconstructed / "mesh/mesh_handle_frame/mesh_handle_frame.obj",
        np.loadtxt(reconstructed / "demo/cam_K.txt"),
        (4, 6),
    )
    _, measurements = camera.compare(
        [x, 0, 0.9, 0, 0, 0, 1], np.full((4, 6), z), np.ones((4, 6), bool)
    )
    assert measurements["loss"] == reason
    json.dumps(measurements, allow_nan=False)


def test_replay_keeps_time_and_marks_an_offscreen_prediction(reconstructed, tmp_path):
    pytest.importorskip("open3d")
    from dextoolbench.pose_review import replay

    data = {
        "timebase": {"source": "nominal_fps", "fps": 30},
        "timestamps_s": [0, 1 / 30, 2 / 30],
        "poses_cam": [[x, 0, 0.9, 0, 0, 0, 1] for x in (0, 2, 0)],
        "lost_frames": [],
    }
    out = tmp_path / "replay"
    out.mkdir()
    summary = replay(reconstructed, data, out, lift_frame=1)
    assert summary["lost_frames"] == [{"frame": 1, "reason": "no_mask_overlap"}]
    assert summary["poses_cam"][1] is None
    assert summary["poses_cam"][2] == [0, 0, 0.9, 0, 0, 0, 1]
    assert summary["timestamps_s"][1] == pytest.approx(1 / 30)
    checks = json.loads((out / "reprojection.json").read_text())
    assert checks[0]["median_abs_z_mm"] == pytest.approx(0, abs=0.001)
    assert checks[1]["loss"] == "no_mask_overlap"
    assert (out / "reprojection.mp4").stat().st_size > 0
    assert {p.name for p in out.glob("*.png")} == {
        f"frame_{i:04d}.png" for i in range(3)
    }


@pytest.mark.parametrize(
    "fault", ["link", "existing", "traversal", "missing_frame", "wrong_lift"]
)
def test_tracking_never_overwrites_inputs_or_publishes_partial_data(
    reconstructed, tmp_path, fault
):
    from dextoolbench.track_poses import run_tracking

    work = reconstructed
    target = work / "tracking/first"
    run = "first"
    lift = 1
    if fault == "existing":
        target.mkdir(parents=True)
        (target / "poses.json").write_text("existing")
    elif fault == "link":
        (work / "tracking").symlink_to(tmp_path / "official", target_is_directory=True)
    elif fault == "traversal":
        run = "../../demo"
    elif fault == "missing_frame":
        (work / "demo/depth/frame_0001.png").unlink()
    else:
        lift = 4
    with pytest.raises((ValueError, FileExistsError)):
        run_tracking(work, run=run, lift_frame=lift, fps=30, foundationpose=tmp_path)
    if fault == "existing":
        assert (target / "poses.json").read_text() == "existing"
    else:
        assert not target.exists()
    assert not list((tmp_path / "official").rglob("poses.json"))


@pytest.mark.parametrize("stream", ["masks", "depth", "rgb"])
def test_linked_original_cannot_become_a_tracking_input(reconstructed, stream):
    from dextoolbench.track_poses import tracking_inputs

    path = reconstructed / "demo" / stream / "frame_0000.png"
    elsewhere = reconstructed.parent / "outside.png"
    path.rename(elsewhere)
    path.symlink_to(elsewhere)
    with pytest.raises(ValueError, match="Linked"):
        tracking_inputs(reconstructed)


@pytest.mark.parametrize("changed", ["rgb", "depth", "same_frames"])
def test_moving_a_complete_export_to_another_demo_is_rejected(
    reconstructed, tmp_path, changed
):
    import shutil

    from dextoolbench.track_poses import tracking_inputs

    task = "hammer/claw_hammer/swing_down"
    raw = tmp_path / "official" / task
    if changed == "rgb":
        Image.new("RGB", (6, 4), "red").save(raw / "rgb/frame_0000.png")
    if changed == "depth":
        Image.new("I;16", (6, 4), 1875).save(raw / "depth/frame_0000.png")
    other = prepare_demo(tmp_path / "official", tmp_path / "work", task, "v2")
    for folder in ("demo/masks", "mesh", "reconstruction"):
        shutil.copytree(reconstructed / folder, other / folder)
    with pytest.raises(ValueError, match="sources.json"):
        tracking_inputs(other)


def test_an_unbound_segmentation_cannot_be_treated_as_verified_v1(reconstructed):
    from dextoolbench.prepare_sources import sha256
    from dextoolbench.track_poses import tracking_inputs

    masks = reconstructed / "demo/masks/segment.json"
    data = json.loads(masks.read_text())
    del data["sources_sha256"]
    masks.write_text(json.dumps(data))
    record = reconstructed / "reconstruction/reconstruction.json"
    model = json.loads(record.read_text())
    model["segmentation_sha256"] = sha256(masks)
    record.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="sources.json"):
        tracking_inputs(reconstructed)


def test_refinement_refuses_a_changed_foundationpose_track(reconstructed):
    from dextoolbench.refine_poses import refine_tracking

    prior = reconstructed
    track = prior / "tracking/fp-01"
    track.mkdir(parents=True)
    (track / "poses.json").write_text("{}")
    (track / "run.json").write_text(json.dumps({"poses_sha256": "0" * 64}))
    new = prior.with_name("refined")
    with pytest.raises(ValueError, match="poses.json"):
        refine_tracking(new, source_version=prior.name)
    assert not (new / "tracking").exists()


def test_refinement_never_reuses_the_diagnostic_version(reconstructed):
    from dextoolbench.refine_poses import refine_tracking

    with pytest.raises(ValueError, match="version"):
        refine_tracking(reconstructed, source_version=reconstructed.name)


def test_refinement_does_not_replace_a_published_replay(reconstructed):
    from dextoolbench.refine_poses import refine_tracking

    replay = reconstructed / "tracking/fp-01/reprojection.mp4"
    replay.parent.mkdir(parents=True)
    replay.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        refine_tracking(reconstructed, source_version="previous")
    assert replay.read_bytes() == b"existing"


@pytest.mark.parametrize(
    "fault",
    [
        "mask",
        "frame",
        "clock",
        "unit",
        "weights",
        "mesh",
        "registration",
        "linked",
        None,
    ],
)
def test_refined_replay_preserves_source_identity_and_all_timestamps(
    reconstructed, fault
):
    pytest.importorskip("open3d")
    from dextoolbench.prepare_sources import sha256
    from dextoolbench.refine_poses import refine_tracking
    from dextoolbench.track_poses import REVISION, WEIGHTS, tracking_inputs

    old = reconstructed
    new = old.with_name("refined")
    shutil.copytree(old, new)
    for work in (old, new):
        manifest = work / "sources.json"
        source = json.loads(manifest.read_text())
        source.update(version=work.name, output=str(work))
        manifest.write_text(json.dumps(source))
        segment = work / "demo/masks/segment.json"
        masks = json.loads(segment.read_text())
        masks["sources_sha256"] = sha256(manifest)
        for name in masks["sha256"]:
            # At 875 mm only the lower right portion is occupied by this plate.
            mask = np.zeros((4, 6), dtype=np.uint8)
            mask[2:, 2:] = 255
            if work == new and fault == "mask":
                mask[2, 2] = 0
            Image.fromarray(mask).save(segment.parent / name)
            masks["sha256"][name] = sha256(segment.parent / name)
        segment.write_text(json.dumps(masks))
        model = work / "reconstruction/reconstruction.json"
        reconstruction = json.loads(model.read_text())
        reconstruction["segmentation_sha256"] = sha256(segment)
        model.write_text(json.dumps(reconstruction))
    original = old / "tracking/fp-01/poses.json"
    original.parent.mkdir(parents=True)
    camera = {
        "poses_cam": [[0.036, 0.025, 0.900, 0, 0, 0, 1]] * 3,
        "inputs": tracking_inputs(old),
        "position_unit": "m",
        "quaternion_order": "xyzw",
        "transform": "T_C_H",
        "lost_frames": [],
        "lift_frame": 1,
        "timestamps_s": [0, 1 / 30, 2 / 30],
        "timebase": {"source": "nominal_fps", "fps": 30},
        "foundationpose": {"commit": REVISION, "weights_sha256": WEIGHTS},
    }
    if fault == "registration":
        camera["registration_frame"] = 1
        camera["registration_mask_sha256"] = "0" * 64
    elif fault == "frame":
        camera["poses_cam"].pop()
    elif fault == "clock":
        camera["timestamps_s"][2] = 10.0
    elif fault == "weights":
        camera["foundationpose"]["weights_sha256"] = {}
    elif fault == "mesh":
        # Alternate, valid mesh encoding with a new hash but identical dimensions.
        obj = new / "mesh/mesh_handle_frame/mesh_handle_frame.obj"
        obj.write_text(obj.read_text() + "\n# alternate visual export\n")
        grasp = new / "mesh/grasp_box.json"
        box = json.loads(grasp.read_text())
        box["mesh_sha256"] = sha256(obj)
        grasp.write_text(json.dumps(box))
    elif fault == "unit":
        camera["position_unit"] = "mm"
    original.write_text(json.dumps(camera))
    before = sha256(original)
    original.with_name("run.json").write_text(json.dumps({"poses_sha256": before}))

    if fault == "linked":
        relocated = original.with_name("other")
        original.rename(relocated)
        original.symlink_to(relocated)
    if fault:
        with pytest.raises(ValueError, match=fault):
            refine_tracking(new, source_version=old.name)
        assert not (new / "tracking").exists()
        return

    output = refine_tracking(new, source_version=old.name)
    assert output == new / "tracking/fp-01"
    refined = json.loads((output / "poses.json").read_text())
    assert refined["inputs"] == tracking_inputs(new)
    assert refined["refinement"]["source_poses_sha256"] == before == sha256(original)
    assert refined["timestamps_s"] == camera["timestamps_s"]
    replay = json.loads((output / "reprojection.json").read_text())
    assert [r["frame"] for r in replay if not r["loss"]] == [0, 1, 2]
    run = json.loads((output / "run.json").read_text())
    assert run["replay_sha256"]["reprojection.mp4"] == sha256(
        output / "reprojection.mp4"
    )
