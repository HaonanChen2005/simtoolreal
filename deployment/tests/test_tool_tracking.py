"""Check RGB-D input against an independent, flat-fronted cuboid."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np


class BoxEstimator:
    """External FoundationPose boundary. The front of the box is one metre away."""

    pose_last = None

    def register(self, *, K, rgb, depth, ob_mask, iteration):
        self.pose_last = np.eye(4)
        self.pose_last[2, 3] = 1.05
        return self.pose_last

    def track_one(self, *, K, rgb, depth, iteration):
        return self.pose_last


@unittest.skipUnless(importlib.util.find_spec("open3d"), "use the FoundationPose Python environment")
class ToolTracking(unittest.TestCase):
    def setUp(self):
        import trimesh

        from deployment.tool_tracking import ToolTracker

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        mesh = Path(directory.name) / "box.obj"
        trimesh.creation.box(extents=[0.2, 0.1, 0.1]).export(mesh)
        self.model = BoxEstimator()
        self.tracker = ToolTracker(
            self.model,
            mesh,
            K=[[100, 0, 32], [0, 100, 32], [0, 0, 1]],
            size_wh=[64, 64],
            T_R_C=[[1, 0, 0, 0.1], [0, -1, 0, 0.2], [0, 0, -1, 2], [0, 0, 0, 1]],
            T_W_R=[[0, -1, 0, -0.1], [1, 0, 0, 0.3], [0, 0, 1, 0.4], [0, 0, 0, 1]],
            max_pair_skew_ns=5,
        )
        self.mask = np.zeros((64, 64), dtype=bool)
        self.mask[27:38, 22:43] = True
        self.frame = {
            "rgb": np.zeros((64, 64, 3), np.uint8),
            "depth_m": np.ones((64, 64)),
            "mask": self.mask,
        }

    def test_world_pose_preserves_precise_capture_times_and_metre_scale(self):
        stamp = 1780000000000000001
        row = self.tracker.observe(stamp, stamp + 5, **self.frame)
        self.assertEqual((row["rgb_stamp_ns"], row["depth_stamp_ns"]), (stamp, stamp + 5))
        self.assertIsNone(row["loss"])
        np.testing.assert_allclose(row["pose"][:3], [-0.3, 0.4, 1.35])
        axis = np.sqrt(0.5)
        self.assertAlmostEqual(abs(np.dot(row["pose"][3:], [axis, axis, 0, 0])), 1)

    def test_severe_occlusion_suppresses_pose_and_next_visible_frame_needs_registration(
        self,
    ):
        small = self.mask.copy()
        small[:, 26:] = False
        rows = [
            self.tracker.observe(i, i, **dict(self.frame, mask=mask))
            for i, mask in enumerate((self.mask, self.mask, small, self.mask))
        ]
        self.assertEqual(rows[2]["loss"], "occluded")
        self.assertIsNone(rows[2]["pose"])
        self.assertEqual([r["method"] for r in rows], ["register", "track", "track", "register"])
        self.assertEqual(rows[0]["pose"], rows[-1]["pose"])

    def test_loss_of_mask_or_depth_cannot_seed_or_continue_tracking(self):
        for i, (patch, reason) in enumerate(
            [
                ({"mask": np.zeros_like(self.mask)}, "no_visible_mask"),
                ({"mask": None}, "invalid_rgbd"),
                ({"depth_m": np.full_like(self.mask, 1000, dtype=np.uint16)}, "invalid_rgbd"),
                ({"depth_m": np.zeros(self.mask.shape)}, "insufficient_depth"),
                ({"depth_m": np.full(self.mask.shape, 0.9)}, "inconsistent_depth"),
                ({"depth_m": np.ones((12, 24))}, "invalid_rgbd"),
            ]
        ):
            with self.subTest(reason=reason):
                row = self.tracker.observe(i, i, **dict(self.frame, **patch))
                self.assertEqual((row["loss"], row["pose"]), (reason, None))

    def test_mismatched_or_reordered_pairs_do_not_continue_an_old_track(self):
        cases = [(10, 10), (20, 26), (10, 10), (15, 10), (30, 30)]
        rows = [self.tracker.observe(rgb, z, **self.frame) for rgb, z in cases]
        self.assertEqual(
            [r["loss"] for r in rows],
            [None, "pair_skew", "out_of_order", "out_of_order", None],
        )
        self.assertEqual(rows[-1]["method"], "register")

    def test_invalid_foundationpose_transform_loses_tracking(self):
        self.tracker.observe(0, 0, **self.frame)
        # FoundationPose may return a finite but invalid camera pose.
        self.model.pose_last[2, 3] = -1
        bad = self.tracker.observe(1, 1, **self.frame)
        self.assertEqual((bad["loss"], bad["pose"]), ("invalid_camera_pose", None))
        self.assertEqual(self.tracker.observe(2, 2, **self.frame)["method"], "register")


@unittest.skipUnless(os.getenv("SIMTOOLREAL_C_DIAGNOSTIC"), "set the issue 25 diagnostic recording path")
class LocalSource(unittest.TestCase):
    def test_sealed_synthetic_frames_retain_recorded_cadence_and_complete_mesh(self):
        from deployment.tool_tracking import TrackingSource

        source = TrackingSource(Path(os.environ["SIMTOOLREAL_C_DIAGNOSTIC"]), "diag-v3")
        self.assertTrue(source.metadata["diagnostic_only"])
        self.assertEqual(source.metadata["task"], "hammer/mallet_hammer/swing_down")
        self.assertEqual(source.metadata["timebase"]["clock"], "synthetic")
        self.assertEqual(source.mesh.name, "mesh_handle_frame.obj")
        self.assertEqual(len(source.timestamps), 24)
        self.assertEqual(source.timestamps[17], (963_000_000, 963_000_000))
        rgb, depth, mask = source.frame(0)
        self.assertEqual(
            (rgb.shape, depth.shape, mask.shape),
            ((480, 640, 3), (480, 640), (480, 640)),
        )
        self.assertEqual(depth[240, 242], 0.959)
        self.assertTrue(mask[240, 242])

    @unittest.skipUnless(os.getenv("TRACKING_TRACE"), "run the GPU diagnostic with an unused trace path")
    def test_timed_foundationpose_stream_uses_every_capture_interval(self):
        import json

        from deployment.tool_tracking import track_recording

        trace = Path(os.environ["TRACKING_TRACE"])
        track_recording(
            Path(os.environ["SIMTOOLREAL_C_DIAGNOSTIC"]),
            "diag-v3",
            trace,
            foundationpose=Path(os.environ["SIMTOOLREAL_TRACKER"]) / "FoundationPose",
        )
        meta, *rows = map(json.loads, trace.read_text().splitlines())
        self.assertTrue(meta["diagnostic_only"])
        self.assertGreater(meta["bootstrap_ns"], 0)
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(r["loss"] is None and r["pose"] for r in rows))
        self.assertEqual(rows[-1]["release_ns"] - rows[0]["release_ns"], 1_311_000_000)
        self.assertTrue(all(r["ready_ns"] >= r["started_ns"] >= r["release_ns"] for r in rows))
        self.assertAlmostEqual(rows[15]["pose"][2] - rows[0]["pose"][2], 0.158, delta=0.02)

    @unittest.skipUnless(
        os.getenv("FAULT_TRACE"),
        "run the 30 Hz fault diagnostic with an unused trace path",
    )
    def test_loss_and_reacquisition_with_occluded_pixels_then_missing_depth(self):
        import json

        from deployment.tool_tracking import track_recording

        trace = Path(os.environ["FAULT_TRACE"])
        track_recording(
            Path(os.environ["SIMTOOLREAL_C_DIAGNOSTIC"]),
            "diag-v3",
            trace,
            foundationpose=Path(os.environ["SIMTOOLREAL_TRACKER"]) / "FoundationPose",
            diagnostic_30hz=True,
            occlude_frame=10,
            lose_depth_frame=11,
        )
        meta, *rows = map(json.loads, trace.read_text().splitlines())
        self.assertEqual(meta["schedule"], "synthetic_30hz")
        self.assertEqual(len(rows), 144)
        self.assertEqual(rows[120]["rgb_stamp_ns"], 4_000_000_000)
        self.assertEqual(rows[121]["source_rgb_stamp_ns"], 49_000_000)
        self.assertEqual(rows[10]["loss"], "occluded")
        self.assertEqual(rows[11]["loss"], "insufficient_depth")
        self.assertIsNone(rows[10]["pose"])
        self.assertIsNone(rows[11]["pose"])
        self.assertEqual(rows[12]["method"], "register")
        self.assertIsNotNone(rows[12]["pose"])
        self.assertIsNotNone(rows[-1]["pose"])
        # A multi-second registration must not keep the rest of the replay stale.
        self.assertLess(rows[-1]["ready_ns"] - rows[-1]["release_ns"], 100_000_000)
        self.assertIn("superseded", {r["loss"] for r in rows})
