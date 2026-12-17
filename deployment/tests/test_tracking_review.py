"""Analytic replay measurements. Distances are not derived from an estimated trajectory."""

import unittest
from math import sqrt


class TrackingMeasurements(unittest.TestCase):
    def setUp(self):
        self.meta = {"frames": 4, "manifest_sha256": "abc"}
        self.rows = [
            {
                "frame": i,
                "rgb_stamp_ns": i * 40_000_000,
                "depth_stamp_ns": i * 40_000_000,
                "release_ns": i * 40_000_000,
                "started_ns": i * 40_000_000 + 2_000_000,
                "ready_ns": i * 40_000_000 + 10_000_000,
                "pose": pose,
                "loss": "occluded" if pose is None else None,
            }
            for i, pose in enumerate(
                (
                    [0, 0, 0.5, 0, 0, 0, 1],
                    [0, 0, 0.504, 0, 0, 0, -1],
                    None,
                    [0.103, 0.004, 0.5, 0, 0, sqrt(0.5), sqrt(0.5)],
                )
            )
        ]

    def test_invalid_message_counts_against_actual_update_rate(self):
        from deployment.tracking_review import measure

        result = measure(self.meta, self.rows)
        self.assertEqual(result["source_hz"], 25)
        self.assertAlmostEqual(result["valid_hz"], 16.66666666666667)
        self.assertFalse(result["meets_30_hz"])
        self.assertEqual(result["processing_ms"]["p95"], 8)
        self.assertEqual(result["latency_ms"]["p50"], 10)
        self.assertIsNone(result["motion"])

    def test_static_jitter_and_relative_motion_use_only_valid_pairs(self):
        from deployment.tracking_review import measure

        reference = {
            "manifest_sha256": "abc",
            "description": "calibrated translation rail",
            "static_rgb_stamp_ns": [0, 40_000_000],
            "origin_rgb_stamp_ns": 0,
            "motion": [
                {
                    "rgb_stamp_ns": t,
                    "delta_xyz_m": [0.1, 0, 0],
                    "delta_xyzw": [0, 0, 0, 1],
                }
                for t in (80_000_000, 120_000_000)
            ],
        }
        result = measure(self.meta, self.rows, reference)
        self.assertAlmostEqual(result["jitter"]["position_mm"]["rms"], 2)
        self.assertAlmostEqual(result["jitter"]["angle_deg"]["rms"], 0)
        self.assertEqual(result["motion"]["valid"], 1)
        self.assertAlmostEqual(result["motion"]["position_mm"]["rms"], 5)
        self.assertAlmostEqual(result["motion"]["angle_deg"]["rms"], 90)

    def test_reject_unrelated_reference_and_corrupt_or_truncated_stream(self):
        from deployment.tracking_review import measure

        for rows, reference in [
            (self.rows, {"manifest_sha256": "different"}),
            (self.rows[:-1], None),
            (self.rows[:2] + [self.rows[1], self.rows[3]], None),
            ([dict(self.rows[0], loss="occluded")] + self.rows[1:], None),
            ([dict(self.rows[0], ready_ns=-1)] + self.rows[1:], None),
            ([dict(self.rows[0], pose=[0] * 7)] + self.rows[1:], None),
        ]:
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                measure(self.meta, rows, reference)

    def test_unpaced_capacity_is_separate_from_delivered_frequency(self):
        from deployment.tracking_review import measure

        rows = [
            dict(
                r,
                release_ns=i * 10_000_000,
                started_ns=i * 10_000_000,
                ready_ns=(i + 1) * 10_000_000,
            )
            for i, r in enumerate(self.rows)
        ]
        result = measure(dict(self.meta, schedule="unpaced"), rows)
        self.assertEqual(result["throughput_hz"], 100)
        self.assertIsNone(result["latency_ms"])
        self.assertIsNone(result["meets_30_hz"])

    def test_ros_delivery_uses_inference_completion_and_never_refreshes_capture_stamp(
        self,
    ):
        from deployment.tracking_review import make_replay

        meta = dict(
            self.meta,
            goals=[[0, 0, 1, 0, 0, 0, 1]],
            box_size_m=[0.1, 0.02, 0.03],
            calibration={"T_W_R": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
        )
        rows = self.rows + [
            dict(
                self.rows[-1],
                frame=4,
                rgb_stamp_ns=160_000_000,
                depth_stamp_ns=160_000_000,
                pose=None,
                loss="superseded",
                release_ns=160_000_000,
                started_ns=160_000_000,
                ready_ns=160_000_000,
            ),
        ]
        result = make_replay(dict(meta, frames=5), rows, feedback={"name": ["joint"]})
        sent = [s for s in result["samples"] if "tracking" in s]
        self.assertEqual([s["at_ms"] for s in sent], [10, 50, 90, 130])
        self.assertEqual(
            [s["tracking"]["source_offset_ns"] for s in sent],
            [0, 40_000_000, 80_000_000, 120_000_000],
        )
        self.assertIsNone(sent[2]["tracking"]["pose"])
        self.assertTrue(any("feedback" in s and 90 < s["at_ms"] < 130 for s in result["samples"]))

    def test_paired_diagnostic_keeps_delayed_feedback_on_its_capture_stamp(self):
        from deployment.tracking_review import make_replay

        meta = dict(
            self.meta,
            goals=[[0, 0, 1, 0, 0, 0, 1]],
            box_size_m=[0.1, 0.02, 0.03],
            calibration={"T_W_R": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
        )
        result = make_replay(meta, self.rows, feedback={"name": ["joint"]}, paired=True)
        self.assertEqual(len(result["samples"]), 4)
        self.assertEqual(result["samples"][2]["feedback"]["offset_ms"], -10)

    def test_reference_requires_distinct_matched_timestamps_and_finite_task_motion(
        self,
    ):
        from deployment.tracking_review import measure

        ref = {
            "manifest_sha256": "abc",
            "description": "calibrated translation rail",
            "static_rgb_stamp_ns": [0, 40_000_000],
            "origin_rgb_stamp_ns": 0,
            "motion": [],
        }
        for patch in [
            {"static_rgb_stamp_ns": [0, 0]},
            {"static_rgb_stamp_ns": [0, 10_000_000]},
            {
                "motion": [
                    {
                        "rgb_stamp_ns": 120_000_000,
                        "delta_xyz_m": [1.0],
                        "delta_xyzw": [0, 0, 0, 1],
                    }
                ]
            },
            {
                "motion": [
                    {
                        "rgb_stamp_ns": 120_000_000,
                        "delta_xyz_m": [0, 0, 0],
                        "delta_xyzw": [0, 0, 0, 2],
                    }
                ]
            },
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                measure(self.meta, self.rows, dict(ref, **patch))
