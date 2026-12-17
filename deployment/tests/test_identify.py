"""Known-answer traces for the offline M6S / Wuji comparison. No device access."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def artifact(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@unittest.skipUnless(os.environ.get("M6S_USD"), "Set M6S_USD to the validated #13 assembly")
class Identification(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "report.json"
        usd = Path(os.environ["M6S_USD"]).resolve()
        self.inputs = {"usd": artifact(usd), "model": artifact(usd.with_name("model.json"))}
        self.ids = {"batch_id": "diagnostic", "run_id": "pulse", "clock": "elapsed", "diagnostic_only": True}
        self.plan = dict(self.ids, sync_error_ns=0, lags_ns=[0, 10_000_000, 20_000_000], inputs=self.inputs)
        self.plan.update(rationale="known delay", retraining="review")
        self.put(
            "batch",
            {
                "batch_id": "diagnostic",
                "tool_id": "fixture",
                "task_ids": ["pulse"],
                "checkpoint": None,
                "site_signoff": None,
                "diagnostic_only": True,
            },
        )
        names = json.loads(Path(".scratch/simtoolreal-reproduction/evidence/11-runtime.json").read_text())[
            "joints"
        ]
        self.traces = {}
        for role in ("reference", "before", "after"):
            trace = self.traces[role] = dict(self.ids)
            if role != "reference":
                self.put(
                    role + "_config",
                    {
                        "model": {"assembly": "13"},
                        "domain_randomization": {"action_delay_max": 3 if role == "before" else 2},
                    },
                )
                trace["config_sha256"] = self.inputs[role + "_config"]["sha256"]
            trace["contact"] = {
                "sample_ns": [5_000_000, 15_000_000, 35_000_000, 55_000_000],
                "active": [False, True, True, False],
                "normal_n": [0, 3, 4, 0],
            }
            for group, joints in (("arm", names[:7]), ("hand", names[7:])):
                axis = joints[0]
                deg = role == "reference" and group == "arm"
                value = 18 if deg else math.pi / 10 if group == "arm" else -0.2
                columns = joints[::-1] if role == "reference" else joints

                def rows(values, axis=axis, columns=columns):
                    return [[x if name == axis else 0 for name in columns] for x in values]

                trace[group] = {
                    "names": columns,
                    "unit": "deg" if deg else "rad",
                    "request_ns": [0, 20_000_000, 40_000_000],
                    "sent_ns": [2_000_000, 22_000_000, 42_000_000],
                    "target": rows([0, value, 0]),
                    "sample_ns": [(3 + i * 10) * 1_000_000 for i in range(7)],
                    "position": rows([0, 0, 0, value, value, 0, 0]),
                    "velocity": rows([0, 0, 0, value * 10, 0, -value * 10, 0]),
                }

    def put(self, key, data):
        path = self.root / (key + ".json")
        path.write_text(json.dumps(data))
        self.inputs[key] = artifact(path)

    def compare(self, ok=True):
        for key, trace in self.traces.items():
            self.put(key, trace)
        path = self.root / "plan.json"
        path.write_text(json.dumps(self.plan))
        args = [sys.executable, "-m", "deployment.identify", str(path), "--output", str(self.out)]
        result = subprocess.run(args, check=False, text=True, capture_output=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(self.out.read_text())
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.out.exists())
        return result.stderr

    def test_identification_does_not_insert_reports_in_a_recording_package(self):
        recording = self.root / "C/raw/hammer/set"
        recording.mkdir(parents=True)
        alias = self.root / "alias"
        alias.symlink_to(recording)
        self.out = alias / "report.json"
        self.assertIn("protected", self.compare(ok=False))
        self.assertEqual(list(recording.iterdir()), [])

    def test_off_grid_feedback_uses_last_dispatched_target_and_named_native_units(self):
        reference = self.compare()["reference"]
        arm = reference["arm"]["joints"]["Joint1_L"]
        self.assertAlmostEqual(arm["tracking_rmse_rad"], math.pi / 10 * math.sqrt(2 / 7))
        self.assertAlmostEqual(arm["peak_speed_rad_s"], math.pi)
        self.assertEqual(reference["arm"]["request_to_send_ms"]["p95"], 2)
        self.assertEqual(reference["hand"]["joints"]["l_thumb_cmc_flex"]["peak_speed_rad_s"], 2)
        self.assertEqual(reference["arm"]["joints"]["Joint7_L"]["tracking_rmse_rad"], 0)

    def test_response_lag_is_distinct_from_dispatch_delay_and_unknown_at_rest(self):
        hand = self.traces["reference"]["hand"]
        hand["position"] = [hand["position"][0]] + hand["position"][:-1]
        reference = self.compare()["reference"]
        self.assertEqual(reference["arm"]["joints"]["Joint1_L"]["response_lag_ms"], 10)
        self.assertEqual(reference["hand"]["joints"]["l_thumb_cmc_flex"]["response_lag_ms"], 20)
        self.assertIsNone(reference["arm"]["joints"]["Joint2_L"]["response_lag_ms"])

    def test_residuals_compare_replays_at_same_feedback_times_without_lag_compensation(self):
        arm = self.traces["before"]["arm"]
        arm["position"] = arm["position"][1:] + [arm["position"][0]]
        arm["velocity"] = [[0] * 7 for _ in range(7)]
        # The final replay has an extra observation half way through a transition.
        after = self.traces["after"]["arm"]
        after["sample_ns"].insert(3, 28_000_000)
        after["position"].insert(3, [math.pi / 20] + [0] * 6)
        after["velocity"].insert(3, [math.pi / 2] + [0] * 6)
        report = self.compare()
        before = report["before"]["arm"]["joints"]["Joint1_L"]["residual"]
        self.assertAlmostEqual(before["position_rmse_rad"], math.pi / 10 * math.sqrt(2 / 7))
        self.assertAlmostEqual(before["velocity_rmse_rad_s"], math.pi * math.sqrt(2 / 7))
        self.assertEqual(before["response_lag_delta_ms"], -10)
        self.assertEqual(report["after"]["arm"]["joints"]["Joint1_L"]["residual"]["position_rmse_rad"], 0)

    def test_unmatched_joint_streams_do_not_publish_a_comparison(self):
        trace = self.traces["after"]
        arm = trace["arm"]
        for field, value in (
            ("names", arm["names"] + ["Joint1_L"]),
            ("unit", "rpm"),
            ("sent_ns", [2_000_000, 21_000_000, 42_000_000]),
            ("request_ns", [0, 29_000_000, 40_000_000]),
            ("sample_ns", [0, 1, 2, 3, 3, 4, 70_000_000]),
            ("sample_ns", [0, 1, 2, 3, 4, 5, 50_000_000]),
            ("position", arm["position"][:-1]),
            ("target", [[0] * 7] * 3),
            ("velocity", [[float("nan")] * 7] * 7),
        ):
            with self.subTest(field=field, value=value):
                trace["arm"] = dict(arm, **{field: value})
                self.compare(ok=False)

    def test_tool_contact_compares_observed_onset_duration_and_force_without_assuming_a_threshold(self):
        before = self.traces["before"]["contact"]
        before.update(active=[False, False, True, False], normal_n=[0, 0, 8, 0])
        report = self.compare()
        self.assertEqual(report["reference"]["contact"]["duration_ms"], 40)
        self.assertEqual(report["before"]["contact"]["residual"]["onset_delta_ms"], 20)
        self.assertEqual(report["before"]["contact"]["residual"]["duration_delta_ms"], -20)
        self.assertEqual(report["before"]["contact"]["residual"]["normal_rmse_n"], 2.5)
        self.assertEqual(report["after"]["contact"]["residual"]["normal_rmse_n"], 0)

    def add_camera(self):
        for role, trace in self.traces.items():
            xyz = 0.106 if role == "before" else 0.103
            rows = []
            for i, x in enumerate((0, 0.004, None, xyz)):
                stamp = i * 40_000_000
                rows.append(
                    {
                        "frame": i,
                        "rgb_stamp_ns": stamp,
                        "depth_stamp_ns": stamp,
                        "release_ns": stamp,
                        "started_ns": stamp,
                        "ready_ns": stamp + (15 if role == "before" else 10) * 1_000_000,
                        "loss": "occluded" if x is None else None,
                        "pose": None if x is None else [x, 0, 0, 0, 0, 0, -1],
                    }
                )
            trace["vision"] = {
                "meta": {"frames": 4, "manifest_sha256": "a" * 64, "schedule": "capture"},
                "rows": rows,
            }
        self.traces["reference"]["vision"]["truth"] = {
            "manifest_sha256": "a" * 64,
            "description": "known displacements",
            "static_rgb_stamp_ns": [0, 40_000_000],
            "origin_rgb_stamp_ns": 0,
            "motion": [{"rgb_stamp_ns": 120_000_000, "delta_xyz_m": [0.1, 0, 0], "delta_xyzw": [0, 0, 0, 1]}],
        }

    def test_vision_separates_frame_loss_latency_and_motion_error_from_static_jitter(self):
        self.add_camera()
        report = self.compare()
        reference = report["reference"]["vision"]
        self.assertEqual(reference["jitter"]["position_mm"]["rms"], 2)
        self.assertAlmostEqual(reference["motion"]["position_mm"]["rms"], 3)
        self.assertEqual(reference["losses"], {"occluded": 1})
        self.assertEqual(report["before"]["vision"]["residual"]["latency_p95_ms"], 5)
        self.assertAlmostEqual(report["before"]["vision"]["residual"]["motion_position_rms_mm"], 3)
        self.assertAlmostEqual(report["after"]["vision"]["residual"]["motion_position_rms_mm"], 0)

    def test_diagnostic_retains_batch_and_parameter_changes_without_updating_originals(self):
        self.plan["retraining"] = "requested"
        report = self.compare()
        self.assertTrue(report["diagnostic_only"])
        self.assertEqual(
            (report["batch_id"], report["run_id"], report["tool_id"]), ("diagnostic", "pulse", "fixture")
        )
        self.assertEqual(report["batch_sha256"], self.inputs["batch"]["sha256"])
        self.assertEqual(
            report["changes"], {"domain_randomization.action_delay_max": {"before": 3, "after": 2}}
        )
        self.assertTrue({18, 20, 21, 23}.issubset(report["repeat_if_retrained"]))
        self.assertIsNone(report["checkpoint"])
        for value in self.inputs.values():
            self.assertEqual(value, artifact(Path(value["path"])))

    def test_wrong_batch_run_clock_or_replay_config_cannot_be_compared(self):
        trace = self.traces["before"]
        for key, value in (
            ("batch_id", "other"),
            ("run_id", "other"),
            ("clock", "host-readback"),
            ("diagnostic_only", False),
            ("config_sha256", "0" * 64),
        ):
            with self.subTest(key=key):
                self.traces["before"] = dict(trace, **{key: value})
                self.compare(ok=False)
        self.traces["before"] = trace
        Path(self.inputs["after_config"]["path"]).write_text('{"model":{},"domain_randomization":{}}')
        self.assertIn("sha256", self.compare(ok=False))

    def test_invalid_clock_uncertainty_or_lag_search_is_rejected(self):
        for key, value in (("sync_error_ns", -1), ("lags_ns", [1, 2]), ("lags_ns", [0, 100_000_000])):
            with self.subTest(key=key, value=value):
                old = self.plan[key]
                self.plan[key] = value
                self.compare(ok=False)
                self.plan[key] = old

    def test_unsigned_batch_has_no_site_analysis_or_control_authority(self):
        self.plan["diagnostic_only"] = False
        for trace in self.traces.values():
            trace["diagnostic_only"] = False
        self.put(
            "batch",
            {
                "batch_id": "diagnostic",
                "tool_id": "fixture",
                "task_ids": ["pulse"],
                "checkpoint": None,
                "site_signoff": None,
            },
        )
        self.assertIn("site_signoff", self.compare(ok=False))

    def test_sample_at_end_of_physics_step_precedes_next_command_when_declared(self):
        self.plan["feedback_before_send"] = True
        for trace in self.traces.values():
            arm = trace["arm"]
            arm["sample_ns"] = [(12 + 10 * i) * 1_000_000 for i in range(7)]
            arm["position"] = [arm["target"][i] for i in (0, 0, 1, 1, 2, 2, 2)]
        report = self.compare()
        group = report["reference"]["arm"]
        self.assertEqual(group["send_hz"], 50)
        self.assertEqual(group["feedback_hz"], 100)
        self.assertEqual(group["joints"]["Joint1_L"]["tracking_max_rad"], 0)
        self.assertEqual(group["joints"]["Joint1_L"]["response_lag_ms"], 0)

    def test_input_manifest_rejects_stale_raw_replay_even_if_the_export_did_not_change(self):
        self.put("raw_replay", {"version": 1})
        Path(self.inputs["raw_replay"]["path"]).write_text('{"version":2}')
        self.assertIn("raw_replay sha256", self.compare(ok=False))

    def test_response_search_reports_boundary_and_missing_force_measurement(self):
        self.plan["lags_ns"] = [0, 10_000_000]
        self.traces["reference"]["contact"]["normal_n"] = None
        report = self.compare()
        self.assertTrue(report["reference"]["arm"]["joints"]["Joint1_L"]["lag_at_upper_limit"])
        self.assertIsNone(report["reference"]["arm"]["joints"]["Joint2_L"]["lag_at_upper_limit"])
        self.assertIsNone(report["after"]["contact"]["residual"]["normal_rmse_n"])

    def test_declared_free_motion_window_limits_lag_fit_but_preserves_full_tracking_error(self):
        self.plan["lag_window_ns"] = [20_000_000, 44_000_000]
        arm = self.compare()["reference"]["arm"]
        self.assertEqual(arm["lag_samples"], 3)
        self.assertEqual(arm["comparison_samples"], 7)
        self.assertEqual(arm["joints"]["Joint1_L"]["response_lag_ms"], 10)
        self.assertAlmostEqual(
            arm["joints"]["Joint1_L"]["tracking_rmse_rad"], math.pi / 10 * math.sqrt(2 / 7)
        )

    def test_motion_span_and_time_support_are_reported_for_interpreting_lags(self):
        arm = self.compare()["reference"]["arm"]
        self.assertAlmostEqual(arm["joints"]["Joint1_L"]["target_span_rad"], math.pi / 10)
        self.assertEqual(arm["joints"]["Joint7_L"]["target_span_rad"], 0)
        self.assertEqual(arm["lag_interval_ns"], [23_000_000, 63_000_000])

    def test_identification_rejects_invalid_open_items_before_requesting_authorization(self):
        self.plan["diagnostic_only"] = False
        for trace in self.traces.values():
            trace["diagnostic_only"] = False
        template = Path(".scratch/simtoolreal-reproduction/evidence/27-batch-index.json")
        batch = {key: "TEST-ONLY" for key in json.loads(template.read_text())}
        for items in ([" "], [1], None):
            with self.subTest(items=items):
                batch.update(batch_id="diagnostic", task_ids=["pulse"], open_items=items)
                self.put("batch", batch)
                self.assertIn("open_items", self.compare(ok=False))

    def test_index_only_cannot_substitute_for_a_bound_data_use_record_and_camera_trace(self):
        # Negative fixture only. No site result is written.
        self.plan["diagnostic_only"] = False
        for trace in self.traces.values():
            trace["diagnostic_only"] = False
        template = Path(".scratch/simtoolreal-reproduction/evidence/27-batch-index.json")
        batch = {key: "TEST-ONLY" for key in json.loads(template.read_text())}
        batch.update(batch_id="diagnostic", task_ids=["pulse"], open_items=[])
        scope = {
            "batch_id": "diagnostic",
            "run_id": "pulse",
            "site_signoff": "TEST-ONLY",
            "permitted_use": "offline_identification",
        }
        for key in ("command_feedback_log", "contact_log", "vision_log"):
            self.put(key, ["TEST-ONLY"])
            batch[key] = key + ".json"
            scope[key + "_sha256"] = self.inputs[key]["sha256"]
        self.put("batch", batch)
        self.assertIn("analysis_scope", self.compare(ok=False))
        scope["batch_sha256"] = self.inputs["batch"]["sha256"]
        self.put("analysis_scope", dict(scope, reference_sha256="0" * 64))
        self.assertIn("data-use record", self.compare(ok=False))
        self.put("analysis_scope", dict(scope, reference_sha256=self.inputs["reference"]["sha256"]))
        self.assertIn("vision", self.compare(ok=False))

    def test_motion_residual_uses_only_capture_times_valid_in_all_versions(self):
        self.add_camera()
        truth = self.traces["reference"]["vision"]["truth"]
        truth["motion"].insert(
            0, {"rgb_stamp_ns": 80_000_000, "delta_xyz_m": [0, 0, 0], "delta_xyzw": [0, 0, 0, 1]}
        )
        self.traces["before"]["vision"]["rows"][2].update(loss=None, pose=[1, 0, 0, 0, 0, 0, 1])
        before = self.compare()["before"]["vision"]
        self.assertEqual(before["motion"]["valid"], 2)
        self.assertAlmostEqual(before["residual"]["motion_position_rms_mm"], 3)

    def test_invalid_retraining_decision_cannot_look_like_a_deployment_approval(self):
        self.plan["retraining"] = "deployment-approved"
        self.assertIn("retraining", self.compare(ok=False))
