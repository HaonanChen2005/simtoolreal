"""Offline checks on the archived first two real checkpoint campaigns."""

import csv
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("20-reach.py")
ROOT = Path.home() / "Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns"
HISTORY = [ROOT / f"e{epoch:06d}/campaign.json" for epoch in (10, 16)]


class ReachEvidence(unittest.TestCase):
    def test_last_action_reaches_goal_before_reset(self):
        # The tool translates 30 mm after the sole action. No action follows the hit.
        replay = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["scored_frames"]
        goal = [0, 0, 0.62, 0, 0, 0, 1]
        first = {
            "trial": 1,
            "step": 0,
            "goal_index": 1,
            "action_goal_index": 1,
            "object_pose": [0.03, 0, 0.62, 0, 0, 0, 1],
            "distance_m": 0.03,
            "q_rad": [0] * 27,
        }
        last = {
            "trial": 1,
            "step": 1,
            "goal_index": 1,
            "goal_pose": goal,
            "object_pose": goal,
            "distance_m": 0,
            "q_rad": [0.1] * 27,
        }
        row = {"policy_steps": 1, "goals_reached": 1, "terminal_frame": last}
        frames, error = replay([first], row, [goal])
        self.assertEqual([x["step"] for x in frames], [0, 1])
        self.assertAlmostEqual(error, 0)
        self.assertEqual(frames[-1]["q_rad"], [0.1] * 27)

    def test_reset_goal_or_wrong_joint_count_cannot_replace_terminal_state(self):
        replay = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["scored_frames"]
        goal = [0, 0, 0.62, 0, 0, 0, 1]
        first = {
            "trial": 1,
            "step": 0,
            "goal_index": 1,
            "action_goal_index": 1,
            "object_pose": [0.03, 0, 0.62, 0, 0, 0, 1],
            "distance_m": 0.03,
            "q_rad": [0] * 27,
        }
        last = {
            "trial": 1,
            "step": 1,
            "goal_index": 1,
            "goal_pose": goal,
            "object_pose": goal,
            "distance_m": 0,
            "q_rad": [0.1] * 27,
        }
        for bad in (
            {"goal_pose": first["object_pose"]},
            {"q_rad": [0] * 26},
            {"step": 0},
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                replay(
                    [first],
                    {
                        "policy_steps": 1,
                        "goals_reached": 1,
                        "terminal_frame": last | bad,
                    },
                    [goal],
                )

    def test_unequal_replay_lengths_and_antipodal_quaternions(self):
        compare = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["compare_poses"]
        pose = [0, 0, 0.61, 0, 0, 0, 1]
        moved = [0, 0.04, 0.61, 0, 0, 0, -1]
        result = compare([pose, pose, pose], [pose, moved])
        self.assertEqual(result["paired_states"], 2)
        self.assertEqual(result["same_object_frames"], 1)
        self.assertAlmostEqual(result["max_position_difference_m"], 0.04)
        self.assertAlmostEqual(result["max_orientation_difference_deg"], 0)

    def test_sideways_separation_despite_overlapping_height_ranges(self):
        from itertools import product

        import numpy as np

        nearest = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["nearest_hulls"]
        # A 20 mm cube approaches the same cube diagonally in the XY plane.
        cube = np.array(list(product((-0.01, 0.01), repeat=3)))
        axes = np.broadcast_to(np.eye(3), (3, 3, 3))
        robot = [(cube, (axes, np.array([[0.05, 0, 0], [0.07, 0, 0], [0.023, 0.024, 0]])))]
        tool = [(cube, (axes, np.zeros((3, 3))))]
        result = nearest(robot, tool)
        self.assertAlmostEqual(result["surface_gap0_m"], 0.03)
        self.assertAlmostEqual(result["surface_gap_after_m"], 0.005)
        self.assertEqual(result["closest_step"], 2)

    def test_overlap_counts_each_state_once_even_with_multiple_convex_parts(self):
        from itertools import product

        import numpy as np

        nearest = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["nearest_hulls"]
        cube = np.array(list(product((-0.01, 0.01), repeat=3)))
        axes = np.broadcast_to(np.eye(3), (4, 3, 3))
        location = lambda offsets: (cube, (axes, np.array([[x, 0.0, 0.0] for x in offsets])))
        robot = [location([0.1, 0.018, 0.04, 0.015]), location([0.2, 0.03, 0.03, -0.015])]
        tool = [location([0.0] * 4), location([0.0] * 4)]
        result = nearest(robot, tool)
        self.assertEqual(result["surface_gap_after_m"], 0.0)
        self.assertEqual(result["overlap_steps"], 2)
        self.assertEqual(result["first_overlap_step"], 1)
        self.assertEqual(result["last_overlap_step"], 3)
        self.assertEqual(result["longest_overlap_steps"], 1)

    def test_several_shapes_on_one_finger_are_one_contacting_digit(self):
        from itertools import product

        import numpy as np

        nearest = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["nearest_hulls"]
        cube = np.array(list(product((-0.01, 0.01), repeat=3)))
        axes = np.broadcast_to(np.eye(3), (4, 3, 3))

        def shape(xs):
            return cube, (axes, np.array([[x, 0, 0] for x in xs]))

        robot = [
            shape([0.1, 0.015, 0.015, 0.04]),
            shape([0.1, 0.014, 0.02, 0.05]),
            shape([0.2, 0.05, -0.017, 0.04]),
            shape([0.1, 0.1, 0.1, 0.01]),
        ]
        owners = ["l_thumb_tip", "l_thumb_tip", "l_index_finger_tip", "Link5_L"]
        result = nearest(robot, [shape([0.0] * 4)], links=owners)
        self.assertEqual(result["thumb_steps"], 2)
        self.assertEqual(result["other_finger_steps"], 1)
        self.assertEqual(result["thumb_plus_other_steps"], 1)
        self.assertEqual(result["arm_steps"], 1)
        self.assertEqual(result["peak_fingers"], 2)

    def test_one_second_tool_motion_excludes_drop_and_preserves_terminal_height(self):
        import numpy as np

        summarize = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["tool_motion"]
        origins = np.tile([0.0, 0.0, 0.64], (62, 1))
        origins[60] = [0, 0, 0.54]
        origins[61] = [0.03, 0.04, 0.56]
        bottom = origins[:, 2] - 0.01
        result = summarize(origins, bottom)
        self.assertAlmostEqual(result["peak_clearance_after_1s_m"], 0.02)
        self.assertAlmostEqual(result["max_xy_from_1s_m"], 0.05)
        self.assertAlmostEqual(result["max_z_from_1s_m"], 0.02)
        self.assertEqual(result["peak_clearance_step"], 61)
        self.assertIsNone(summarize(origins[:20], bottom[:20])["peak_clearance_after_1s_m"])

    def test_terminal_height_and_finger_pads_are_included_in_approach(self):
        import numpy as np

        approach = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["approach"]
        # The last visible decision predates a 20 mm lift. The terminal fingers
        # are 5 mm from the tool origin, against 30 mm at warm-up.
        pads = np.zeros((2, 5, 3))
        pads[0, :, 2] = 0.63
        pads[1, :, 2] = 0.625
        result = approach(pads, np.array([[0, 0, 0.6], [0, 0, 0.62]]), 0.6)
        self.assertAlmostEqual(result["pad0_m"], 0.03)
        self.assertAlmostEqual(result["pad_after_m"], 0.005)
        self.assertAlmostEqual(result["max_z_from_reset_m"], 0.02)

    def test_low_reference_point_bound_uses_every_orientation_of_a_hand(self):
        from itertools import product

        import numpy as np

        bound = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["hand_envelope"]
        # For a 40 mm cube shifted 5 mm along x, the nearest face is 15 mm
        # from the origin, whatever axis is used for the global vertical.
        vertices = np.array(list(product((-0.020, 0.020), repeat=3)))
        self.assertAlmostEqual(bound(vertices + [0.005, 0, 0]), 0.015)
        self.assertEqual(bound(vertices + [0.03, 0, 0]), 0.0)

    def test_world_down_can_follow_the_closest_hand_face(self):
        from itertools import product

        import numpy as np

        direction = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["closest_face"]
        cube = np.array(list(product((-0.02, 0.02), repeat=3)))
        np.testing.assert_allclose(direction(cube + [0.005, 0, 0]), [-1, 0, 0])

    def test_table_edge_excludes_vertices_that_can_overhang(self):
        from itertools import product

        import numpy as np

        bound = runpy.run_path(str(SCRIPT.with_name("20-reach-frames.py")))["contained_support"]
        cube = np.array(list(product((-0.020, 0.020), repeat=3)))
        # A centered 40 mm cube fits within the footprint. A reference point
        # 5 mm from an edge cannot use those vertices to exclude a placement.
        self.assertAlmostEqual(bound(cube, [0, 0, 0.54], [0.475, 0.4, 0.3]), 0.02)
        self.assertEqual(bound(cube, [0, 0.195, 0.54], [0.475, 0.4, 0.3]), 0.0)

    def test_missing_terminal_poses_never_enter_fresh_statistics(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "reach.csv"
            p = subprocess.run(
                [sys.executable, SCRIPT, "--campaign", *HISTORY, "--output", path],
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("--legacy", p.stderr)
            self.assertFalse(path.exists())

    def test_relabelling_legacy_plans_cannot_authenticate_fresh_evidence(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "reach.csv"
            changed = []
            for report in HISTORY:
                directory = Path(work) / report.parent.name
                directory.mkdir()
                plan = json.loads(report.with_name("plan.json").read_text())
                plan["evaluator"] = {"git_commit": "0" * 40}
                (directory / "plan.json").write_text(json.dumps(plan))
                (directory / "campaign.json").write_bytes(report.read_bytes())
                changed.append(directory / "campaign.json")
            p = subprocess.run(
                [sys.executable, SCRIPT, "--campaign", *changed, "--output", path],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("CPU audit", p.stderr)
            self.assertFalse(path.exists())

    def test_epoch_200_includes_terminal_pose_after_every_last_action(self):
        with tempfile.TemporaryDirectory() as work:
            from PIL import Image

            panel = Path(work) / "single.png"
            path = Path(work) / "single.csv"
            source = ROOT.parent / "campaigns-v2/e000200-v2/campaign.json"
            result = subprocess.run(
                [sys.executable, SCRIPT, "--campaign", source, "--output", path, "--panel", panel],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            with Image.open(panel) as image:
                summary = json.loads(image.info["Description"])
                self.assertEqual(summary["last_overlap_tasks"], 22)
                self.assertEqual(
                    summary["small_gap_mm"],
                    {
                        "spatula/flat_spatula/serve_plate": "3.61",
                        "spatula/spoon_spatula/serve_plate": "0.28",
                    },
                )
            self.assertIn("E200 step 60 position", result.stdout)
            self.assertEqual(sum(int(x["e000200-v2_terminal"]) for x in rows), 24)
            self.assertEqual(sum(int(x["e000200-v2_actions"]) for x in rows), 14370)
            for x in rows:
                self.assertEqual(int(x["e000200-v2_n"]), 1 + int(x["e000200-v2_actions"]))
            fallen = next(x for x in rows if x["task"] == "marker/sharpie_marker/write_c")
            self.assertEqual(int(fallen["e000200-v2_n"]), 592)

    def test_original_directions_and_legacy_warmup(self):
        with tempfile.TemporaryDirectory() as work:
            from PIL import Image

            path = Path(work) / "reach.csv"
            panel = Path(work) / "reach.png"
            p = subprocess.run(
                [
                    sys.executable,
                    SCRIPT,
                    "--legacy",
                    "--panel",
                    panel,
                    "--campaign",
                    *HISTORY,
                    "--output",
                    path,
                ],
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            with Image.open(panel) as plotted:
                meta = json.loads(plotted.info["Description"])
                self.assertEqual(meta["tasks"], 24)
                self.assertEqual(meta["runs"], ["e000010", "e000016"])
                self.assertEqual(meta["last_overlap_tasks"], 0)
                self.assertEqual(meta["last_trials"], 24)
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            self.assertEqual(sum(x["step60_wrist_grid"] == "clear" for x in rows), 15)
            for x in rows:
                if x["step60_wrist_grid"] == "clear":
                    self.assertLessEqual(float(x["step60_support_m"]), float(x["step60_height_m"]) + 1e-4)
            excluded = {x["task"] for x in rows if x["step60_fixed_fingers"] == "excluded"}
            self.assertEqual(excluded, {"marker/staples_marker/write_c", "spatula/flat_spatula/flip_over"})
            for x in rows:
                if x["step60_fixed_fingers"] == "clear":
                    self.assertGreater(float(x["step60_self_m"]), 0)
                    self.assertGreater(float(x["step60_table_m"]), 0)
                    self.assertLess(float(x["step60_error_m"]), 0.0001)
            self.assertEqual(sum(int(x["K"]) for x in rows), 958)
            self.assertIn("brush/red_brush/sweep_right", {x["task"] for x in rows})
            self.assertEqual(sum(int(x["e000010_n"]) for x in rows), 14378)
            for epoch in ("e000010", "e000016"):
                self.assertEqual(sum(int(x[epoch + "_warmup_hits"]) for x in rows), 2)
                self.assertEqual(sum(int(x[epoch + "_post_warmup_hits"]) for x in rows), 0)
            self.assertIn("goals solutions 933 clear 933", p.stdout)
            # As measured in the original #20 records, all surfaces after warm-up
            # must be at least 101 mm apart in the vertical direction alone.
            for x in rows:
                self.assertEqual(int(x["e000010_overlap_steps"]), 0)
                self.assertEqual(int(x["e000016_thumb_plus_other_steps"]), 0)
                self.assertGreaterEqual(float(x["e000010_surface_gap_after_m"]), 0.101)
                self.assertGreaterEqual(float(x["e000016_surface_gap_after_m"]), 0.101)


if __name__ == "__main__":
    unittest.main()
