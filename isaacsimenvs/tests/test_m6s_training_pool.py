"""Verify that a repeated full launch reuses identical geometry in generated order."""

import os
import tempfile
import unittest
from pathlib import Path

from isaacsimenvs.tasks.simtoolreal import m6s_training_cfg
from isaacsimenvs.tasks.simtoolreal.m6s.training_tools import restore_training_tools
from isaacsimenvs.tasks.simtoolreal.utils.generate_objects import (
    generate_handle_head_urdfs,
)


@unittest.skipUnless(os.getenv("M6S_TOOL_CACHE"), "set M6S_TOOL_CACHE and M6S_TOOL_CACHE_SHA256")
class TrainingPool(unittest.TestCase):
    def test_same_generated_tools_have_matching_collision_and_goal_models_in_shuffled_order(self):
        with tempfile.TemporaryDirectory(dir=os.getenv("M6S_TEST_DIR")) as tmp:
            cfg = m6s_training_cfg().assets
            paths, _ = generate_handle_head_urdfs(cfg.handle_head_types, cfg.num_assets_per_type, tmp)
            self.assertEqual(len(paths), 1200)
            obj, goals = restore_training_tools(
                paths, os.environ["M6S_TOOL_CACHE"], os.environ["M6S_TOOL_CACHE_SHA256"], Path(tmp) / "verified"
            )
            for handle, body, goal in zip(paths, obj, goals, strict=True):
                self.assertEqual(Path(body).stem, Path(handle).stem)
                self.assertEqual(Path(goal).stem, Path(handle).stem)
                self.assertIn("bool physics:kinematicEnabled = 0", Path(body).read_text())
                self.assertIn("bool physics:kinematicEnabled = 1", Path(goal).read_text())
                self.assertIn("bool physics:collisionEnabled = 0", Path(goal).read_text())

    def test_changed_input_is_rejected_before_loading_cached_assets(self):
        with tempfile.TemporaryDirectory(dir=os.getenv("M6S_TEST_DIR")) as tmp:
            cfg = m6s_training_cfg().assets
            paths, _ = generate_handle_head_urdfs(cfg.handle_head_types, cfg.num_assets_per_type, tmp)
            Path(paths[1]).write_text("<robot/>")
            dest = Path(tmp) / "unverified"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                restore_training_tools(paths, os.environ["M6S_TOOL_CACHE"], os.environ["M6S_TOOL_CACHE_SHA256"], dest)
            self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
