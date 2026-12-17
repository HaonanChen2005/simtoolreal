"""Check the public Figure 7 evidence reader against the two archived campaigns."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHECK = Path(__file__).with_name("20-figure7-check.py")
CAMPAIGNS = Path.home() / "Desktop/simtoolreal-integration/outputs/spec-tickets/20/campaigns"
HISTORY = CAMPAIGNS / "figure7-e000010-e000016-labeled/figure7.json"


class FigureHistory(unittest.TestCase):
    def test_warmup_hits_appear_in_raw_progress_but_not_in_action_hits(self):
        result = json.loads(subprocess.check_output([sys.executable, CHECK, HISTORY]))
        for point in result["points"]:
            self.assertEqual(point["tasks"], 24)
            self.assertEqual(point["warmup_hits"], 2)
            self.assertEqual(point["post_warmup_hits"], 0)
            self.assertEqual(point["policy_steps"], 14378)
            self.assertEqual(point["terminal_frames"], 0)
            self.assertAlmostEqual(point["mean_progress_pct"], (100 / 30 + 100 / 31) / 24)

    def test_repeated_point_cannot_replace_a_later_training_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "figure7.json"
            original = json.loads(HISTORY.read_text())
            original["points"][-1] = original["points"][0]
            manifest.write_text(json.dumps(original))
            result = subprocess.run([sys.executable, CHECK, manifest], capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)

    def test_substituted_checkpoint_cannot_keep_the_original_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "figure7.json"
            original = json.loads(HISTORY.read_text())
            original["points"][1]["inputs"]["checkpoint"] = original["points"][0]["inputs"]["checkpoint"]
            manifest.write_text(json.dumps(original))
            result = subprocess.run([sys.executable, CHECK, manifest], capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)

    def test_tensorboard_uses_the_log_step_not_the_checkpoint_step(self):
        result = json.loads(subprocess.check_output([sys.executable, CHECK, HISTORY]))
        self.assertEqual(result["epochs"], 16)
        self.assertEqual(result["reward_points"], 15)
        self.assertEqual(result["segments"][0]["epochs_used"], [1, 10])
        self.assertEqual(result["segments"][1]["epochs_used"], [11, 16])
        self.assertEqual(result["segments"][1]["epochs_logged"], 32)
        self.assertEqual(result["segments"][1]["last_training_step"], 6291456)


if __name__ == "__main__":
    unittest.main()
