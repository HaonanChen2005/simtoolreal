"""Restart decisions for supervised full-scale M6S training. No simulator."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from isaacsimenvs.utils.m6s_supervisor import (
    EXPERIMENT,
    decide,
    resume_point,
    resume_points,
    snapshots_due,
)


class CheckpointLog(unittest.TestCase):
    def setUp(self):
        self.run = Path(tempfile.mkdtemp())
        (self.run / EXPERIMENT).mkdir()

    def save(self, kind, epoch, data, *, recorded=None):
        path = Path(EXPERIMENT) / kind / f"model-{epoch}.pth"
        (self.run / path).parent.mkdir(parents=True, exist_ok=True)
        (self.run / path).write_bytes(data)
        digest = hashlib.sha256(recorded if recorded is not None else data).hexdigest()
        row = {"experiment_id": "m6s-x", "attempt_id": self.run.name, "kind": kind, "epoch": epoch,
               "frame": epoch * 393216, "path": str(path), "sha256": digest}
        with (self.run / EXPERIMENT / "checkpoints.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")


class ResumePoint(CheckpointLog):
    def test_no_checkpoint_log_means_nothing_to_resume(self):
        self.assertIsNone(resume_point(self.run))

    def test_newest_epoch_wins_across_kinds(self):
        self.save("last", 200, b"a")
        self.save("recovery", 225, b"b")
        self.save("best", 210, b"c")
        point = resume_point(self.run)
        self.assertEqual((point.epoch, point.kind), (225, "recovery"))

    def test_overwritten_or_missing_file_is_skipped(self):
        self.save("last", 200, b"a")
        # The recovery slot was rewritten after this row, so its digest no longer matches.
        self.save("recovery", 225, b"new", recorded=b"old")
        point = resume_point(self.run)
        self.assertEqual((point.epoch, point.kind), (200, "last"))
        (self.run / point.path).unlink()
        self.assertIsNone(resume_point(self.run))

    def test_all_intact_points_newest_first_for_fallback(self):
        self.save("last", 200, b"a")
        self.save("recovery", 225, b"new", recorded=b"old")
        self.save("best", 210, b"c")
        points = resume_points(self.run)
        self.assertEqual([(p.epoch, p.kind) for p in points], [(210, "best"), (200, "last")])


class Decide(unittest.TestCase):
    def test_clean_exit_finishes(self):
        self.assertEqual(decide(0, new_epoch=300, parent_epoch=225, stalls=0), ("finish", 0))

    def test_crash_after_new_checkpoint_restarts_and_clears_stalls(self):
        self.assertEqual(decide(1, new_epoch=250, parent_epoch=225, stalls=2), ("restart", 0))

    def test_crash_without_progress_counts_a_stall(self):
        self.assertEqual(decide(1, new_epoch=225, parent_epoch=225, stalls=0), ("restart", 1))
        self.assertEqual(decide(-9, new_epoch=None, parent_epoch=0, stalls=1), ("restart", 2))

    def test_third_stall_stops_without_changing_scale(self):
        self.assertEqual(decide(1, new_epoch=None, parent_epoch=0, stalls=2), ("stop", 3))

    def test_operator_stop_request_wins_over_restart(self):
        self.assertEqual(decide(1, new_epoch=250, parent_epoch=225, stalls=0, stop_requested=True), ("stop", 0))


class SnapshotsDue(CheckpointLog):
    def test_only_intact_rolling_saves_on_the_interval_without_a_copy(self):
        self.save("last", 2000, b"a")
        self.save("last", 2200, b"b")
        self.save("best", 4000, b"c")
        self.save("last", 4000, b"new", recorded=b"old")  # overwritten before it was copied
        due = [(p.epoch, p.kind) for p in snapshots_due(self.run, 2000)]
        self.assertEqual(due, [(4000, "best"), (2000, "last")])
        copy = self.run / "verified" / "epoch-002000-last" / self.run.name
        copy.mkdir(parents=True)
        (copy / "verified.json").write_text("{}")
        self.assertEqual([(p.epoch, p.kind) for p in snapshots_due(self.run, 2000)], [(4000, "best")])

    def test_a_failed_copy_that_left_its_folder_is_still_due(self):
        self.save("last", 2000, b"a")
        # 17-save.py creates the epoch folder before its checks and removes only its temporary copy.
        (self.run / "verified" / "epoch-002000-last").mkdir(parents=True)
        self.assertEqual([p.epoch for p in snapshots_due(self.run, 2000)], [2000])

    def test_one_best_copy_per_interval(self):
        self.save("best", 1500, b"a")
        self.assertEqual([(p.epoch, p.kind) for p in snapshots_due(self.run, 2000)], [(1500, "best")])
        copy = self.run / "verified" / "epoch-001500-best" / self.run.name
        copy.mkdir(parents=True)
        (copy / "verified.json").write_text("{}")
        self.save("best", 2500, b"b")
        self.assertEqual(snapshots_due(self.run, 2000), [])
        self.save("best", 3600, b"c")
        self.assertEqual([(p.epoch, p.kind) for p in snapshots_due(self.run, 2000)], [(3600, "best")])


if __name__ == "__main__":
    unittest.main()
