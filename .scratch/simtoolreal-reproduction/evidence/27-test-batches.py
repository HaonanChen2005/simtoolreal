"""按计划批次核对离线交接索引的命令行行为。"""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


CHECK = Path(__file__).with_name("27-check-batches.py")


def fixture_index():
    return {
        "batch_id": "example-01",
        "tool_id": "example/tool",
        "task_ids": ["example/tool/task"],
        "device_inventory": "fixture/devices.json",
        "deployment_version": "fixture/deployment.json",
        "checkpoint": "fixture/checkpoint.json",
        "sim2sim_report": "fixture/sim2sim.json",
        "tracking_report": "fixture/tracking.json",
        "c_release": "fixture/c-release.json",
        "safety_record": "fixture/site-record.md",
        "fault_record": "fixture/faults.jsonl",
        "timing_record": "fixture/timing.csv",
        "command_feedback_log": "fixture/joints.jsonl",
        "vision_log": "fixture/vision.jsonl",
        "contact_log": "fixture/contact.jsonl",
        "site_signoff": "fixture/record-reference.txt",
        "open_items": ["测试占位"],
    }


class BatchIndexTest(unittest.TestCase):
    def check(self, directory, *batch_ids):
        return subprocess.run(
            [sys.executable, str(CHECK), directory, *batch_ids],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_reports_expected_batch_with_no_index(self):
        with TemporaryDirectory() as directory:
            result = self.check(directory, "example-01")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("example-01：缺少批次索引", result.stdout)

    def test_reports_omitted_record_field(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "example-01.json"
            path.write_text(json.dumps({"batch_id": "example-01"}))
            result = self.check(directory, "example-01")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("example-01：缺少字段 sim2sim_report", result.stdout)
        self.assertIn("example-01：缺少字段 site_signoff", result.stdout)

    def test_template_reports_unavailable_evidence_and_signoff(self):
        record = json.loads(CHECK.with_name("27-batch-index.json").read_text())
        record["batch_id"] = "example-01"
        with TemporaryDirectory() as directory:
            (Path(directory) / "example-01.json").write_text(json.dumps(record))
            result = self.check(directory, "example-01")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("example-01：待填 tracking_report", result.stdout)
        self.assertIn("example-01：待填 site_signoff", result.stdout)

    def test_reports_complete_fields_and_keeps_open_items_visible(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "example-01.json").write_text(json.dumps(fixture_index()))
            result = self.check(directory, "example-01")
        self.assertEqual(result.returncode, 0)
        self.assertIn("example-01：索引字段齐全", result.stdout)
        self.assertIn("测试占位", result.stdout)

    def test_detects_index_copied_from_another_batch(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "example-02.json").write_text(json.dumps(fixture_index()))
            result = self.check(directory, "example-02")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("example-02：batch_id 与计划批次号不一致", result.stdout)

    def test_rejects_blank_references_and_requires_tasks(self):
        record = fixture_index()
        record["command_feedback_log"] = "  "
        record["task_ids"] = []
        with TemporaryDirectory() as directory:
            (Path(directory) / "example-01.json").write_text(json.dumps(record))
            result = self.check(directory, "example-01")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("example-01：待填 command_feedback_log", result.stdout)
        self.assertIn("example-01：待填 task_ids", result.stdout)


if __name__ == "__main__":
    unittest.main()
