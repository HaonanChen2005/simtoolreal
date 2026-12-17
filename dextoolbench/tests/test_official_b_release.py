"""The release command reports missing combinations and leaves no partial release."""

import json
import subprocess
import sys

from dextoolbench.prepare_sources import TASKS


def test_incomplete_dataset_is_reported_without_publication(tmp_path):
    command = [
        sys.executable,
        "-m",
        "dextoolbench.official_b_release",
        "--root",
        str(tmp_path),
    ]
    audit = subprocess.run(command, capture_output=True, text=True, check=True)
    report = json.loads(audit.stdout)
    assert report["complete"] is False
    assert set(report["tasks"]) == set(TASKS)
    assert report["tasks"]["brush/blue_brush/sweep_right"]["status"] == "not_started"
    assert not (tmp_path / "B/datasets").exists()

    publish = subprocess.run(
        [*command, "--publish", "v1"], capture_output=True, text=True, check=False
    )
    assert publish.returncode != 0
    assert "dataset is incomplete" in publish.stderr
    assert not (tmp_path / "B/datasets").exists()
