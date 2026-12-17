"""Exercise the existing temporary Figure 7 fixture. No Kit or learned results."""

import os
from pathlib import Path

import pytest

from dextoolbench.tests.test_figure7 import (  # noqa: F401 - fixture dependencies
    archive_log,
    campaign_files,
    controlled_attempt,
    reports,
    selection,
)

pytestmark = pytest.mark.skipif(
    not os.getenv("STR_OFFLINE_PARENT") or not os.getenv("M6S_URDF"),
    reason="use scripts/ros2_offline.sh with M6S_URDF",
)


@pytest.mark.parametrize("controlled_attempt", ["cpu-writer"], indirect=True)
def test_frozen_copy_and_scope(selection, tmp_path):  # noqa: F811 - pytest fixture
    from deployment.ros2.sim2sim import select_task
    from dextoolbench.figure7 import freeze

    figure, review = selection
    out = tmp_path / "test-only-frozen"
    freeze(figure=figure, run_id="synthetic-1", review=review, output_dir=out)
    args = {
        "task": "hammer/claw_hammer/swing_down",
        "urdf": Path(os.environ["M6S_URDF"]),
        "frozen_policy": out / "policy.json",
    }
    deployment = select_task(**args)
    assert deployment.record["scope"] == "sim2sim"
    assert deployment.record["selected_run"] == "synthetic-1"
    assert deployment.record["policy"]["epoch"] == 2
    assert deployment.record["policy"]["group_id"] == 0
    assert len(deployment.inputs.goals) == 37
    assert deployment.record["inputs"]["checkpoint"]["path"] == str(out / "model.pth")
    assert deployment.record["inputs"]["config"]["path"] == str(out / "config.yaml")
    with pytest.raises(ValueError, match="override"):
        select_task(**args, diagnostic=True)
    (out / "config.yaml").write_text("tampered test-only copy")
    with pytest.raises(ValueError, match="changed"):
        select_task(**args)
