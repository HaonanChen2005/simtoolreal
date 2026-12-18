"""Verify the archive boundary without copying a checkpoint or running a simulator."""

import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

read_prefix = run_path(Path(__file__).with_name("17-save.py"))["motion_prefix"]


def record(epoch, **overrides):
    return json.dumps({
        "epoch": epoch, "policy_steps": 16 * epoch, "steps": 16, "complete": True,
        "worlds_per_group": 4096, "groups": [{"group": i} for i in range(6)], **overrides,
    }) + "\n"


with TemporaryDirectory() as folder:
    path = Path(folder) / "motion.jsonl"
    wanted = [226, 227]
    path.write_text(record(226) + record(227) + record(228, complete=False) + '{"partial"')
    assert read_prefix(path, wanted) == record(226) + record(227)
    for rows in (
        record(226),
        record(226) + record(226) + record(227),
        record(226) + record(227, steps=15),
        record(226) + record(227, complete=False),
        record(226) + record(227, policy_steps=10),
        record(226) + record(227, groups=[]),
    ):
        path.write_text(rows)
        try:
            read_prefix(path, wanted)
        except ValueError:
            continue
        raise AssertionError(f"accepted bad telemetry: {rows}")
print("Kept only complete recorded epochs. Rejected six invalid prefixes.")
