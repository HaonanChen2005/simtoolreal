"""Repeat the Issue 02 commands and compare files on disk. Run with PYTHONPATH=."""

import subprocess
import sys

from dextoolbench.data_paths import (
    OFFICIAL_ARCHIVES,
    OFFICIAL_DATA,
    OFFICIAL_POLICY,
    OFFICIAL_TRAJECTORIES,
    REPO,
    WORK_ROOT,
)
from dextoolbench.prepare_sources import sha256

TASK = "hammer/claw_hammer/swing_down"


def snapshot():
    result = {}
    for label, directory in [
        ("original archives", OFFICIAL_ARCHIVES),
        ("official sample", OFFICIAL_DATA / TASK),
        ("official assets", REPO / "assets/urdf/dextoolbench"),
        ("official trajectories", OFFICIAL_TRAJECTORIES),
        ("official policy", OFFICIAL_POLICY),
        ("B", WORK_ROOT / "B/derived" / TASK / "v1"),
        ("C raw", WORK_ROOT / "C/raw"),
    ]:
        assert directory.is_dir(), directory
        result[label] = {
            p.relative_to(directory): (
                p.stat().st_mtime_ns,
                p.stat().st_size,
                p.stat().st_ino,
                sha256(p),
            )
            for p in sorted(directory.rglob("*"))
            if p.is_file()
        }
    return result


def run(*args):
    print("> python", *args, flush=True)
    subprocess.run([sys.executable, *args], cwd=REPO, check=True)


if __name__ == "__main__":
    initial = snapshot()
    run(
        "download_dextoolbench_data.py",
        "--object-category",
        "hammer",
        "--object-name",
        "claw_hammer",
        "--task-name",
        "swing_down",
    )
    run("download_pretrained_policy.py")
    run("-m", "dextoolbench.prepare_sources", "--version", "v1")
    final = snapshot()
    for key in initial:
        assert initial[key] == final[key], key
        print(
            key,
            len(initial[key]),
            "files, name, content, size, inode, mtime_ns unchanged",
        )
    for relative in ("C/raw", "C/derived", "runs"):
        assert (WORK_ROOT / relative).is_dir()
    print(
        "Checks passed. No data placed into C/raw. See fixture for a populated recording."
    )
