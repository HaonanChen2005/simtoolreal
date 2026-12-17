"""Run only after exporting v1. Verify that each step preserves existing data."""

import subprocess

from dextoolbench.data_paths import (
    OFFICIAL_ARCHIVES,
    OFFICIAL_DATA,
    OFFICIAL_POLICY,
    OFFICIAL_TRAJECTORIES,
    REPO,
    WORK_ROOT,
)
from dextoolbench.prepare_sources import sha256


def snapshot():
    task = "hammer/claw_hammer/swing_down"
    folders = {
        "original archives": OFFICIAL_ARCHIVES,
        "official sample": OFFICIAL_DATA / task,
        "official assets": REPO / "assets/urdf/dextoolbench",
        "official trajectories": OFFICIAL_TRAJECTORIES,
        "official policy": OFFICIAL_POLICY,
        "B": WORK_ROOT / "B/derived" / task / "v1",
        "C raw": WORK_ROOT / "C/raw",
    }
    result = {}
    for label, folder in folders.items():
        files = {}
        for p in folder.rglob("*"):
            if p.is_file():
                st = p.stat()
                files[p.relative_to(folder)] = (
                    st.st_ino,
                    st.st_size,
                    st.st_mtime_ns,
                    sha256(p),
                )
        result[label] = files
    return result


if __name__ == "__main__":
    before = snapshot()
    for step in ("object", "reconstruct", "render", "parts", "review"):
        proc = subprocess.run(
            ["scripts/mesh.sh", step, "--version", "v1"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0 and "Existing or linked output" in proc.stderr, (
            proc.stderr
        )
        print(step, "refused to replace existing output", flush=True)
    after = snapshot()
    for name in before:
        assert before[name] == after[name], name
        print(
            name, len(before[name]), "files, content, inode, size, mtime_ns unchanged"
        )
