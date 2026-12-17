"""Recheck the retained B dataset and the separate, immutable Issue 09 audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dextoolbench.eval_inputs import resolve_inputs
from dextoolbench.official_b_release import visual_rejections
from dextoolbench.prepare_sources import TASKS, sha256
from dextoolbench.reprocess_official import read_json

TASK = "spatula/flat_spatula/flip_over"
DATASET_SHA256 = "83907479f7239bdb9c16ebb61a0849fccf300b233e05d0b07666291e8cb99e92"
AUDIT_SHA256 = "f27c4a9cf46eb57b075eb5c9f022fa65fe9c2f6f35cd57ab6a0aa29af3b604f3"
REJECTIONS_SHA256 = "43dc59ed35c08d4826f4774481446be04e0fdd8b4c080bb5779172f65a0cc38f"


def verify(root):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    audit_path = root / "B/audits/b09-v1.json"
    dataset_path = root / "B/datasets/b20-v1.json"
    assert sha256(audit_path) == AUDIT_SHA256
    assert sha256(dataset_path) == DATASET_SHA256
    assert (
        sha256(Path(__file__).with_name("09-visual-rejections.json"))
        == REJECTIONS_SHA256
    )
    rejected = visual_rejections(None)
    assert all(f"b09-v{n}" in rejected[TASK] for n in range(2, 7))
    original = read_json(audit_path)
    dataset = read_json(dataset_path)
    assert not original["complete"] and dataset["complete"]
    before, after = original["tasks"], dataset["tasks"]
    assert set(TASKS) == set(before) == set(after) and len(after) == 24
    assert [task for task in TASKS if before[task] != after[task]] == [TASK]
    assert before[TASK]["status"] == "failed_visual_review"
    assert after[TASK]["version"] == "b20-v1"
    # Each task version owns its pointer to the same donor. Verify its
    # content and the exact destination path in both work directories.
    for row in (before[TASK], after[TASK]):
        assert row["files"]["mesh_source"] == {
            "work_path": f"B/derived/{TASK}/{row['version']}/mesh_source.json",
            "sha256": before[TASK]["files"]["mesh_source"]["sha256"],
        }
    for name in (
        "tool",
        "mesh",
        "grasp_box",
        "texture",
        "collision",
        "raw_archive",
    ):
        assert before[TASK]["files"][name] == after[TASK]["files"][name]
    hashes = {}
    for row in [*before.values(), after[TASK]]:
        for group in row["files"].values():
            for record in group if isinstance(group, list) else [group]:
                path = (
                    root / record["work_path"]
                    if "work_path" in record
                    else Path(record["path"])
                )
                if path not in hashes:
                    hashes[path] = sha256(path)
                if hashes[path] != record["sha256"]:
                    raise ValueError(f"Artifact changed: {path}")
    for task, row in after.items():
        assert row["status"] == "verified"
        assert row["version"] not in rejected.get(task, {})
        assert row["asset_version"] not in rejected.get(row["asset_task"], {})
        files = row["files"]
        inputs = resolve_inputs(
            task,
            object_urdf=root / files["tool"]["work_path"],
            grasp_box=root / files["grasp_box"]["work_path"],
            trajectory_path=root / files["trajectory"]["work_path"],
            z_offset=0,
        )
        assert inputs.trajectory.sha256 == files["trajectory"]["sha256"]
        assert inputs.visual_mesh.sha256 == files["mesh"]["sha256"]
        assert len(inputs.goals) == row["goal_count"]
    return {
        "dataset_sha256": sha256(dataset_path),
        "audit_sha256": AUDIT_SHA256,
        "rejections_sha256": REJECTIONS_SHA256,
        "unique_files_checked": len(hashes),
        "combinations": len(after),
        "categories": len({task.split("/")[0] for task in after}),
        "tools": len({task.rsplit("/", 1)[0] for task in after}),
        "unchanged_rows": len(after) - 1,
        "frames": sum(row["frame_count"] for row in after.values()),
        "goals": sum(row["goal_count"] for row in after.values()),
        "replacement": {
            k: after[TASK][k]
            for k in (
                "version",
                "asset_task",
                "asset_version",
                "first_goal_frame",
                "goal_count",
                "reprojection_iou_median",
                "reprojection_depth_mm_median",
            )
        },
        "trajectory_sha256": after[TASK]["files"]["trajectory"]["sha256"],
        "tracking_sha256": after[TASK]["files"]["tracking"]["sha256"],
        "replay_sha256": after[TASK]["files"]["replay"]["sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
