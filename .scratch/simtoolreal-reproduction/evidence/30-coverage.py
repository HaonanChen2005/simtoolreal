"""只读复核首份进度报告。出现新试验时，先按运行编号单独汇总。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from dextoolbench.prepare_sources import sha256
from dextoolbench.trial_report import summarize

EVIDENCE = Path(__file__).parent


def inventory(root: Path, outputs: Path):
    counts = Counter()
    for directory in (root, outputs):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        print("查找目录", directory)
        for path in sorted(directory.rglob("eval.json")):
            data = json.loads(path.read_bytes())
            rows = data.get("trials", [])
            scopes = {row["scope"] for row in rows}
            if "scope" in data.get("run", {}):
                scopes.add(data["run"]["scope"])
            platforms = {row["platform"] for row in rows}
            if "platform" in data.get("inputs", {}):
                platforms.add(data["inputs"]["platform"])
            if (
                "kuka-sharpa" in path.parts
                and scopes <= {"regression"}
                and platforms <= {"kuka-sharpa"}
            ):
                counts["原版回归"] += bool(rows)
                counts["旧格式"] += not rows
            else:
                raise ValueError(f"新评估需按 scope 和 run_id 复核后更新报告：{path}")
        for path in sorted(directory.rglob("C/**/manifest.json")):
            data = json.loads(path.read_bytes())
            if data.get("capture", data).get("diagnostic_only") is not True:
                raise ValueError(f"发现待核对的自录清单：{path}")
            counts["诊断清单"] += 1
    print("原版回归 eval.json", counts["原版回归"], "份，另有旧格式", counts["旧格式"], "份")
    print("C 阶段实录清单 0 份，另有诊断清单", counts["诊断清单"], "份")


def baseline(root: Path):
    audit = (EVIDENCE / "08-audit.txt").read_text()
    for version in ("reprocessed", "official"):
        path = root / "runs/kuka-sharpa/issue08-v3c3l3sh" / version / "eval.json"
        if f"{sha256(path)}  outputs/reproduction/{path.relative_to(root)}" not in audit:
            raise ValueError(f"与 08 审计记录不符：{path}")
        (row,) = json.loads(path.read_bytes())["trials"]
        print(
            "08",
            version,
            f"{row['goals_reached']}/{row['total_goals']}",
            row["policy_steps"],
            "步",
            f"{row['elapsed_sec']:.6f}",
            "秒",
            row["termination_reason"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    args = parser.parse_args()
    inventory(args.root, args.outputs)
    baseline(args.root)
    dataset = args.root / "B/datasets/b20-v1.json"
    expected = json.loads((EVIDENCE / "20-release-check.json").read_bytes())
    if sha256(dataset) != expected["dataset_sha256"]:
        raise ValueError("与 20 发布记录不符")
    print(dataset, sha256(dataset))
    for scope in ("checkpoint", "formal_sim", "real"):
        report = summarize([], scope=scope, dataset=None if scope == "real" else dataset)
        print(scope, json.dumps(report["overall"], ensure_ascii=False))
        if scope == "formal_sim":
            print(
                "任务",
                len(report["tasks"]),
                "项，目标",
                sum(item["inputs"]["goal_count"] for item in report["tasks"].values()),
                "个",
            )
            print("任务\t目标数\t轨迹版本\t工具来源\t工具版本")
            for task, result in report["tasks"].items():
                inputs = result["inputs"]
                print(
                    task,
                    inputs["goal_count"],
                    inputs["version"],
                    inputs["asset_task"],
                    inputs["asset_version"],
                    sep="\t",
                )


if __name__ == "__main__":
    main()
