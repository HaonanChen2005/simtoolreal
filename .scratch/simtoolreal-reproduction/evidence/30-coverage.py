"""按评估范围和运行编号分开清点。保留旧协议和部分记录的验证限制。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from dextoolbench.prepare_sources import sha256
from dextoolbench.trial_report import summarize

EVIDENCE = Path(__file__).parent


def inventory(root: Path, outputs: Path):
    counts = Counter()
    groups = defaultdict(list)
    for directory in (root, outputs):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        print("查找目录", directory)
        for path in sorted(directory.rglob("eval.json")):
            if any(part.startswith("pytest-") for part in path.parts):
                continue
            data = json.loads(path.read_bytes())
            rows = data.get("trials", [])
            scopes = {row["scope"] for row in rows}
            if "scope" in data.get("run", {}):
                scopes.add(data["run"]["scope"])
            platforms = {row["platform"] for row in rows}
            if "platform" in data.get("inputs", {}):
                platforms.add(data["inputs"]["platform"])
            if (
                ("kuka-sharpa" in path.parts or platforms == {"kuka-sharpa"})
                and scopes <= {"regression"}
                and platforms <= {"kuka-sharpa"}
            ):
                counts["原版回归"] += bool(rows)
                counts["旧格式"] += not rows
            elif platforms == {"m6s-wuji"} and scopes == {"regression"}:
                counts["新平台回归"] += 1
            elif platforms == {"m6s-wuji"} and len(scopes) == 1 and scopes <= {"checkpoint", "formal_sim", "real"}:
                groups[data["run"]["scope"], data["run"]["run_id"]].append(path.resolve())
            else:
                raise ValueError(f"未知或混合的评估记录 {path}")
        for path in sorted(directory.rglob("C/**/manifest.json")):
            if any(part.startswith("pytest-") for part in path.parts):
                continue
            data = json.loads(path.read_bytes())
            diagnostic = data.get("capture", data).get("diagnostic_only") is True
            counts["诊断清单" if diagnostic else "待核对清单"] += 1
    print("原版回归 eval.json", counts["原版回归"], "份，另有旧格式", counts["旧格式"], "份")
    print("新平台回归", counts["新平台回归"], "份，不计入试验")
    print("C 阶段待核对清单", counts["待核对清单"], "份，另有诊断清单", counts["诊断清单"], "份")
    return groups


def review(scope, run_id, paths, dataset):
    from dextoolbench.eval_m6s import campaign_report, verify_formal_campaign

    # Published eval.json lives exactly three task components below its campaign.
    roots = {path.parents[3] for path in paths}
    if len(roots) != 1:
        raise ValueError(f"运行编号重复 {scope} {run_id}")
    folder, = roots
    summary = folder / "campaign.json"
    plan_file = folder / "plan.json"
    plan = json.loads(plan_file.read_text()) if scope != "real" else None
    if plan and (
        plan["scope"] != scope or plan["run_id"] != run_id or Path(plan["output_dir"]) != folder
        or not set(map(str, paths)).issubset(item["path"] for item in plan["tasks"].values())
    ):
        raise ValueError(f"逐次记录与计划不符 {folder}")
    report = summarize(
        paths, scope=scope, dataset=None if scope == "real" else dataset,
        trials_per_task=len(plan["trial_seeds"]) if scope == "checkpoint" else None,
    )
    if not summary.exists():
        return report, "部分记录，未通过全量复核"
    saved = json.loads(summary.read_text())
    if saved["sources"] != report["sources"] or saved["overall"] != report["overall"]:
        raise ValueError(f"来源或统计已变更 {summary}")
    if scope == "checkpoint" and run_id in {"e000010", "e000016"}:
        original = json.loads((EVIDENCE / f"20-{run_id}.json").read_text())
        if (sha256(summary) != original["sha256"]["campaign"]
                or sha256(plan_file) != original["sha256"]["plan"] or original["overall"] != report["overall"]):
            raise ValueError(f"历史试验不符 {summary}")
        return report, f"历史记录，缺终止位姿。预热命中 {original['warmup_hits']} 次"
    if scope == "formal_sim":
        verified = verify_formal_campaign(summary)
    elif scope == "checkpoint":
        verified = campaign_report(plan)
    else:
        verified = saved
    if verified != report or saved != report:
        raise ValueError(f"原始试验与报告不符 {summary}")
    return report, "逐次记录已复核"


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
    groups = inventory(args.root, args.outputs)
    baseline(args.root)
    dataset = args.root / "B/datasets/b20-v1.json"
    expected = json.loads((EVIDENCE / "20-release-check.json").read_bytes())
    if sha256(dataset) != expected["dataset_sha256"]:
        raise ValueError("与 20 发布记录不符")
    print(dataset, sha256(dataset))
    for scope in ("checkpoint", "formal_sim", "real"):
        runs = sorted(run for kind, run in groups if kind == scope)
        if not runs:
            report = summarize([], scope=scope, dataset=None if scope == "real" else dataset)
            print(scope, json.dumps(report["overall"], ensure_ascii=False))
        for run_id in runs:
            report, status = review(scope, run_id, groups[scope, run_id], dataset)
            print(scope, run_id, status, json.dumps(report["overall"], ensure_ascii=False))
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
