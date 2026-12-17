"""按现场计划核对批次索引的完整性。只读取本地记录。"""

import argparse
import json
from pathlib import Path
import re
import sys

# Support the documented standalone command from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from simtoolreal_shared.site_batch import batch_issues, has_text


def check_index(path, batch_id):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        return [f"无法读取批次索引：{exc}"]
    if not isinstance(record, dict):
        return ["批次索引必须为 JSON 对象"]
    issues = batch_issues(record)
    recorded_id = record.get("batch_id")
    if recorded_id is not None and recorded_id != batch_id:
        issues.append("batch_id 与计划批次号不一致")
    open_items = record.get("open_items")
    if isinstance(open_items, list):
        for item in open_items:
            if has_text(item):
                print(f"{batch_id}：未闭环 {item}")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, metavar="记录目录")
    parser.add_argument("batch_ids", nargs="+", metavar="批次号")
    args = parser.parse_args()
    incomplete = False
    for batch_id in args.batch_ids:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", batch_id):
            parser.error(f"无效批次号：{batch_id}")
        path = args.directory / f"{batch_id}.json"
        if path.is_symlink() or not path.is_file():
            print(f"{batch_id}：缺少批次索引 {path}")
            incomplete = True
            continue
        issues = check_index(path, batch_id)
        for issue in issues:
            print(f"{batch_id}：{issue}")
        if not issues:
            print(f"{batch_id}：索引字段齐全。现场结果以原始签核为准。")
        incomplete |= bool(issues)
    return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
