"""只读核对隔离回放中每条已接受指令的两个源时戳。"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def review(path, name):
    raw = path.read_bytes()
    data = json.loads(raw)
    graph, ns = data["graph"], data["namespace"]
    expected = {
        "type": "trajectory_msgs/msg/JointTrajectory",
        "publishers": [ns + "/policy"],
        "subscriptions": [ns + "/robot"],
    }
    if (sorted(graph["nodes"]) != ["goal", "perception", "policy", "robot"]
            or data["isolation"]["interfaces"] != ["lo"] or data["isolation"]["routes"]
            or graph["topics"][ns + "/target"] != expected):
        raise ValueError(f"Unexpected endpoints or isolation in {path}")
    requested = {r["stamp_ns"]: r["tool_ns"] for r in data["actions"]}
    accepted = data["accepted"]
    deltas = [row["stamp_ns"] - row["tool_ns"] for row in accepted]
    if (len(requested) != len(data["actions"])
            or any(requested.get(r["stamp_ns"]) != r["tool_ns"] for r in accepted)
            or any(not 0 <= delay <= 40_000_000 for delay in deltas)
            or any(a["stamp_ns"] >= b["stamp_ns"] for a, b in zip(accepted, accepted[1:]))):
        raise ValueError(f"Invalid feedback or tool sample identity in {path}")
    return dict(
        run=name, report_sha256=hashlib.sha256(raw).hexdigest(),
        actions=len(requested), accepted=len(accepted), max_skew_ns=max(deltas, default=None),
        target_rejects=dict(Counter(f["reason"] for f in data["faults"] if f["stream"] == "target")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    reports = {
        "22": [review(p, p.name.removesuffix("-report.json")) for p in sorted((args.root / "ros22-v2").glob("*-report.json"))],
        "26": [review(p, p.parent.name) for p in sorted((args.root / "ros26-v2").glob("*/report.json"))],
    }
    if [len(rows) for rows in reports.values()] != [17, 3]:
        raise ValueError("Expected 17 robot replays and 3 asynchronous tracking replays")
    print(json.dumps(dict(
        diagnostic_only=True, domain="private loopback", message="trajectory_msgs/msg/JointTrajectory", **reports
    ), indent=2))
