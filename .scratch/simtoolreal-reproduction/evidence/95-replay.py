"""Verify original source stamps and quantify timing in the e200 QA visual replays."""

import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import numpy as np

review = runpy.run_path(str(Path(__file__).with_name("92-ros.py")))["review"]


def measure(folder):
    path = folder / "report.json"
    data = json.loads(path.read_text())
    playback = json.loads((folder / "playback.json").read_text())
    output = review(path, folder.name)
    assert playback["synthetic_feedback"] == "60hz"
    assert output["actions"] == output["accepted"] and not output["target_rejects"]
    epoch, start = data["epoch_ns"], data["start_monotonic_ns"]
    expected = []
    for row in playback["samples"]:
        delta = round(row["at_ms"] * 1e6)
        if "tracking" in row:
            expected.append(("tool", epoch + row["tracking"]["source_offset_ns"], start + delta))
        if "feedback" in row:
            expected.append(("feedback", epoch + delta, start + delta + 2_000_000))
    assert expected == [(x["stream"], x["stamp_ns"], x["due_ns"]) for x in data["dispatches"]]
    output["policy_faults"] = dict(Counter(r["reason"] for r in data["faults"] if r["node"] == "policy"))
    output["trace_sha256"] = playback["trace_sha256"]
    for topic in ("tool", "feedback"):
        stream = [event for event in data["dispatches"] if event["stream"] == topic]
        stamps = [event["published_ns"] for event in stream]
        delay = [(event["published_ns"] - event["due_ns"]) / 1e6 for event in stream]
        assert min(delay) >= 0
        output[topic] = dict(
            packets=len(stamps), actual_hz=(len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0]),
            lateness_ms_p50_p95_max=np.percentile(delay, [50, 95, 100]).tolist(),
            max_gap_ms=float(np.diff(stamps).max() / 1e6),
        )
    return output


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions active")
    results = [measure(Path(path) / tool) for path in sys.argv[1:] for tool in ("normal", "fault")]
    print(json.dumps(results, indent=2, allow_nan=False))
