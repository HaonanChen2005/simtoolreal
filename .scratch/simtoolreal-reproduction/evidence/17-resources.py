"""Plot sampled process RSS, available RAM and GPU memory for one or more real attempts."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runs", nargs="+", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 10.5})
fig, axes = plt.subplots(2, len(args.runs), figsize=(7.0 * len(args.runs), 6.0), squeeze=False, sharex="col")
for column, run in enumerate(args.runs):
    monitor = run.with_name(run.name + "-monitor")
    launch = json.loads((monitor / "launch.json").read_text())
    start = datetime.fromisoformat(launch["started"])
    with (monitor / "resources.csv").open() as f:
        rows = list(csv.DictReader(f))
    elapsed = [(datetime.fromisoformat(row["timestamp"]) - start).total_seconds() for row in rows]
    ram, gpu = axes[:, column]
    ram.set_title(f"{run.name}    ·    24,576 个环境", loc="left", fontweight="bold", pad=12)
    for ax in (ram, gpu):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe3ea", linewidth=0.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9ba7b1")
        ax.set_xlim(0, elapsed[-1])
        ax.tick_params(axis="y", length=0, pad=5)
    ram.set_ylabel("主机内存（GiB）")
    gpu.set_ylabel("显存（GiB）")
    gpu.set_xlabel("自启动经过的时间（秒）")
    ram.set_ylim(0, 56)
    gpu.set_ylim(0, 26)
    for ax, key, label, divisor, color in (
        (ram, "rss_kib", "主进程常驻", 1024**2, "#136a75"),
        (ram, "available_kib", "主机可用", 1024**2, "#bb630d"),
        (gpu, "gpu_process_mib", "主进程占用", 1024, "#136a75"),
        (gpu, "gpu_used_mib", "整卡占用", 1024, "#7955af"),
    ):
        values = [float(row[key]) / divisor if row[key].isdigit() else float("nan") for row in rows]
        ax.plot(elapsed, values, color=color, label=label, lw=1.8)
    ram.axhline(launch["memory_max_bytes"] / 1024**3, ls="--", lw=1, color="#6b7280", label="作业内存上限")
    for ax in (ram, gpu):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04 if ax is ram else -0.26), ncol=3, frameon=False)
fig.tight_layout(pad=1.0)
fig.savefig(args.output, dpi=165, bbox_inches="tight")
