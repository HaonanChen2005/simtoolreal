"""Compare sampled CUDA headroom with changes in PhysX allocation in a single attempt."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(run, output):
    launch = json.loads((run / "run.json").read_text())
    folder = run / launch["experiment"]
    complete = [json.loads(line)["epoch"] for line in (folder / "epochs.jsonl").read_text().splitlines()]
    samples = {}
    for record in map(json.loads, (folder / "cuda.jsonl").read_text().splitlines()):
        samples.setdefault(record["epoch"], {})[record["phase"]] = record
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#c0cbd4", "text.color": "#1f2c36",
        "xtick.color": "#596973", "ytick.color": "#596973", "ytick.major.size": 0,
    })
    fig, (free, solver) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    fig.subplots_adjust(left=.09, right=.98, top=.86, bottom=.12, hspace=.55)
    fig.text(.09, .936, f"{run.name}     显存变化", weight="bold", size=16)
    fig.text(.09, .888, "每轮按阶段读取一次，不代表阶段内的瞬时峰值。下图以本次启动第一个完整轮次为基准。", color="#596973")
    for ax in (free, solver):
        ax.grid(axis="y", color="#dce4e8", linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_xlim(min(complete), max(complete))
    for name, label, color in (
        ("before_reclaim", "归还缓存前", "#c96420"),
        ("before_sampling", "采样前", "#008175"),
        ("after_sampling", "采样后", "#3362ae"),
    ):
        free.plot(complete, [samples[i][name]["free"] / 2**20 for i in complete],
                  lw=1.7, label=label, color=color)
    free.set_ylabel("整卡可用（MiB）")
    free.set_ylim(bottom=0)
    for name, label, color, style in (
        ("gpu_mem_heap", "PhysX 堆总量", "#34445a", "-"),
        ("gpu_mem_heap_solver", "求解器", "#008175", "--"),
        ("gpu_mem_heap_narrowphase", "窄阶段", "#c96420", "-"),
        ("gpu_mem_heap_broadphase", "宽阶段", "#3362ae", ":"),
    ):
        memory = np.asarray([samples[i]["after_sampling"]["physics"][name] for i in complete], dtype=float)
        solver.plot(complete, (memory - memory[0]) / 2**20, lw=2, label=label, color=color, ls=style)
    solver.set_ylabel("相对增量（MiB）")
    solver.set_xlabel("训练轮次")
    for ax in (free, solver):
        ax.legend(ncol=4, frameon=False, loc="lower right", bbox_to_anchor=(1.01, 1))
    fig.savefig(output, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot(args.run, args.output)
