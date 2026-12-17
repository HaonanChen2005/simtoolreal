"""Draw the observed per-frame timing and the early goal decisions from two #23 reports."""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

from dextoolbench.eval_inputs import InputFile

mpl.use("Agg")
from matplotlib import pyplot as plt

mpl.rcParams.update(
    {
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a0acb2",
        "text.color": "#183344",
        "axes.labelcolor": "#183344",
        "xtick.color": "#405c69",
        "ytick.color": "#405c69",
        "axes.unicode_minus": False,
    }
)
fig, panels = plt.subplots(2, 2, figsize=(12, 6.2), height_ratios=(1, 1.25))
fig.subplots_adjust(left=0.075, bottom=0.115, right=0.977, top=0.83, hspace=0.6, wspace=0.17)
fig.text(0.075, 0.943, "Sim2Sim  ·  第 10 轮诊断", fontsize=17, weight="bold")
fig.text(0.075, 0.89, "上图显示最初 11 帧的当前目标距离。下图显示完整回合的指令时延。", color="#405c69")
colors = ("#006e78", "#627fc3")
for column, (slug, title) in enumerate((("hammer", "羊角锤 · 向下挥动"), ("eraser", "带柄板擦 · 擦除笑脸"))):
    audit = json.loads(Path(__file__).with_name(f"23-{slug}.json").read_text())
    data = json.loads(InputFile.verify(audit["source"]["task"]).read_text())
    frames = data["steps"]
    upper, lower = panels[:, column]
    upper.set_title(title, loc="left", fontsize=12, fontweight="bold")
    for goal in {s["goal_index"] for s in frames[:11]}:
        early = [(i, 1000 * s["distance_m"]) for i, s in enumerate(frames[:11]) if s["goal_index"] == goal]
        x, distance = zip(*early, strict=True)
        upper.plot(x, distance, marker="o", color=colors[goal - 1], linewidth=2, label=f"目标 {goal}")
    upper.axhspan(0, 15, color="#e3f2e3")
    upper.axhline(15, color="#58833d", ls="--", lw=1)
    upper.text(9.9, 2, "到达区间", ha="right", color="#416530", fontsize=9)
    upper.set(
        xlim=(-0.25, 10.2),
        ylim=(0, 120),
        xticks=np.arange(11),
        yticks=(0, 15, 40, 80, 120),
        xlabel="帧号（第 0 帧为预热后）",
    )
    if column == 0:
        upper.text(9.9, 90, "目标 1", ha="right", color=colors[0])
    else:
        upper.text(9.9, 71, "目标 2", ha="right", color=colors[1])
        upper.annotate(
            "到达目标 1",
            xy=(0, 1000 * frames[0]["distance_m"]),
            xytext=(1.8, 29),
            arrowprops={"arrowstyle": "->", "color": colors[0]},
            color=colors[0],
        )
    start = np.array([s["start_ns"] for s in frames[:-1]])
    receive = (np.array([c["received_ns"] for c in data["accepted"]]) - start) / 1e6
    latency = (np.array([s["applied_ns"] for s in frames[:-1]]) - start) / 1e6
    late = np.flatnonzero(latency > 1000 / 60)
    lower.plot(receive, color="#8a9fad", linewidth=0.85, label="指令接收")
    lower.plot(latency, color=colors[0], linewidth=0.9, label="目标读回")
    lower.axhline(1000 / 60, color="#cf5726", ls="--", lw=1)
    lower.scatter(late, latency[late], color="#cf5726", s=16, label=f"超过 16.67 ms（{len(late)} 次）")
    lower.set(xlim=(0, 600), ylim=(5, 26), xlabel="策略步编号", yticks=(5, 10, 15, 20, 25))
    lower.legend(loc="upper right", frameon=False, ncol=3, fontsize=9, columnspacing=1, handletextpad=0.4)
    for panel in (upper, lower):
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#d9e2e7", lw=0.7)
panels[0, 0].set_ylabel("最大关键点距离（mm）")
panels[1, 0].set_ylabel("采样后的时延（ms）")
with Path(sys.argv[1]).open("xb") as output:
    fig.savefig(output, format="png", dpi=145)
