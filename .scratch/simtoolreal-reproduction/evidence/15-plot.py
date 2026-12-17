"""Plot the two verified Gym traces and the screwdriver release at 60 Hz."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK, GREY, GREEN, BLUE, RED = "#22282d", "#58666e", "#00806e", "#2664ae", "#b4412e"


def plot(eraser, driver, path):
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", "Noto Sans CJK JP"], "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#c7ced3", "axes.labelcolor": GREY, "text.color": INK,
        "xtick.color": GREY, "ytick.color": GREY, "xtick.major.size": 0, "ytick.major.size": 0,
    })
    fig = plt.figure(figsize=(12, 7.7))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.72, 1), left=0.065, right=0.97, bottom=0.10, top=0.82, wspace=0.21)
    left = grid[0].subgridspec(5, 1, hspace=0.50).subplots(sharex=True)
    right = grid[1].subgridspec(3, 1, hspace=0.36).subplots(sharex=True)
    assert isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
    fig.text(0.065, 0.94, "抓取回放中的奖励变化", fontsize=19, weight="bold")
    fig.text(0.065, 0.895, "两段动作均在 PhysX 中重放，每秒记录 60 次。抬升的单次奖励单独标注。", color=GREY)
    fig.legend([Line2D([], [], color=c, lw=2) for c in (GREEN, BLUE)], ["板擦", "螺丝刀"],
               loc="upper right", bbox_to_anchor=(0.98, 0.975), ncol=2, frameon=False)
    labels = ["工具高度（mm）", "指尖接近奖励", "连续抬升奖励", "关键点跟踪奖励", "手臂和手指的速度惩罚之和"]
    release_start = np.flatnonzero(driver["phase"] == "release")[0]
    for ax, title in zip(left, labels, strict=True):
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(axis="y", color="#e1e5e8", lw=0.6)
        ax.set_xlim(0, len(driver["tool"]) - 1)
        ax.axvspan(release_start, len(driver["tool"]) - 1, color=BLUE, alpha=0.06)
    for trace, color, style in ((eraser, GREEN, "-"), (driver, BLUE, "--")):
        values = (trace["tool"][:, 2] * 1000, trace["fingertip_delta_rew"], trace["lifting_rew"],
                  trace["keypoint_rew"], trace["kuka_actions_penalty"] + trace["hand_actions_penalty"])
        for ax, y in zip(left, values, strict=True):
            ax.plot(y, color=color, lw=1.5, linestyle=style)
    left[0].axhline(660, color=GREY, linewidth=0.8, linestyle=":")
    left[0].text(10, 675, "超过 660 mm 时奖励 300 分", color=GREY)
    left[0].set_yticks([550, 660, 770])
    left[1].set_yticks([0, 0.10, 0.20])
    left[2].set_yticks([0, 1.5, 3])
    left[3].set_yticks([0, 0.2, 0.4])
    left[4].set_yticks([-0.02, -0.01, 0])
    left[4].set_xlabel("采样序号（从 0 开始）")

    normal = np.linalg.norm(driver["normal"][:, 1:], axis=2).max(axis=1)
    last = np.flatnonzero(normal > 0)[-1]
    kp = driver["keypoint_rew"]
    end = np.flatnonzero(kp > 0)[-1]
    for ax, title in zip(right, ("螺丝刀松手阶段的高度（mm）", "各连杆接触法向力的最大值（N）", "每步关键点跟踪奖励"), strict=True):
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(axis="y", color="#e1e5e8", lw=0.6)
        ax.set_xlim(1035, 1074)
        ax.axvspan(last + 0.5, end + 0.5, color=RED, alpha=0.08)
    right[0].plot(driver["tool"][:, 2] * 1000, color=BLUE, lw=1.8)
    right[1].plot(normal, color=BLUE, lw=1.8)
    right[1].text(1036, 0.25, f"序号 {last} 后读数为零", color=RED, fontsize=9)
    ts = np.arange(1035, 1075)
    right[2].bar(ts, kp[ts], width=0.8, color=np.where(ts <= last, BLUE, RED))
    right[2].text(1036, 0.31, f"红色 {end - last} 步合计\n{kp[last+1:].sum():.3f} 分", color=RED)
    right[2].set_xticks([1035, 1045, 1055, 1063, 1074])
    right[2].set_xlabel("采样序号（松手阶段局部放大）")
    with path.open("xb") as stream:
        fig.savefig(stream, dpi=145, format="png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("eraser", "screwdriver", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.eraser / "replay.npz") as eraser, np.load(args.screwdriver / "replay.npz") as driver:
        plot(eraser, driver, args.output)
