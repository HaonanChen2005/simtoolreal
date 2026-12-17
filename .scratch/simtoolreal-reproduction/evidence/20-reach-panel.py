"""Draw one 24-task panel from the geometry audit. No scoring or policy selection."""

import json

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

TOOLS = {
    "claw_hammer": "羊角锤",
    "mallet_hammer": "双面锤",
    "sharpie_marker": "Sharpie 笔",
    "staples_marker": "Staples 笔",
    "flat_eraser": "平板擦",
    "handle_eraser": "带柄板擦",
    "blue_brush": "蓝刷",
    "red_brush": "红刷",
    "flat_spatula": "平锅铲",
    "spoon_spatula": "勺形锅铲",
    "short_screwdriver": "短螺丝刀",
    "long_screwdriver": "长螺丝刀",
}
TASKS = {
    "swing_down": "向下挥",
    "swing_side": "侧挥",
    "draw_smile": "画笑脸",
    "write_c": "写 C",
    "wipe_smile": "擦笑脸",
    "wipe_c": "擦 C",
    "sweep_forward": "向前扫",
    "sweep_right": "向右扫",
    "serve_plate": "装盘",
    "flip_over": "翻面",
    "spin_vertical": "竖直旋转",
    "spin_horizontal": "水平旋转",
}


def draw_panel(rows, plans, report, path):
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    ink, muted, teal, blue, orange = "#233748", "#556b7b", "#007b72", "#4867a8", "#b75423"
    fig = Figure(figsize=(13, 11.2), facecolor="white")
    FigureCanvasAgg(fig)
    left, middle, right = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.15, 1, 1]})
    fig.subplots_adjust(left=0.182, bottom=0.105, right=0.949, top=0.818, wspace=0.19)

    def text(x, y, label, size=10, color=ink):
        fig.text(x, y, label, fontproperties=font, fontsize=size, color=color)

    names = [p["run_id"] for p in plans]
    latest = names[-1]
    epoch = plans[-1]["policy"]["epoch"]
    y = np.arange(len(rows))

    def column(field, run=latest):
        return np.asarray([r[run + "_" + field] for r in rows], float)

    share = 100 * column("overlap_steps") / (column("n") - 1)
    pinch = 100 * column("thumb_plus_other_steps") / (column("n") - 1)
    moved = column("max_xy_from_1s_m") * 1000
    reasons = [report["tasks"][r["task"]]["trials"][0]["termination_reason"] for r in rows]
    text(0.046, 0.945, "左手与工具的间距、碰撞体相交和工具位移", 19)
    text(
        0.047,
        0.906,
        f"M6S / Wuji  ·  DexToolBench  ·  每项一次  ·  中图和右图取第 {epoch} 轮  ·  不计零动作预热",
        11,
        muted,
    )
    for ax, label in zip(
        (left, middle, right),
        ("手臂及手与工具的最小间距（mm）", "碰撞体相交的帧占比（%）", "工具原点最大水平位移（mm）"),
        strict=True,
    ):
        ax.set_ylim(23.7, -0.7)
        ax.set_yticks([])
        for i in (4, 12, 20):
            ax.axhspan(i - 0.5, i + 3.5, color="#f2f6f8", zorder=-3)
        for i in (4, 8, 12, 16, 20):
            ax.axhline(i - 0.5, color="#cfdae0", lw=0.7)
        ax.set_title(label, fontproperties=font, fontsize=11, pad=30, color=ink, loc="left")
        ax.grid(axis="x", color="#dce5eb", lw=0.6, zorder=-2)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=6, colors=muted, labelsize=9)
    for i, row in enumerate(rows):
        _, tool, task = row["task"].split("/")
        left.text(
            -0.045,
            i,
            TOOLS[tool] + "   " + TASKS[task],
            transform=left.get_yaxis_transform(),
            ha="right",
            va="center",
            fontproperties=font,
            fontsize=9.5,
            color=ink,
        )
    left.set_xlim(-5, 210)
    left.set_xticks([0, 50, 100, 150, 200])
    for j, p in enumerate(plans):
        offset = (j - (len(plans) - 1) / 2) * 0.19
        color = teal if j == len(plans) - 1 else (muted, blue)[j % 2]
        left.scatter(
            column("surface_gap_after_m", p["run_id"]) * 1000,
            y + offset,
            s=16,
            marker="o" if j == len(plans) - 1 else ("|", "x")[j % 2],
            color=color,
            linewidth=1.2,
            label=f"第 {p['policy']['epoch']} 轮",
            zorder=2,
        )
    labels = {}
    for i, gap in enumerate(column("surface_gap_after_m") * 1000):
        if 0 < gap < 10:
            label = f"{gap:.2f}" if gap >= 0.005 else "<0.01"
            labels[rows[i]["task"]] = label
            left.text(gap + 5, i + offset, label, va="center", fontsize=8.5, color=teal)
    left.legend(
        loc="lower left",
        bbox_to_anchor=(-0.045, 1.002),
        ncol=len(plans),
        prop=font.copy(),
        frameon=False,
        borderpad=0,
        handletextpad=0.12,
        columnspacing=0.55,
    )
    middle.set_xlim(0, 107)
    middle.set_xticks([0, 25, 50, 75, 100])
    middle.barh(y, share, color="#89bdb7", height=0.5)
    middle.barh(y, pinch, color=teal, height=0.5)
    middle.text(
        0,
        1.013,
        "深色表示拇指和其他手指同时与工具相交",
        fontproperties=font,
        fontsize=8.5,
        color=teal,
        transform=middle.transAxes,
    )
    right.text(
        0,
        1.013,
        "以第 60 步为起点，橙色表示工具掉落",
        fontproperties=font,
        fontsize=8.5,
        color=muted,
        transform=right.transAxes,
    )
    xmax = max(50.0, np.ceil(np.nanmax(moved) / 50) * 50)
    right.set_xlim(0, xmax * 1.15)
    right.set_xticks(np.linspace(0, xmax, 5))
    right.barh(y, moved, color=[orange if "fall" in reason else blue for reason in reasons], height=0.5)
    for i in y:
        middle.text(share[i] + 1.7, i, f"{share[i]:.1f}", va="center", fontsize=8.2, color=ink)
        if np.isfinite(moved[i]):
            right.text(moved[i] + xmax * 0.022, i, f"{moved[i]:.1f}", va="center", fontsize=8.2, color=ink)
    text(
        0.047,
        0.046,
        "以保存的关节角和工具位姿重建碰撞体。几何相交不能单独证明接触力、抓取或抬升。水平位移是相对第 60 步的最大直线距离。",
        9,
        muted,
    )
    meta = {
        "tasks": len(rows),
        "runs": names,
        "last_overlap_tasks": int(np.sum(share > 0)),
        "small_gap_mm": labels,
        "last_trials": report["overall"]["measured"],
    }
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160, metadata={"Description": json.dumps(meta)})
