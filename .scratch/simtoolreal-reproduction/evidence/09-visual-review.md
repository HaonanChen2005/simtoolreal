# Issue 09　部位掩码与回放目检

2026-12-17 至 2026-12-18。

在原始首帧标记整件工具。工具网格发布环绕图后，在第 0 帧标记握持部位和工作端。提示点文件记录所用图像的 SHA-256。新增 23 个组合均与解压后的官方首帧散列一致。部位掩码统计覆盖 120 个环绕视角。目检抽取第 0、30、60、90 帧。回放叠加完整 B 网格和可见工具的 SAM 2 掩码，因此手遮住的工具也会出现在网格轮廓里。本文中的轴向差异指两套位姿下工具局部 $+x$ 轴的夹角。绕轴旋转差来自两套位姿的相对旋转。本文注明使用的版本。最终 B 版本采用独立生成的手柄系，并复用 Issue 08 已验收的羊角锤。先前含官方网格刚体对齐的版本保留作对照。[提示点](../../../dextoolbench/prompts/issue09/) · [任务](../issues/09-official-set.md)

## 羊角锤

- `swing_side/b09-v1` 复用 Issue 08 验收的向下挥动网格和抓取框。横向演示的掩码与位姿从本次 RGB-D 独立生成。均匀抽查 9 帧，金属锤头和可见锤柄的轮廓都随动作移动。第 129 帧的 IoU 为 0.546，手遮住大段握柄。末帧 IoU 为 0.665，重叠区的深度绝对误差中位数为 $3.7\,\mathrm{mm}$。末段的羊角内凹形状仍有微小差异。[Issue 08](../issues/08-hammer-loop.md) · [横向回放](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_side/b09-v1/tracking/fp-01/reprojection.mp4) · [抽检图](../../../.cache/issue09/hammer-claw_hammer-swing_side-replay-b09-v1.png)

## 橡胶锤

- 加工 `swing_down/b09-v1` 时，以木柄为握持部位，以黑色圆柱为工作端。两个掩码各在 120/120 个视角非空。视角重叠最多 3 像素。抽检能看到两处材质边界与掩码一致。B 抓取框为 $259.4\times26.0\times41.8\,\mathrm{mm}$。官方规格为 $240\times30\times20\,\mathrm{mm}$。B 框绕工具轴转动约 $88^\circ$，框中心在最终工具系的 $x$ 坐标约为 $54.7\,\mathrm{mm}$。评估入口读取三个尺寸分量。框与工具坐标的这一差异会影响策略读到的各轴尺寸。[环绕](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_down/b09-v1/orbit/mesh_orbit.mp4) · [部位掩码抽检](../../../.cache/issue09/hammer-mallet_hammer-swing_down-parts-b09-v1.png) · [抓取框](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_down/b09-v1/mesh/grasp_box.json) · [官方尺寸](../../../dextoolbench/objects.py)
- `swing_down` 回放抽查第 0、150、465 帧。第 150 帧可见握柄在手两侧，网格轮廓越过遮挡它的手指。末帧锤头投影稍长于可见锤头。466 帧均有跟踪位姿，首帧、全序列中位数和末帧轮廓 IoU 分别为 0.838、0.631、0.635。B 与官方的 $+x$ 方向差中位数为 $1.91^\circ$，绕轴旋转差中位数为 $175.54^\circ$。圆柱锤头两端的外形接近，轮廓难以区分约 $180^\circ$ 的轴向旋转。[回放](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_down/b09-v1/tracking/fp-01/reprojection.mp4)
- `swing_side` 在第 212、265、318、425 帧都能看到 B 轮廓跟随锤头和可见木柄。B 与官方的 $+x$ 方向差中位数为 $3.16^\circ$，第 95 百分位为 $19.16^\circ$，绕轴旋转差中位数为 $177.32^\circ$。第 357 帧位置差最大，为 $82.8\,\mathrm{mm}$。将两组网格分别投回此帧。图中青色为掩码，橙色为 B 网格，紫色为官方网格。B 和官方与同一 B 掩码的 IoU 为 0.676 和 0.710。末帧位置差为 $56.2\,\mathrm{mm}$，两组 IoU 为 0.741 和 0.691。两帧中的锤头都与原画面大致重合。两组对手后方木柄的投影不同。该视角不足以确认被遮挡的手柄位置和三维工具原点，应保留位置差。[回放](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_side/b09-v1/tracking/fp-01/reprojection.mp4) · [重投影对照图](../../../.cache/issue09/mallet-side-comparison.png)

- 保留橡胶锤独立手柄系的 `b09-v2` 复跑后，两个方向的轮廓 IoU 中位数分别为 0.631 和 0.670，与先前对齐版本在千分位上一致。两组完整回放均已生成。[向下回放](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_down/b09-v2/tracking/fp-01/reprojection.mp4) · [横向回放](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_side/b09-v2/tracking/fp-01/reprojection.mp4)

## Sharpie 马克笔

- 从 `write_c/b09-v1` 重建。白色笔身为握持部位，黑色笔帽为工作端。人类演示第 300 帧中，黑色笔帽朝向并接触墙面。两种部位掩码均在 120/120 个视角非空，互相无重叠。B 的笔帽在环绕图中带有原画面未显示的凸缘。握持框为 $88.1\times30.8\times35.2\,\mathrm{mm}$，按表面点复核为 $78.1\times29.3\times33.4\,\mathrm{mm}$。最终工具系中的工作端方向接近 $+x$。框绕笔身轴转动约 $67^\circ$，中心沿 $x$ 偏移约 $-10.7\,\mathrm{mm}$。[环绕](../../../outputs/reproduction/B/derived/marker/sharpie_marker/write_c/b09-v1/orbit/mesh_orbit.mp4) · [部位掩码抽检](../../../.cache/issue09/marker-sharpie_marker-write_c-parts-b09-v1.png) · [抓取框](../../../outputs/reproduction/B/derived/marker/sharpie_marker/write_c/b09-v1/mesh/grasp_box.json)
- `write_c` 和 `draw_smile` 各抽查均匀分布的 9 帧。可见的白色笔身末端和黑帽附近轮廓始终随动作移动。`write_c` 末段的 B 网格沿笔帽两侧多出轮廓。手指覆盖的笔身越多，完整网格与可见掩码的重合率越低。`write_c` 与 `draw_smile` 的 $+x$ 方向差中位数分别为 $6.45^\circ$ 和 $5.31^\circ$，绕轴旋转差中位数分别为 $98.57^\circ$ 和 $130.93^\circ$。这些帧可用于检查笔身方向。轴对称外形和手指遮挡限制了对滚转角的判断。[write_c 回放](../../../outputs/reproduction/B/derived/marker/sharpie_marker/write_c/b09-v1/tracking/fp-01/reprojection.mp4) · [draw_smile 回放](../../../outputs/reproduction/B/derived/marker/sharpie_marker/draw_smile/b09-v1/tracking/fp-01/reprojection.mp4)

- 保留独立手柄系的 `b09-v2` 复跑后，`write_c` 与 `draw_smile` 的 IoU 中位数仍为 0.441 和 0.660。此前所见的笔帽形状、手指遮挡与笔身滚转限制仍适用。[write_c 回放](../../../outputs/reproduction/B/derived/marker/sharpie_marker/write_c/b09-v2/tracking/fp-01/reprojection.mp4) · [draw_smile 回放](../../../outputs/reproduction/B/derived/marker/sharpie_marker/draw_smile/b09-v2/tracking/fp-01/reprojection.mp4)

## 带手柄板擦

- `wipe_smile/b09-v1` 环绕图显示开口握柄、蓝色底座和黄色刷毛。握柄掩码在 93/120 个视角非空。工作端仅在 35/120 个视角非空，首帧只覆盖一条刷毛凸纹。从这些标签反投影的工作端中心相对握柄中心偏向一侧。用整组黄色刷毛点作目检对照，两个方向相差约 $32.5^\circ$。B 抓取框为 $100.6\times146.4\times76.7\,\mathrm{mm}$，显著大于官方握持区域 $90\times32\times10\,\mathrm{mm}$。保留此次部位分割和抓取框作为失败证据。[环绕](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v1/orbit/mesh_orbit.mp4) · [部位掩码抽检](../../../.cache/issue09/eraser-parts-review.png) · [抓取框](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v1/mesh/grasp_box.json)
- 原始网格在首帧可见轮廓上仍有重合。使用批大小 32 重试后，FoundationPose 保存 412/412 个位姿，轮廓 IoU 中位数为 0.666。目检第 0、300、411 帧，蓝色底座与黄色刷毛随画面移动。后段完整网格越过握柄前方的手指。此项证据验证了 v1 网格的跟踪，抓取框仍须更新。[回放](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v1/tracking/fp-01/reprojection.mp4) · [逐帧误差](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v1/tracking/fp-01/reprojection.json)

- `wipe_smile/b09-v2` 把工作端提示点移至连续的蓝色底座。工作端掩码在 120 个视角非空，握柄掩码在 93 个视角非空。抽检显示握柄掩码覆盖黑色弧形手柄。35 个视角中，工作端掩码也包括一部分手柄。第 114 个视角的重叠最大，为 19,352 像素。夹持区域仍过大，B 框为 $92.85\times87.29\times141.03\,\mathrm{mm}$，未采用该抓取框。[v2 掩码重叠抽检](../../../.cache/issue09/handle-eraser-v2-mask-overlap.png) · [v2 抓取框](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v2/mesh/grasp_box.json)
- `wipe_smile/b09-v3` 用第 0 个环绕视角的两个握持点限定手柄弧段。将两点投到第 100、130、160 帧，均位于握持手指附近。由于手指遮挡，端点是目检估计。两点反投影间距为 $88.08\,\mathrm{mm}$。过两点各作垂直于连线的平面裁去握柄掩码多出的两端。对工作端掩码，去除所有原始握柄掩码像素。保留两套原始掩码及裁剪参数。[握持区域目检图](../../../.cache/issue09/eraser-v2-grip-witness.png) · [v3 提示点](../../../dextoolbench/prompts/issue09/eraser/handle_eraser/wipe_smile.json)

- 实际裁剪结果中，93 个视角有可见握柄，120 个视角有可见底座。两组掩码在全部 120 个视角无重叠。抽检可见紫色夹持区位于黑色握柄中段，青色为蓝色底座。底部视角看不到握柄。深度点极值给出 $66.92\times81.19\times86.07\,\mathrm{mm}$ 的框，多视角支持的网格表面给出 $52.21\times42.59\times85.70\,\mathrm{mm}$。持握方向的长度在两种检查中大致一致，短轴的深度点极值对少量离群点敏感。[握持掩码](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v3/mesh/handle_masks/segment.json) · [抓取框](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v3/mesh/grasp_box.json)

![带手柄板擦 v3 的握持区和底座。依次为第 0、30、60、90 个视角。](09-handle-eraser-grip.png)

- `wipe_smile/b09-v3` 共生成 412 个跟踪位姿，逐帧筛查未标出失跟。首帧、整体中位数和末帧的轮廓 IoU 为 0.888、0.665、0.776。均匀抽查 9 帧，网格保留底座和刷毛的运动。握持时的主要轮廓差出现在手指覆住黑色手柄的位置。[v3 回放](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v3/tracking/fp-01/reprojection.mp4)

- 擦 C 的 `wipe_c/b09-v1` 复用笑脸任务的 `b09-v3` 网格和抓取框。452 帧均未触发失跟筛查，轮廓 IoU 中位数为 0.648。抽查 9 帧，蓝色底座和黄色刷毛在抬起后跟随画面。部分刷毛外缘的模型轮廓略大，黑色握柄在手指后方被遮挡。[工具来源](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_c/b09-v1/mesh_source.json) · [回放](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_c/b09-v1/tracking/fp-01/reprojection.mp4)

## Staples 马克笔

- 从 `write_c/b09-v1` 重建。原演示使用露出的笔尖书写，黑色笔帽留在笔身后方。环绕图保留了这两端的形状。白色笔身和细笔尖的掩码各在 120/120 个视角非空。最大重叠为 20 像素。抽检的 4 个视角均保留宽笔身与细笔尖的边界。B 框为 $95.5\times23.1\times23.0\,\mathrm{mm}$。官方尺寸为 $120\times18\times18\,\mathrm{mm}$。最终工具系中，笔尖方向与 $+x$ 对齐，框轴转动小于 $1^\circ$，框中心沿 $x$ 偏移约 $26.3\,\mathrm{mm}$。[环绕](../../../outputs/reproduction/B/derived/marker/staples_marker/write_c/b09-v1/orbit/mesh_orbit.mp4) · [部位掩码抽检](../../../.cache/issue09/marker-staples_marker-write_c-parts-b09-v1.png) · [抓取框](../../../outputs/reproduction/B/derived/marker/staples_marker/write_c/b09-v1/mesh/grasp_box.json)

- 两个任务各抽查 9 帧。笔帽、笔身和笔尖的投影随原画面移动。写 C 的第 386 帧和画笑脸的第 570 帧，掩码多出墙面上的笔迹。B 网格仍贴合笔身，所以笔迹会降低轮廓 IoU。手指遮挡笔尖时，投影显示完整尖端，掩码主要保留可见部分。[write_c 回放](../../../outputs/reproduction/B/derived/marker/staples_marker/write_c/b09-v1/tracking/fp-01/reprojection.mp4) · [draw_smile 回放](../../../outputs/reproduction/B/derived/marker/staples_marker/draw_smile/b09-v1/tracking/fp-01/reprojection.mp4)

## 平板擦

- `wipe_smile/b09-v1` 环绕图显示连续矩形外壳，表面没有独立手柄或分界。先观察原演示拾取时的握持位置，再用环绕深度和首帧网格位姿确定对应的轴端。第 0 个环绕视角中，画面下半段对应原始首帧中靠操作者的一端。分别在两端指定正负提示后，SAM 2 返回的握持掩码与提示不一致，流程停止。该版本保留网格和环绕结果，未发布抓取框。[环绕](../../../outputs/reproduction/B/derived/eraser/flat_eraser/wipe_smile/b09-v1/orbit/mesh_orbit.mp4) · [视角抽检](../../../.cache/issue09/eraser-flat_eraser-wipe_smile-orbit.png) · [失败日志](../../../.cache/issue09/b09-v1/eraser/flat_eraser/wipe_smile/parts-sam2-split-failure.log)
- 对连续壳体启用手工部位标注。SAM 2 先用两端正提示分割整个环绕目标。将两个提示点从第 0 个环绕视角反投影到米制网格。通过两点中点作分割平面，法线从握持端指向工作端。各视角将有效深度像素划入平面两侧。记录提示点、分割平面、整件掩码及各输出掩码的散列。CPU 复核用 120 张真实环绕深度图检查分区，两个部位无交叠，并覆盖全部输入的有效深度像素。该复核用渲染深度生成的前景作测试输入。实际结果仍使用 SAM 2 整件掩码。[平板擦提示点](../../../dextoolbench/prompts/issue09/eraser/flat_eraser/wipe_smile.json)
- 实际整件分割和手工平面均已运行，随后导出 `wipe_smile/b09-v1` 的独立手柄系与抓取框。120 个视角均有两个部位的有效深度，两组掩码无重叠，合并后恰好覆盖 SAM 2 前景中有效的深度像素。掩码和前景清单的散列均已复核。图中紫色为握持端，青色为工作端。B 抓取框为 $82.17\times35.69\times59.96\,\mathrm{mm}$。独立按表面点检查得到 $82.81\times34.37\times58.60\,\mathrm{mm}$。框中心为 $(-3.20,-0.06,-0.42)\,\mathrm{mm}$，工作端中心位于手柄系 $+x$ 方向。[平面及握持掩码清单](../../../outputs/reproduction/B/derived/eraser/flat_eraser/wipe_smile/b09-v1/mesh/handle_masks/segment.json) · [抓取框](../../../outputs/reproduction/B/derived/eraser/flat_eraser/wipe_smile/b09-v1/mesh/grasp_box.json)

![平板擦的握持端和工作端。依次为第 0、30、60、90 个视角。](09-flat-eraser-parts.png)

- 两个平板擦任务均抽查均匀分布的 9 帧。抬起前，轮廓 IoU 分别为 0.931（`wipe_smile`）和 0.916（`wipe_c`）。握住后，手指覆盖大部分壳体，可见末端仍随 B 轮廓运动。笑脸任务第 458 帧的 IoU 为 0.288，擦 C 第 516 帧为 0.325。两帧在有效重叠区的深度误差中位数分别为 $2.2\,\mathrm{mm}$ 和 $3.4\,\mathrm{mm}$。可见末端提供了跟踪证据。手指遮挡的部位和沿对称轴的旋转仍有不确定性。[wipe_smile 回放](../../../outputs/reproduction/B/derived/eraser/flat_eraser/wipe_smile/b09-v1/tracking/fp-01/reprojection.mp4) · [wipe_c 回放](../../../outputs/reproduction/B/derived/eraser/flat_eraser/wipe_c/b09-v1/tracking/fp-01/reprojection.mp4)

## 蓝色刷子

- `sweep_right/b09-v1` 在纹理烘焙时超过显存。使用 512 像素烘焙视角的 `b09-v2` 已完成网格和环绕。环绕视角显示完整的蓝色手柄、黑色刷毛底座和成排刷毛。握持提示点在蓝柄，工作端提示点在黑色刷毛底座。两组掩码均在 120/120 个视角非空，最多重叠 9 像素。握持掩码覆盖手柄及底部加宽的部分。抓取框为 $190.3\times40.2\times116.3\,\mathrm{mm}$，表面点复核为 $188.7\times36.6\times66.0\,\mathrm{mm}$。官方尺寸为 $120\times35\times20\,\mathrm{mm}$。B 网格完整长度为 $308.3\,\mathrm{mm}$，官方网格为 $299.7\,\mathrm{mm}$。抓取区域覆盖范围和短轴极值都会影响框尺寸。[v1 烘焙日志](../../../.cache/issue09/b09-v1/brush/blue_brush/sweep_right/vision.log) · [v2 环绕](../../../outputs/reproduction/B/derived/brush/blue_brush/sweep_right/b09-v2/orbit/mesh_orbit.mp4) · [掩码抽检](../../../.cache/issue09/brush-blue_brush-sweep_right-parts-b09-v2.png)

- `sweep_right/b09-v3` 以原始第 90、110、130、150 帧为握持区参照。将环绕首帧的提示点反投影到网格，再用 B 跟踪位姿投到原画面。第 130 和 150 帧中，手覆盖两点之间的把手。选定边界间距为 $97.92\,\mathrm{mm}$。v3 重新生成 SAM 2 掩码并裁剪，两个部位均在 120 个视角非空且无重叠。紫色握持掩码排除末端挂孔与靠刷毛的加宽部位。结果与离线试裁一致。深度点框为 $101.05\times46.27\times28.71\,\mathrm{mm}$，表面点复核为 $100.56\times44.93\times27.35\,\mathrm{mm}$。[握持提示点](../../../dextoolbench/prompts/issue09/brush/blue_brush/sweep_right.json) · [v3 掩码抽检](../../../.cache/issue09/brush-blue_brush-sweep_right-parts-b09-v3.png) · [v3 抓取框](../../../outputs/reproduction/B/derived/brush/blue_brush/sweep_right/b09-v3/mesh/grasp_box.json)

![原始第 90、110、130、150 帧中，各环绕标注点投回蓝色刷柄的位置。](09-blue-brush-grip.png)

- 两个任务均用 `sweep_right/b09-v3` 工具和抓取框。横向清扫、向前清扫的轮廓 IoU 中位数分别为 0.758、0.749，重叠区深度误差中位数分别为 $4.27\,\mathrm{mm}$、$5.09\,\mathrm{mm}$。逐任务抽查 9 帧，宽刷毛和黑色底座随摆动和清扫移动。第 265 个横向帧、第 285 个向前帧上，完整网格轮廓都补出了被手遮挡的柄段。[横向回放](../../../outputs/reproduction/B/derived/brush/blue_brush/sweep_right/b09-v3/tracking/fp-01/reprojection.mp4) · [向前回放](../../../outputs/reproduction/B/derived/brush/blue_brush/sweep_forward/b09-v2/tracking/fp-01/reprojection.mp4)

## 红色刷子

- `sweep_forward/b09-v1` 从原始演示重建。两个部位在 120/120 个视角非空，掩码没有重叠。握持掩码主要包住红黑色握柄，两次框尺寸检查相近。B 框为 $144.5\times37.3\times41.7\,\mathrm{mm}$，表面点复核为 $139.8\times36.4\times40.8\,\mathrm{mm}$。官方尺寸为 $100\times20\times15\,\mathrm{mm}$。侧视图在红色刷毛底座与黑色刷毛之间出现了原画面未见的孔隙。34 个碰撞凸体的表面采样点到视觉网格最近点的距离最大为 $12.5\,\mathrm{mm}$，保留该形状差异供接触评估复核。[环绕](../../../outputs/reproduction/B/derived/brush/red_brush/sweep_forward/b09-v1/orbit/mesh_orbit.mp4) · [掩码抽检](../../../.cache/issue09/brush-red_brush-sweep_forward-parts-b09-v1.png) · [碰撞体日志](../../../.cache/issue09/b09-v1/brush/red_brush/sweep_forward/parts.log)
- 向前清扫回放的 537 帧均未触发失跟筛查。抽查 9 帧，红色底座和可见握柄随原画面移动。第 201、268、402 和 536 帧的 B 轮廓超出可见刷毛边缘。轮廓 IoU 中位数为 0.652，重叠区深度误差中位数为 $12.89\,\mathrm{mm}$。刷毛接触边缘仍有可见的几何误差。[向前回放](../../../outputs/reproduction/B/derived/brush/red_brush/sweep_forward/b09-v1/tracking/fp-01/reprojection.mp4) · [回放抽检](../../../.cache/issue09/brush-red_brush-sweep_forward-replay-b09-v1.png)
- 横向清扫的 527 帧均未触发失跟筛查。轮廓 IoU 中位数为 0.620。抽查第 197、394、460、526 帧，B 网格保留刷头的整体运动。刷毛边缘相对原画面的偏差仍可见，第 394 帧的 B 轮廓在刷毛下方延伸到纸团。末帧重叠区深度误差中位数为 $20.5\,\mathrm{mm}$。[横向回放](../../../outputs/reproduction/B/derived/brush/red_brush/sweep_right/b09-v1/tracking/fp-01/reprojection.mp4) · [抽检](../../../.cache/issue09/brush-red_brush-sweep_right-replay-b09-v1.png)

## 平铲

- `serve_plate/b09-v1` 网格保留狭长手柄、矩形铲面和末端挂孔。最初用两套 SAM 2 标签分割部位。85/120 个视角里两组掩码有交叠，最多为 25,809 像素。第 90 个视角中，两组掩码均覆盖大部分平铲。握持框增大到 $289.84\times88.05\times23.93\,\mathrm{mm}$，接近整件工具。保留此轮分割供复核。[环绕](../../../outputs/reproduction/B/derived/spatula/flat_spatula/serve_plate/b09-v1/orbit/mesh_orbit.mp4) · [v1 掩码抽检](../../../.cache/issue09/spatula-flat_spatula-serve_plate-parts-b09-v1.png)
- `serve_plate/b09-v2` 从原始握持方式确认狭长柄为握持部位，在第 0 个环绕视角选取柄部和铲面的两个像素。以反投影后的中点作分割平面。第 0、30、90 个视角中，平面均经过柄与铲面的接合处。用实际环绕深度进行 CPU 试裁，120 帧均可分成两组无重叠的掩码，握持框估计为 $191.91\times28.11\times23.91\,\mathrm{mm}$。[试裁抽检](../../../.cache/issue09/spatula-plane-preview.png) · [提示点](../../../dextoolbench/prompts/issue09/spatula/flat_spatula/serve_plate.json)
- v2 的实际 SAM 2 前景与平面裁剪均已运行。两组掩码在全部 120 个视角非空且无重叠。抽查四个视角，分界通过柄部与矩形铲面间的肩部。B 握持框为 $191.91\times28.11\times23.91\,\mathrm{mm}$，表面点复核为 $191.60\times26.50\times22.57\,\mathrm{mm}$。官方握持框尺寸为 $200\times15\times7.5\,\mathrm{mm}$。8 个碰撞凸体的表面采样点到视觉网格的最近距离最大为 $5.6\,\mathrm{mm}$。[v2 分割图](../../../.cache/issue09/spatula-flat_spatula-serve_plate-parts-b09-v2.png) · [抓取框](../../../outputs/reproduction/B/derived/spatula/flat_spatula/serve_plate/b09-v2/mesh/grasp_box.json)

- 上盘任务抽查 9 帧时，黑色铲面大致跟随铲柄运动。第 170 帧的重叠区深度误差中位数为 $24.0\,\mathrm{mm}$，移近盘面后降低。全序列轮廓 IoU 中位数为 0.683。[上盘回放](../../../outputs/reproduction/B/derived/spatula/flat_spatula/serve_plate/b09-v2/tracking/fp-01/reprojection.mp4)
- 翻面任务观察到位姿错误。原始首帧中，黑色铲面与黑锅部分重叠，完整网格的方向已有明显差异。第 70 帧的轮廓 IoU 降至 0.198。第 141 和 211 帧的模型铲面相对原画面偏移，重叠区深度误差中位数分别为 $177.0\,\mathrm{mm}$ 和 $141.5\,\mathrm{mm}$。深度误差中位数达到 $100\,\mathrm{mm}$ 的帧共有 100 个，最早为第 126 帧，最晚为第 228 帧。第 137 帧最大，为 $225.8\,\mathrm{mm}$。后段可见铲面逐渐重新重合。默认失跟筛查未标出这些帧。该版本未通过回放目检。[翻面回放](../../../outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b09-v2/tracking/fp-01/reprojection.mp4) · [回放抽检](../../../.cache/issue09/spatula-flat_spatula-flip_over-replay-b09-v2.png)

- 翻面任务改从原始第 200 帧独立配准，再双向跟踪，生成 `b09-v3`。深度误差中位数至少 $100\,\mathrm{mm}$ 的帧从 100 个减至 20 个。第 101、117、137 帧仍存在可见位姿误差。网格将黑色铲板投成窄边，而原图及 SAM 2 掩码显示较宽的铲面。第 117、137 帧的铲面区域有大片蓝色深度残差，表示网格投影比实测表面更远。两帧的原始深度减去模型光轴深度的中位数约为 $-106\,\mathrm{mm}$ 和 $-83\,\mathrm{mm}$。第 211、352 帧的可见铲面已重新重合。[v3 回放](../../../outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b09-v3/tracking/fp-01/reprojection.mp4) · [深度残差抽检](09-flat-flip-residual.png)
![平铲翻面 v3 的第 101、117、137、211、352 帧。上排叠加可见掩码和网格轮廓。中排显示掩码内的原始深度。下排显示重叠区域的深度残差。蓝色表示网格比原始表面远至少 100 mm，绿色表示绝对误差小于 30 mm。](09-flat-flip-residual.png)

- 继续查找较早的配准帧。第 140 帧中，铲面、细柄露出部分和柄的末端均可见。铲面核心的有效深度占 90.9%，第 5 和第 95 百分位为 $772\,\mathrm{mm}$ 和 $835\,\mathrm{mm}$。第 147 和 152 帧的铲面区域中还出现超过 $1.3\,\mathrm{m}$ 的远处深度点。第 140 帧可用于独立复配准。[候选帧](../../../.cache/issue09/flat-flip-early-candidate.png)

- `b09-v4` 从第 140 帧重新配准并使用四次跟踪细化。565 帧中有 127 帧的重叠区深度误差中位数超过 $100\,\mathrm{mm}$，全序列帧中位数为 $32.0\,\mathrm{mm}$，最大为 $246.1\,\mathrm{mm}$。较早的锚帧没有修复这段铲面错误。保留此次尝试供复查。[v4 回放](../../../outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b09-v4/tracking/fp-01/reprojection.mp4)

- `b09-v5` 在第 140 帧用 B 掩码与深度对 24 个候选位姿重新排序，选用评分模型排序中索引 3 的候选，索引从 0 起。双向跟踪所得第 0 帧的轮廓 IoU 为 0.720。全序列轮廓 IoU 中位数为 0.237，137 帧的重叠区深度误差中位数超过 $100\,\mathrm{mm}$。第 211、282、352、493 和 564 帧仍可见网格把宽铲面投成窄边。保留此次尝试供复查。[v5 回放](../../../outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b09-v5/tracking/fp-01/reprojection.mp4) · [抽检](../../../.cache/issue09/spatula-flat_spatula-flip_over-replay-b09-v5.png)

- `b09-v6` 改从原始第 352 帧配准，以 B 掩码和深度重新排序 24 个位姿候选。首帧和后半段轮廓重合改善。第 141 帧中，B 网格仍将宽铲面投成窄条，重叠区深度误差中位数为 $110.1\,\mathrm{mm}$。有 20 帧的误差中位数超过 $100\,\mathrm{mm}$，最大为 $147.5\,\mathrm{mm}$。最终保留 `b09-v3` 作对照，翻面轨迹仍未通过目检。[v6 回放](../../../outputs/reproduction/B/derived/spatula/flat_spatula/flip_over/b09-v6/tracking/fp-01/reprojection.mp4) · [抽检](../../../.cache/issue09/spatula-flat_spatula-flip_over-replay-b09-v6.png)

## 勺形铲

- `serve_plate/b09-v1` 从原始演示重建。抽查首帧、抬起帧和末帧，整件掩码只覆盖勺形铲，邻近的黑锅和白盘未进入这几帧的掩码。环绕图保留宽勺面、较细的弯颈与带蓝色标记的粗柄。握持掩码覆盖黑色粗柄，工作端掩码包括勺面及弯颈。两组掩码均在 120 个视角非空且互不重叠。B 框为 $75.00\times32.94\times31.99\,\mathrm{mm}$，表面复核为 $65.31\times31.54\times30.62\,\mathrm{mm}$。官方尺寸为 $120\times20\times20\,\mathrm{mm}$。[原图掩码抽检](../../../.cache/issue09/spoon-first-mask.png) · [环绕](../../../outputs/reproduction/B/derived/spatula/spoon_spatula/serve_plate/b09-v1/orbit/mesh_orbit.mp4) · [部位掩码](../../../.cache/issue09/spatula-spoon_spatula-serve_plate-parts-b09-v1.png)
- 上盘任务抽检 9 帧。第 229、306 和 613 帧中，勺面及弯颈与可见轮廓大致重合。第 459、536 帧的 SAM 2 掩码包含被勺托起的红色物体边缘。模型轮廓还会经过遮挡握柄的手。全序列轮廓 IoU 中位数为 0.473，重叠区深度误差中位数为 $9.44\,\mathrm{mm}$。这些局部差异会影响对勺面接触位置的判断。[上盘回放](../../../outputs/reproduction/B/derived/spatula/spoon_spatula/serve_plate/b09-v1/tracking/fp-01/reprojection.mp4) · [抽检](../../../.cache/issue09/spatula-spoon_spatula-serve_plate-replay-b09-v1.png)
- 翻面任务 `b09-v1` 在勺面接近黑锅时出现明显失跟，随后模型一度沿锅柄偏离手中的勺。第 395 帧轮廓 IoU 为 0.062，深度误差中位数 $118.8\,\mathrm{mm}$。第 461 帧网格与工具掩码没有重叠。共 64 帧触发失跟筛查。重新选择第 442 帧配准。此时勺面离锅，勺面和细颈、蓝色柄圈均可见。整件掩码内 87.6% 像素有深度，勺面核心 90.3%，可见柄尾 94.4%。[v1 翻面回放](../../../outputs/reproduction/B/derived/spatula/spoon_spatula/flip_over/b09-v1/tracking/fp-01/reprojection.mp4) · [配准候选帧](../../../.cache/issue09/spoon-flip-late-witness.png)
- `flip_over/b09-v2` 采用第 442 帧独立配准，并双向跟踪。528 帧均未触发失跟筛查。轮廓 IoU 中位数为 0.717，重叠区深度误差中位数为 $8.43\,\mathrm{mm}$，逐帧误差中位数最大为 $21.27\,\mathrm{mm}$。检查 v1 出现偏离的第 395、461、527 帧，v2 的勺面和弯颈仍覆盖实物。握柄受手指遮挡，勺面边缘仍有局部轮廓偏差。[v2 翻面回放](../../../outputs/reproduction/B/derived/spatula/spoon_spatula/flip_over/b09-v2/tracking/fp-01/reprojection.mp4) · [抽检](../../../.cache/issue09/spatula-spoon_spatula-flip_over-replay-b09-v2.png)

## 长螺丝刀

- 原始水平旋转首帧的柄正面为黄黑色。第 230 帧翻出红橙色侧面，与垂直旋转首帧中可见颜色一致。两次演示中的圆形尾帽与金属箍外形也相符。B 环绕图保留握柄和细金属杆。纹理主要来自首帧可见的一侧，旋转中颜色变化的匹配仍有限。整件掩码抽查第 0、150、230 帧均覆盖金属杆。[原始掩码抽检](../../../.cache/issue09/long-screwdriver-mask.png) · [环绕](../../../outputs/reproduction/B/derived/screwdriver/long_screwdriver/spin_horizontal/b09-v1/orbit/mesh_orbit.mp4)
- `spin_horizontal/b09-v1` 的握柄、金属杆掩码均在 120/120 个视角非空，最大重叠为 1 像素。抽查 4 个视角，握持掩码包住主要手柄面，工作端掩码沿金属杆。B 握持框为 $134.02\times41.55\times45.68\,\mathrm{mm}$，表面点复核为 $121.83\times40.42\times44.51\,\mathrm{mm}$。官方握持尺寸为 $100\times30\times30\,\mathrm{mm}$。[掩码抽检](../../../.cache/issue09/screwdriver-long_screwdriver-spin_horizontal-parts-b09-v1.png) · [抓取框](../../../outputs/reproduction/B/derived/screwdriver/long_screwdriver/spin_horizontal/b09-v1/mesh/grasp_box.json)
- 垂直旋转的 1,177 帧均未触发失跟筛查。原始第 882 帧露出黄色柄面，第 1,176 帧露出红色柄面。9 个回放抽检点中，细金属杆跟随可见原件旋转。轮廓 IoU 中位数为 0.733，重叠区深度误差中位数为 $3.19\,\mathrm{mm}$。部分握柄截面与模型仍有差异。反光细杆和补全纹理限制了滚转角判断。[垂直回放](../../../outputs/reproduction/B/derived/screwdriver/long_screwdriver/spin_vertical/b09-v1/tracking/fp-01/reprojection.mp4) · [回放抽检](../../../.cache/issue09/screwdriver-long_screwdriver-spin_vertical-replay-b09-v1.png)
- 水平旋转共 419 帧，未触发失跟筛查。九帧抽检中，细金属杆自起始至末帧跟随原画面。第 156、261、418 帧的完整网格显示了手指遮挡的柄后端。若干视角中，B 把柄比可见原件略宽。轮廓 IoU 中位数为 0.550，重叠区深度误差中位数为 $8.07\,\mathrm{mm}$，逐帧误差中位数最大为 $37.14\,\mathrm{mm}$。[水平回放](../../../outputs/reproduction/B/derived/screwdriver/long_screwdriver/spin_horizontal/b09-v1/tracking/fp-01/reprojection.mp4) · [回放抽检](../../../.cache/issue09/screwdriver-long_screwdriver-spin_horizontal-replay-b09-v1.png)

## 短螺丝刀

- `spin_horizontal/b09-v1` 环绕图显示黑红色短柄和完整的细金属杆。四个抽检视角均能看到握柄与金属杆分开。两组掩码均在 120 个视角非空，最大重叠为 6 像素。B 抓取框为 $112.09\times53.32\times50.12\,\mathrm{mm}$，表面点复核为 $114.40\times52.02\times48.88\,\mathrm{mm}$。官方抓取框为 $70\times35\times35\,\mathrm{mm}$。完整 B 网格长度为 $217.56\,\mathrm{mm}$，宽度约 $52.02\,\mathrm{mm}$。官方网格为 $189.62\,\mathrm{mm}$ 长、$35.30\,\mathrm{mm}$ 宽。B 的粗柄在独立表面检查中也较宽。48 个碰撞凸体的表面采样点到视觉网格的最近距离最大为 $6.3\,\mathrm{mm}$。[环绕](../../../outputs/reproduction/B/derived/screwdriver/short_screwdriver/spin_horizontal/b09-v1/orbit/mesh_orbit.mp4) · [掩码抽检](../../../.cache/issue09/screwdriver-short_screwdriver-spin_horizontal-parts-b09-v1.png) · [抓取框](../../../outputs/reproduction/B/derived/screwdriver/short_screwdriver/spin_horizontal/b09-v1/mesh/grasp_box.json)
- 水平旋转 492 帧，垂直旋转 861 帧，均未触发失跟筛查。两组轮廓 IoU 中位数为 0.557 和 0.606，重叠区深度误差中位数为 $4.05\,\mathrm{mm}$ 和 $2.67\,\mathrm{mm}$。各抽查 9 帧。水平回放中可见金属杆随原画面转动，B 粗柄轮廓通常略宽。垂直回放后半段的可见粗柄和红色尾帽随旋转移动。第 430、537、860 帧的金属杆多被手指遮挡，轮廓可见证据主要来自握柄。[水平回放](../../../outputs/reproduction/B/derived/screwdriver/short_screwdriver/spin_horizontal/b09-v1/tracking/fp-01/reprojection.mp4) · [垂直回放](../../../outputs/reproduction/B/derived/screwdriver/short_screwdriver/spin_vertical/b09-v1/tracking/fp-01/reprojection.mp4)
