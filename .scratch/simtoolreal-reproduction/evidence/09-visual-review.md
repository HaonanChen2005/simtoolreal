# Issue 09　部位掩码与回放目检

在原始首帧标记整件工具。工具网格发布环绕图后，在第 0 帧标记握持部位和工作端。提示点文件记录所用图像的 SHA-256。新增 23 个组合均与解压后的官方首帧散列一致。部位掩码统计覆盖 120 个环绕视角。目检抽取第 0、30、60、90 帧。回放叠加完整 B 网格和可见工具的 SAM 2 掩码，因此手遮住的工具也会出现在网格轮廓里。本文中的轴向差异指两套位姿下工具局部 $+x$ 轴的夹角。绕轴旋转差来自两套位姿的相对旋转。本文注明使用的版本。最终 B 版本采用独立生成的手柄系，并复用 Issue 08 已验收的羊角锤。先前含官方网格刚体对齐的版本保留作对照。[提示点](../../../dextoolbench/prompts/issue09/) · [任务](../issues/09-official-set.md)

## 羊角锤

- `swing_side/b09-v1` 复用 Issue 08 验收的向下挥动网格和抓取框。横向演示的掩码与位姿从本次 RGB-D 独立生成。均匀抽查 9 帧，金属锤头和可见锤柄的轮廓都随动作移动。第 129 帧的 IoU 为 0.546，手遮住大段握柄。末帧 IoU 为 0.665，重叠区的深度绝对误差中位数为 $3.7\,\mathrm{mm}$。末段的羊角内凹形状仍有微小差异。[Issue 08](../issues/08-hammer-loop.md) · [横向回放](../../../outputs/reproduction/B/derived/hammer/claw_hammer/swing_side/b09-v1/tracking/fp-01/reprojection.mp4) · [抽检图](../../../.cache/issue09/hammer-claw_hammer-swing_side-replay-b09-v1.png)

## 橡胶锤

- 加工 `swing_down/b09-v1` 时，以木柄为握持部位，以黑色圆柱为工作端。两个掩码各在 120/120 个视角非空。视角重叠最多 3 像素。抽检能看到两处材质边界与掩码一致。B 抓取框为 $259.4\times26.0\times41.8\,\mathrm{mm}$。官方规格为 $240\times30\times20\,\mathrm{mm}$。B 框绕工具轴转动约 $88^\circ$，框中心在最终工具系的 $x$ 坐标约为 $54.7\,\mathrm{mm}$。评估入口读取三个尺寸分量。框与工具坐标的这一差异会影响策略读到的各轴尺寸。[环绕](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_down/b09-v1/orbit/mesh_orbit.mp4) · [部位掩码抽检](../../../.cache/issue09/hammer-mallet_hammer-swing_down-parts-b09-v1.png) · [抓取框](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_down/b09-v1/mesh/grasp_box.json) · [官方尺寸](../../../dextoolbench/objects.py)
- `swing_down` 回放抽查第 0、150、465 帧。第 150 帧可见握柄在手两侧，网格轮廓越过遮挡它的手指。末帧锤头投影稍长于可见锤头。466 帧均有跟踪位姿，首帧、全序列中位数和末帧轮廓 IoU 分别为 0.838、0.631、0.635。B 与官方的 $+x$ 方向差中位数为 $1.91^\circ$，绕轴旋转差中位数为 $175.54^\circ$。圆柱锤头两端的外形接近，轮廓难以区分约 $180^\circ$ 的轴向旋转。[回放](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_down/b09-v1/tracking/fp-01/reprojection.mp4)
- `swing_side` 在第 212、265、318、425 帧都能看到 B 轮廓跟随锤头和可见木柄。B 与官方的 $+x$ 方向差中位数为 $3.16^\circ$，第 95 百分位为 $19.16^\circ$，绕轴旋转差中位数为 $177.32^\circ$。第 357 帧位置差最大，为 $82.8\,\mathrm{mm}$。将两组网格分别投回此帧。图中青色为掩码，橙色为 B 网格，紫色为官方网格。B 和官方与同一 B 掩码的 IoU 为 0.676 和 0.710。末帧位置差为 $56.2\,\mathrm{mm}$，两组 IoU 为 0.741 和 0.691。两帧中的锤头都与原画面大致重合。两组对手后方木柄的投影不同。该视角不足以确认被遮挡的手柄位置和三维工具原点，应保留位置差。[回放](../../../outputs/reproduction/B/derived/hammer/mallet_hammer/swing_side/b09-v1/tracking/fp-01/reprojection.mp4) · [重投影对照图](../../../.cache/issue09/mallet-side-comparison.png)

## Sharpie 马克笔

- 从 `write_c/b09-v1` 重建。白色笔身为握持部位，黑色笔帽为工作端。人类演示第 300 帧中，黑色笔帽朝向并接触墙面。两种部位掩码均在 120/120 个视角非空，互相无重叠。B 的笔帽在环绕图中带有原画面未显示的凸缘。握持框为 $88.1\times30.8\times35.2\,\mathrm{mm}$，按表面点复核为 $78.1\times29.3\times33.4\,\mathrm{mm}$。最终工具系中的工作端方向接近 $+x$。框绕笔身轴转动约 $67^\circ$，中心沿 $x$ 偏移约 $-10.7\,\mathrm{mm}$。[环绕](../../../outputs/reproduction/B/derived/marker/sharpie_marker/write_c/b09-v1/orbit/mesh_orbit.mp4) · [部位掩码抽检](../../../.cache/issue09/marker-sharpie_marker-write_c-parts-b09-v1.png) · [抓取框](../../../outputs/reproduction/B/derived/marker/sharpie_marker/write_c/b09-v1/mesh/grasp_box.json)
- `write_c` 和 `draw_smile` 各抽查均匀分布的 9 帧。可见的白色笔身末端和黑帽附近轮廓始终随动作移动。`write_c` 末段的 B 网格沿笔帽两侧多出轮廓。手指覆盖的笔身越多，完整网格与可见掩码的重合率越低。`write_c` 与 `draw_smile` 的 $+x$ 方向差中位数分别为 $6.45^\circ$ 和 $5.31^\circ$，绕轴旋转差中位数分别为 $98.57^\circ$ 和 $130.93^\circ$。这些帧可用于检查笔身方向。轴对称外形和手指遮挡限制了对滚转角的判断。[write_c 回放](../../../outputs/reproduction/B/derived/marker/sharpie_marker/write_c/b09-v1/tracking/fp-01/reprojection.mp4) · [draw_smile 回放](../../../outputs/reproduction/B/derived/marker/sharpie_marker/draw_smile/b09-v1/tracking/fp-01/reprojection.mp4)

## 带手柄板擦

- `wipe_smile/b09-v1` 环绕图显示开口握柄、蓝色底座和黄色刷毛。握柄掩码在 93/120 个视角非空。工作端仅在 35/120 个视角非空，首帧只覆盖一条刷毛凸纹。从这些标签反投影的工作端中心相对握柄中心偏向一侧。用整组黄色刷毛点作目检对照，两个方向相差约 $32.5^\circ$。B 抓取框为 $100.6\times146.4\times76.7\,\mathrm{mm}$，显著大于官方握持区域 $90\times32\times10\,\mathrm{mm}$。保留此次部位分割和抓取框作为失败证据。[环绕](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v1/orbit/mesh_orbit.mp4) · [部位掩码抽检](../../../.cache/issue09/eraser-parts-review.png) · [抓取框](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v1/mesh/grasp_box.json)
- 原始网格在首帧可见轮廓上仍有重合。使用批大小 32 重试后，FoundationPose 保存 412/412 个位姿，轮廓 IoU 中位数为 0.666。目检第 0、300、411 帧，蓝色底座与黄色刷毛随画面移动。后段完整网格越过握柄前方的手指。此项证据验证了 v1 网格的跟踪，抓取框仍须更新。[回放](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v1/tracking/fp-01/reprojection.mp4) · [逐帧误差](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v1/tracking/fp-01/reprojection.json)

- `wipe_smile/b09-v2` 把工作端提示点移至连续的蓝色底座。工作端掩码在 120 个视角非空，握柄掩码在 93 个视角非空。抽检显示握柄掩码覆盖黑色弧形手柄。35 个视角中，工作端掩码也包括一部分手柄。第 114 个视角的重叠最大，为 19,352 像素。夹持区域仍过大，B 框为 $92.85\times87.29\times141.03\,\mathrm{mm}$，未采用该抓取框。[v2 掩码重叠抽检](../../../.cache/issue09/handle-eraser-v2-mask-overlap.png) · [v2 抓取框](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v2/mesh/grasp_box.json)
- `wipe_smile/b09-v3` 用第 0 个环绕视角的两个握持点限定手柄弧段。将两点投到第 100、130、160 帧，均位于握持手指附近。由于手指遮挡，端点是目检估计。两点反投影间距为 $88.08\,\mathrm{mm}$。以两点各自所在的垂直平面裁去握柄掩码多出的两端。对工作端掩码，去除所有原始握柄掩码像素。保留两套原始掩码及裁剪参数。[握持区域目检图](../../../.cache/issue09/eraser-v2-grip-witness.png) · [v3 提示点](../../../dextoolbench/prompts/issue09/eraser/handle_eraser/wipe_smile.json)

- 实际裁剪结果中，93 个视角有可见握柄，120 个视角有可见底座。两组掩码在全部 120 个视角无重叠。抽检可见紫色夹持区位于黑色握柄中段，青色为蓝色底座。底部视角看不到握柄。深度点极值给出 $66.92\times81.19\times86.07\,\mathrm{mm}$ 的框，多视角支持的网格表面给出 $52.21\times42.59\times85.70\,\mathrm{mm}$。持握方向的长度在两种检查中大致一致，短轴的深度点极值对少量离群点敏感。[握持掩码](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v3/mesh/handle_masks/segment.json) · [抓取框](../../../outputs/reproduction/B/derived/eraser/handle_eraser/wipe_smile/b09-v3/mesh/grasp_box.json)

![带手柄板擦 v3 的握持区和底座。依次为第 0、30、60、90 个视角。](09-handle-eraser-grip.png)

## Staples 马克笔

- 从 `write_c/b09-v1` 重建。原演示使用露出的笔尖书写，黑色笔帽留在笔身后方。环绕图保留了这两端的形状。白色笔身和细笔尖的掩码各在 120/120 个视角非空。最大重叠为 20 像素。抽检的 4 个视角均保留宽笔身与细笔尖的边界。B 框为 $95.5\times23.1\times23.0\,\mathrm{mm}$。官方尺寸为 $120\times18\times18\,\mathrm{mm}$。最终工具系中，笔尖方向与 $+x$ 对齐，框轴转动小于 $1^\circ$，框中心沿 $x$ 偏移约 $26.3\,\mathrm{mm}$。[环绕](../../../outputs/reproduction/B/derived/marker/staples_marker/write_c/b09-v1/orbit/mesh_orbit.mp4) · [部位掩码抽检](../../../.cache/issue09/marker-staples_marker-write_c-parts-b09-v1.png) · [抓取框](../../../outputs/reproduction/B/derived/marker/staples_marker/write_c/b09-v1/mesh/grasp_box.json)

- 两个任务各抽查 9 帧。笔帽、笔身和笔尖的投影随原画面移动。写 C 的第 386 帧和画笑脸的第 570 帧，掩码多出墙面上的笔迹。B 网格仍贴合笔身，所以笔迹会降低轮廓 IoU。手指遮挡笔尖时，投影显示完整尖端，掩码主要保留可见部分。[write_c 回放](../../../outputs/reproduction/B/derived/marker/staples_marker/write_c/b09-v1/tracking/fp-01/reprojection.mp4) · [draw_smile 回放](../../../outputs/reproduction/B/derived/marker/staples_marker/draw_smile/b09-v1/tracking/fp-01/reprojection.mp4)

## 平板擦

- `wipe_smile/b09-v1` 环绕图显示连续矩形外壳，表面没有独立手柄或分界。先观察原演示拾取时的握持位置，再用环绕深度和首帧网格位姿确定对应的轴端。第 0 个环绕视角中，画面下半段对应原始首帧中靠操作者的一端。分别在两端指定正负提示后，SAM 2 返回的握持掩码与提示不一致，流程停止。该版本保留网格和环绕结果，未发布抓取框。[环绕](../../../outputs/reproduction/B/derived/eraser/flat_eraser/wipe_smile/b09-v1/orbit/mesh_orbit.mp4) · [视角抽检](../../../.cache/issue09/eraser-flat_eraser-wipe_smile-orbit.png) · [失败日志](../../../.cache/issue09/b09-v1/eraser/flat_eraser/wipe_smile/parts-sam2-split-failure.log)
- 对连续壳体启用手工部位标注。SAM 2 先用两端正提示分割整个环绕目标。将两个提示点从第 0 个环绕视角反投影到米制网格。通过两点中点作分割平面，法线从握持端指向工作端。各视角将有效深度像素划入平面两侧。记录提示点、分割平面、整件掩码及各输出掩码的散列。CPU 复核用 120 张真实环绕深度图检查分区，两个部位无交叠，并覆盖全部输入的有效深度像素。该复核用渲染深度生成的前景作测试输入。实际结果仍使用 SAM 2 整件掩码。[平板擦提示点](../../../dextoolbench/prompts/issue09/eraser/flat_eraser/wipe_smile.json)
- 实际整件分割和手工平面均已运行，随后导出 `wipe_smile/b09-v1` 的独立手柄系与抓取框。120 个视角均有两个部位的有效深度，两组掩码无重叠，合并后恰好覆盖 SAM 2 前景中有效的深度像素。掩码和前景清单的散列均已复核。图中紫色为握持端，青色为工作端。B 抓取框为 $82.17\times35.69\times59.96\,\mathrm{mm}$。独立按表面点检查得到 $82.81\times34.37\times58.60\,\mathrm{mm}$。框中心为 $(-3.20,-0.06,-0.42)\,\mathrm{mm}$，工作端中心位于手柄系 $+x$ 方向。[平面及握持掩码清单](../../../outputs/reproduction/B/derived/eraser/flat_eraser/wipe_smile/b09-v1/mesh/handle_masks/segment.json) · [抓取框](../../../outputs/reproduction/B/derived/eraser/flat_eraser/wipe_smile/b09-v1/mesh/grasp_box.json)

![平板擦的握持端和工作端。依次为第 0、30、60、90 个视角。](09-flat-eraser-parts.png)
