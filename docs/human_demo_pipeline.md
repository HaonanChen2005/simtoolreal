# 人类演示处理流程

B 阶段使用官方演示，C 阶段使用 ZED 2i 自录演示。两者都需要与拍摄配置对应的相机内参和坐标变换。

![人类演示视觉处理流程。左侧重建工具网格和抓取框，右侧提取目标位姿序列。](figures/human_demo_pipeline.png)

[用 tldraw office 编辑源文件](figures/human_demo_pipeline.tldraw) · [查看高清图](figures/human_demo_pipeline.png)

## 1. 从首帧重建工具，确定抓取框

[Issue 04 的羊角锤重建结果](reproduction_mesh.md)记录了本机运行命令、提示点、抓取框、碰撞体和首帧深度复核。B 阶段羊角锤已在导出时统一到官方连杆坐标方向。使用当前 v1 时无需再次翻转。

[论文附录 E、图 12](https://arxiv.org/pdf/2602.16863) 描述了两个分割阶段。[主脚本](https://github.com/tylerlum/segment-anything-2-real-time/blob/SimToolReal/run_mesh_pipeline.sh#L138-L215) 共调用三次 SAM 2。[重建脚本](https://github.com/tylerlum/sam-3d-objects/blob/SimToolReal/run_inference.py#L118-L151) 只取第一帧。[网格后处理](https://github.com/tylerlum/segment-anything-2-real-time/blob/SimToolReal/process_mesh.py) 导出完整网格和手柄尺寸。[策略的抓取框尺度](../dextoolbench/objects.py#L16-L17) 有自己的单位约定。

## 2. 从原始演示提取轨迹

[Issue 05 的相机位姿和重投影](reproduction_poses.md)保留了羊角锤全部 495 帧。原始包没有采集时间戳。相对时间按 $30\,\mathrm{Hz}$ 估算。[Issue 06](reproduction_trajectory.md) 核对了外参来源，并导出 37 个世界系目标及回放。

[位姿提取脚本](../../simtoolreal_FoundationPose/extract_poses.py#L84-L159) 使用原始演示跟踪工具。抓取框供策略使用。策略还需要机器人自身状态、当前工具位姿和当前目标位姿，见论文图 3。

## 3. 复现时需要核实的接口

- [官方数据清单](dextoolbench.md#downloading-the-dextoolbench-dataset) 未列出外参文件。[羊角锤样本核对](reproduction_sources.md)记录了两组候选外参。需核实官方相机到机器人坐标系的变换。
- 提取脚本保存含 `poses_cam` 和可选 `poses_robot` 的字典。[轨迹处理脚本](../dextoolbench/process_poses.py#L37) 期望机器人坐标系的位姿列表，需要先取出 `poses_robot`。
- 论文以桌面为基准，离桌高度阈值为 10 cm。当前脚本使用世界坐标高度阈值 0.65 m，先截取再降采样。原始采样率为 30 Hz 时得到 3 Hz。迁移时需核对桌高、坐标变换和实际采样率。
