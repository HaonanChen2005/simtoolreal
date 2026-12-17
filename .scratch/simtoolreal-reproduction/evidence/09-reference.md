# Issue 09 官方位姿对照

[逐任务结果](09-reference.tsv)覆盖 6 类、12 件工具和 24 个组合。[来源清单](09-sources.tsv)沿用 [Issue 02 的下载记录](02-downloads.tsv)中的 24 条演示地址、压缩包字节数和 ETag。表中帧号从 0 开始，三个偏移量以米为单位。

1. 从每个 ZIP 读取 `poses.json`，记录 SHA-256 和该成员在 ZIP 中的 CRC-32。`unpacked_archive` 行使用本机完整 ZIP 和解压后的文件。`zip_directory_and_crc_verified_range` 行先读取官方 ZIP 的末尾 1 MiB，再按中央目录记录的本地头和压缩长度读取 `poses.json`。每次范围请求核对 HTTP 206、返回区间、ETag 和字节数。解压后核对 ZIP 成员的长度和 CRC-32，并按中央目录核对 RGB、深度和掩码帧号。
2. 官方位姿位置以米为单位，四元数顺序为 $[q_x,q_y,q_z,q_w]$。从机器人系换到仿真世界系时，为 $y$ 增加 $0.8\,\mathrm m$。保留第 0 帧作为起始位姿。从首个满足 $z\ge0.65\,\mathrm m$ 的帧起，每隔 10 帧取一个目标。
3. 逐值比较仓库中的官方目标位姿序列。22 项完全一致。红刷向右扫和长螺丝刀纵向旋转的起始位姿与全部目标分别增加 $10\,\mathrm{mm}$ 和 $20\,\mathrm{mm}$ 的世界系 $z$。应用各自偏移后，位置差小于等于 $10^{-12}\,\mathrm m$，四元数逐值相同。

在仓库根目录运行 [完整压缩包与 RGB-D 复查](09-official.py)。该命令还会重新计算位姿对照。可重复指定 `--task` 复查部分组合。

```bash
PYTHONPATH=. "$HOME/.venvs/isaac3/bin/python" \
  .scratch/simtoolreal-reproduction/evidence/09-official.py
```
