# 本地 Markdown 任务管理

## 文件和操作

- 每个功能使用一个目录 `.scratch/<feature-slug>/`。发布规格或任务时，在该目录中创建文件。按需创建目录。
- 规格写入 `spec.md`。
- 每项开发任务单独写入 `issues/<NN>-<slug>.md`。编号从 `01` 开始。
- 在任务文件顶部用 `Status:` 记录当前标签。标签见 [triage-labels.md](triage-labels.md)。
- 在文件末尾的 `## Comments` 下追加评论和讨论记录。
- 按路径读取任务。若只提供编号，在对应功能的 `issues/` 目录中按编号查找。

## /wayfinder

- 将任务地图保存在 `.scratch/<effort>/map.md`。保留 `Notes`、`Decisions so far` 和 `Fog` 三个部分。
- 每个子任务单独写入 `.scratch/<effort>/issues/NN-<slug>.md`，从 `01` 开始编号。正文写明要解决的问题。
- 用 `Type:` 记录类型，可选 `research`、`prototype`、`grilling` 或 `task`。子任务使用独立的认领和完成状态。
- 在文件顶部用 `Blocked by: NN, NN` 列出依赖。所有依赖均为 `resolved` 时，解除阻塞。
- 扫描该目录，选择编号最小、未完成、未阻塞且未被认领的子任务。
- 开始前写入 `Status: claimed` 并保存。
- 完成后，在 `## Answer` 下追加答案，将状态改为 `Status: resolved`，再把摘要和链接写入 `map.md` 的 `## Decisions so far`。
