# LeRobot 数据工作台 v0.3.2

在 Windows 上逐帧对照双相机画面、机器人动作和关节状态，标注 LeRobot v3 数据，并导出独立的训练集。工作台在本机运行，源数据集保持只读。

**[下载 Windows x64 便携版](https://github.com/YFWu-ahu/lerobot-data-workbench/releases/tag/v0.3.2)**　·　[使用说明](tools/lerobot_postprocess_v03/windows/使用说明.txt)　·　[源码运行与构建](tools/lerobot_postprocess_v03/README.md)

![LeRobot 数据工作台启动界面，左侧选择 Episode，中间回放双相机和动作曲线，右侧核对当前帧和添加标注](docs/workbench.png)

## 第一次使用

1. 在 Releases 的 Assets 中下载 `LeRobotPostprocess-v0.3.2-Windows-x64.zip`，完整解压后双击 `LeRobotPostprocess.exe`。保留同目录的 `runtime`，无需另装 Python 或 CUDA。
2. 按 `Ctrl+O` 选择含 `meta/`、`data/` 和 `videos/` 的数据集根目录。左栏选一条 Episode，空格播放或暂停，左右方向键逐帧检查。
3. 在动作曲线上拖选区间，或用 `I` 和 `O` 设置起止帧。两端都计入选区。确认标签或删帧后，可用 `Ctrl+Z` 撤销、`Ctrl+Y` 重做。
4. 点「导出训练集」，选择源数据集以外的新目录。若删除了中间一段，导出时会把前后两段拆为独立 Episode，避免训练采样跨过缺口。

## 标签和质检

| 类型 | 保存位置 | 用途 |
| --- | --- | --- |
| 整条任务 | `task` 与任务表 | 给整条 Episode 指定任务指令 |
| 子任务 | `language_persistent` | 标记一段动作，例如抓取、搬运或放置 |
| 语言事件 | `language_events` | 给单帧添加插话或纠正 |
| 质检备注 | `meta/postprocess.json` | 记录问题，保留训练指令 |

子任务和语言事件需要训练代码显式读取对应字段。质检会标出动作跳变、静止、画面重复、时间戳异常等问题，是否删帧由审核人决定。

点「查漏标」可定位子任务空白并导出 CSV。审核人可直接跳到区间补标。完整数据集可使用「负责人纠错」调整已有标签文字、帧范围，或移除标签。首次使用时由负责人设置本机管理密码。

## 多人分工

- 按 Episode 范围拆分，例如 `0-30, 31-59`。编号从 0 开始，第一份包含 31 条。把每个完整分卷交给对应审核人。
- **轻量回传**只传 `.lrreview.json`。管理员需保留原数据、路径和分发时的草稿。**完整回传**则交回导出的整份文件夹。两种方式分开合并。
- 合并时按原始顺序排列，检查缺失和重叠。默认需要收齐全部范围。审核人的提交顺序和目录名称不会影响排列。
- 合并完整分卷时，可带入与分卷路径及数据版本匹配的本机草稿。

## 数据要求

支持 LeRobot v3.0 的本地 Parquet 数据、整数恒定帧率的无音轨 RGB 视频和一维 `action`。有 `observation.state` 时按名称对齐显示。草稿、审核进度和质检结果保存在本机用户工作区，移动或更改原数据前请先导出。

本项目是基于 [Hugging Face LeRobot](https://github.com/huggingface/lerobot) 的独立桌面工具。仓库保留上游 [许可证](LICENSE) 和 [第三方组件说明](tools/lerobot_postprocess_v03/windows/THIRD-PARTY.txt)。测试使用代码生成的小型数据集。
