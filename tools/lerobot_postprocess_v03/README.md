# LeRobot 数据工作台 v0.3.2

完整数据集提供「负责人纠错」。本机密码保存在当前 Windows 账户的应用配置目录，使用随机盐与 PBKDF2-HMAC-SHA256 验证。口令不随数据分发。此功能用于限制工作台内的操作，文件访问权限仍由 Windows 和数据分发方式决定。

纠错草稿记录原标签和替换值，空替换表示移除。提交或导出前检查目标唯一性和邻段重叠。完整集纠错后可再次导出、拆分和轻量回收。普通分卷不允许提交负责人纠错。旧数据库只在首次打开同一版本数据时复制，后续使用 review-v032.sqlite。合并完整分卷会提示是否带入匹配路径及版本的本机草稿。

本补丁沿用 v0.3 草稿目录和窗口锁。对旧版已经填充主任务的分卷，使用原始数据和草稿重新拆分。按文本删除会误伤同名的真实标注。

子任务按样本读取，在每帧的 `language_persistent` 中按时间选择生效项。新写入的有界子任务仅在区间内的样本上携带对应条目，时间戳指向该段起点。空档没有子任务条目。其他持久语言样式保留其时间线。兼容读取逐帧重复完整时间线的原始数据。若自定义配方需要跨段查询上一条或下一条子任务，请按整条 Episode 汇总区间，单帧不包含完整子任务历史。

「查漏标」只读源标签并结合最新草稿，忽略待删帧。表格和 CSV 显示包含首尾的区间，内部使用左闭右开区间。拆分和合并的回执统计最终保留帧中的空白数量。

详见[使用说明](windows/使用说明.txt)。

## 开发运行

使用 Windows x64、Python 3.12、LeRobot 0.7.2 和 [锁定依赖](windows/requirements-windows.txt)。
先安装 uv，并将下方示例中的路径换成已下载的 [LeRobot](https://github.com/huggingface/lerobot) 0.7.2 源码目录。在本仓库根目录打开 PowerShell。

```powershell
$LeRobotSource = 'D:\src\lerobot-0.7.2'
uv build --wheel --out-dir .\wheelhouse $LeRobotSource
$Wheel = '.\wheelhouse\lerobot-0.7.2-py3-none-any.whl'
uv venv --python 3.12
$Python = '.\.venv\Scripts\python.exe'
uv pip install --python $Python --no-deps --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r .\tools\lerobot_postprocess_v03\windows\requirements-windows.txt $Wheel
```

启动后可选择本地数据集。下方测试会生成合成样本。

```powershell
uv run --no-project --python $Python python -m tools.lerobot_postprocess_v03.desktop
uv run --no-project --python $Python python -m unittest tools.lerobot_postprocess_v03.test_postprocess tools.lerobot_postprocess_v03.test_review -v
```

可选 `--dataset`、`--app-data`、`--repo-id`、`--episode`、`--frame` 参数。程序关闭网络访问型数据集加载。桌面主线程负责 SQLite 事务，解码和耗时的导出、质检在后台执行。

## 分发与回收

- review.py 管理分条草稿、持久撤销和审核进度。数据库每个源版本一份，编辑仅重写当前条。
- quality.py 的规则不自动改数据。source.py 读取标注、视频映射和遮罩。export.py 负责新任务表、语言标注、连续片段、统计、训练读取抽查和发布。
- lineage.py 用原始全局帧的左闭右开区间记录分配范围，避免误把已被整条删除的分卷视为未交付。
- returns.py 的轻量文件有版本标记、来源、范围、基线摘要、草稿及完整性校验。校验用于发现错传和意外损坏，不代表审核人身份认证。回收时从分发时的父数据和草稿还原片段。完整回收走 partition.py。
- 新轻量回传必须使用 v0.3 原始分发卷。完整分卷支持带有同源 lineage 记录的旧版回传。两种方式应分别回收。

## Windows 构建

按上方步骤准备 LeRobot 0.7.2 wheel，指定新输出目录。脚本要求 uv 和系统 .NET Framework 4.x 编译器，建议在 PowerShell 7 中运行。

```powershell
.\tools\lerobot_postprocess_v03\windows\build-windows.ps1 -LeRobotWheel .\wheelhouse\lerobot-0.7.2-py3-none-any.whl -OutputRoot .\release-v032
```

脚本生成程序目录、便携 ZIP 和 SHA-256 校验文件。便携 ZIP 包含嵌入式 Python、Qt、LeRobot CPU 读取环境、使用说明和第三方声明。它排除了带本机解释器路径的命令行入口、本地安装来源记录、Parquet 测试文件和 Torch 开发文件。
