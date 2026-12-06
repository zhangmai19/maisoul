# maisoul

面向雀魂四人人机练习的读屏和置顶助手。Windows 端采集 Edge 的雀魂窗口，WSL 端读取手牌、四家牌河、副露、宝牌指示牌和记分板，本机的 Mortal-S42 对已同步的合法动作评分。置顶窗口展示前三项模型偏好权重，支持出牌和来自其他玩家弃牌的吃、碰、杠、荣和与跳过选择。

识别器会先数暗手，以跳过确认无副露的座位；副露组数相同时检查已知牌块和叠牌。当前决策已确认后，短暂遮挡时保留建议，观察到下一次决策再更新。开局进入全屏桌面后即可同步。

## 取齐源码

```bash
git clone --recurse-submodules https://github.com/zhangmai19/maisoul.git
```

已有 Git 检出可以在仓库内运行 `git submodule update --init --recursive`。启动器首次发现源码缺失时也会运行这条命令。两个上游通过 Git 子模块锁定版本：

| 仓库内路径 | 上游 | 固定版本 |
| --- | --- | --- |
| `vendor/konten-dojo` | [Konten Dojo](https://github.com/iqichen/konten-dojo) | `a300a4a` |
| `vendor/mahjongsoul-capture` | [Mahjong Soul 窗口采集](https://github.com/mugendainayumeatono/mahjongsoul-WhatShould-I-Play) | `387d586` |

`maisoul` 保存自有源码和两个上游的提交引用。Git 会从原仓库获取上游源码。GitHub 的普通 ZIP 只包含主仓库内容。

## 上游源码的离线备份

Git 子模块锁定具体提交。上游更新时，当前检出的版本会保持锁定。将完整的 Git 对象备份到本地后，可以在上游不可用时恢复这两个提交。

```bash
# 从已经初始化的 maisoul 检出制作源码备份
python3 tools/source_backup.py create /mnt/d/maisoul-backups/source-f6d8eaf

# 在同版本、尚未初始化子模块的 maisoul 检出中离线恢复
python3 tools/source_backup.py restore /mnt/d/maisoul-backups/source-f6d8eaf
```

备份目录中有两个 `.bundle` 文件和带 SHA-256 校验的清单。恢复过程使用本地文件协议，并要求备份提交与主仓库锁定的提交一致。日常运行继续使用本地 Python 环境、校准数据和模型权重。

## Windows + WSL 运行

1. 准备 Edge、Git、WSL Ubuntu，以及 Windows Python。已经有 `D:\konten-dojo` 和 `D:\majlearn\mahjongsoul-WhatShould-I-Play` 环境时，启动器会复用已有的 `.venv` 和权重，代码从仓库的 `vendor/` 加载。
2. 新安装时可以在 Windows PowerShell 中准备仓库内的运行环境。Torch 的 GPU 环境及 Mortal-S42 权重按 `vendor/konten-dojo` 的说明准备。

   ```powershell
   py -3.12 -m venv vendor/konten-dojo/.venv
   .\vendor\konten-dojo\.venv\Scripts\python.exe -m pip install -r vendor/konten-dojo/requirements.txt
   py -3.12 -m venv vendor/mahjongsoul-capture/.venv
   .\vendor\mahjongsoul-capture\.venv\Scripts\python.exe -m pip install -r vendor/mahjongsoul-capture/requirements.txt
   ```

   将模型权重放到 `vendor/konten-dojo/weights/s42-inference.pth`，或用 `MAISOUL_DOJO` 指向包含 `.venv` 和 `weights` 的现有模型目录。
3. 在 WSL 准备 Tesseract 和 Python 依赖。

   ```bash
   cd /mnt/d/maisoul
   sudo apt install python3-venv tesseract-ocr
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements-wsl.txt
   ```

   助手优先使用仓库里的 WSL `.venv/bin/python`，其次使用发行版的 `python3`。
4. 双击 `start-simulation.bat`。用 Edge 按 `F11`，打开四人人机并从起手牌开始。窗口的关闭按钮可结束采集和模型进程。

在 Windows 命令行可以通过 `MAISOUL_DATA`、`MAISOUL_DOJO`、`MAISOUL_CAPTURE` 和 `MAISOUL_DISTRO` 调整数据目录、两个运行环境和 WSL 发行版。识别和推理在本机完成，各动作百分比表示模型偏好权重。

## 校准数据

截图和标注保存在本地数据目录。当前识别区域按 16∶9 的四人桌标定，和桌布、牌面、分辨率有关。已有 `D:\majlearn` 样本可以直接使用。新环境可参照 `examples/` 建立自己的校准：

- 给清晰截图建立 `hand_labels.json`，列出自家按屏幕顺序排列的手牌和独立摸牌。可选的 `replay_group` 用于留出同一牌谱的样本。
- 用 `calibration.json` 标明局数字形、场风、立直棒计数、本场计数、四人人机房间名及「跳过」按钮的参考截图。路径相对于本地数据目录。
- 可选的 `river_labels.json` 给牌河模板增加样本，结构为文件名、座位、各行由空格分隔的牌名。也可在 `extra_tiles` 指定额外牌面裁块，包含 `tile`、`source`、`box` 和可选的 `rotate`。区域来源可以是 `image`、`river` 或 `meld`，后两者还需要座位，牌河另需从 0 开始的行号。

## 测试与离线验收

```bash
python3 -m unittest discover -s simulation_assistant
python3 table_vision/table_reader.py /mnt/d/majlearn/10.png \
  --references /mnt/d/majlearn --exclude-replay 10.png > /tmp/maisoul-reading.json
python3 table_vision/compare_reading.py /tmp/maisoul-reading.json /mnt/d/majlearn/10-visible-state.json
```

设定 `MAISOUL_DATA=/mnt/d/majlearn` 后，可运行带本地素材的回归测试：

```bash
MAISOUL_DATA=/mnt/d/majlearn python3 -m unittest discover -s simulation_assistant
MAISOUL_DATA=/mnt/d/majlearn python3 -m unittest discover -s table_vision
```

`replay_snapshot.py` 可在 Konten Dojo 的 Windows Python 环境中，从已结束的雀魂牌谱取出指定事件的公开状态，用于和截图读数逐项对照。

## 代码组织

- `table_vision/` 负责读屏、检查状态和离线验收。
- `simulation_assistant/` 负责窗口采集、牌局同步、模型推理和置顶显示。
- `hand_recognizer.py`、`scoreboard.py` 与 `replay_snapshot.py` 分别提供独立的手牌、计分板和牌谱工具。

截图、牌谱、模型权重、校准样本、调试计时和运行日志由本地目录保存。
