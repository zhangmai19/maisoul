# maisoul

面向雀魂四人人机练习的读屏和置顶助手。Windows 端采集 Edge 的雀魂窗口，WSL 端读取手牌、四家牌河、副露、宝牌指示牌和记分板，本机的 Mortal-S42 对已同步的合法动作评分。置顶窗口展示前三项模型偏好权重，支持出牌和来自其他玩家弃牌的吃、碰、杠、荣和与跳过选择。

识别器会先数暗手，以跳过确认无副露的座位；副露组数相同时检查已知牌块和叠牌。当前决策已确认后，短暂遮挡时保留建议，观察到下一次决策再更新。开局进入全屏桌面后即可同步。

## 在现有电脑上运行

默认目录约定如下。

| 目录 | 内容 |
| --- | --- |
| `D:\maisoul` | 本仓库 |
| `D:\majlearn` | 已有的私有截图、标注和校准数据 |
| `D:\konten-dojo` | 本地 Mortal-S42 环境及模型权重 |
| `D:\majlearn\mahjongsoul-WhatShould-I-Play` | 已安装的 Windows 窗口采集环境 |

1. 在 Windows 准备 Edge、WSL Ubuntu，以及两个依赖项目。按 [Konten Dojo](https://github.com/iqichen/konten-dojo) 的说明准备 Windows `.venv` 和模型权重；按 [窗口采集项目](https://github.com/mugendainayumeatono/mahjongsoul-WhatShould-I-Play) 的说明准备 Windows `.venv`。本项目复用它们的本地 API，测试时的版本分别为 `a300a4a` 和 `387d586`。
2. 在 WSL 准备 Tesseract 和 Python 依赖。若已经安装，可使用对应环境的 Python 3。

   ```bash
   cd /mnt/d/maisoul
   sudo apt install python3-venv tesseract-ocr
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements-wsl.txt
   ```

   助手进 WSL 时优先使用仓库里的 `.venv/bin/python`，其次使用发行版的 `python3`。
3. 双击 `start-simulation.bat`。用 Edge 按 `F11`，打开四人人机并从起手牌开始。窗口的关闭按钮可结束采集和模型进程。

目录有变化时，在 Windows 命令行设置 `MAISOUL_DATA`、`MAISOUL_DOJO`、`MAISOUL_CAPTURE` 或 `MAISOUL_DISTRO` 后执行启动器。识别和模型推理都在本机完成，各动作百分比表示模型偏好权重。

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
