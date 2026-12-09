# maisoul

面向雀魂四人麻将的读屏和置顶助手。Windows 端采集雀魂客户端或 Edge 中的雀魂窗口，WSL 端读取手牌、四家牌河、副露、宝牌指示牌和记分板，本机的 Mortal-S42 对已同步的合法动作评分。置顶窗口显示前三项切牌和当前可选的立直、吃、碰、杠、和牌与跳过，并提示哪家已立直。横置牌暂时看不清时，也会用扣分和供托的变化补认立直。

识别器会先数暗手，以跳过确认无副露的座位；副露组数相同时检查已知牌块和叠牌。切出、最小化或短暂遮挡时保留已同步的牌局和建议。回到同一窗口后，漏看的出牌优先按摸切补录，新识别出的副露放在最早能与当前牌面对上的位置。实际用默认值补过动作时，置顶窗口会标注“本局已补录”。历史暂时对不上时，切牌按向听和有效进张排序，能确认手牌及来源的副露则可用局部牌面估算 Mortal 权重。对手立直以实际立直棒、分数与供托变化或手动确认为准。采集或识别进程中断后会自动重连。识别会复用未变化的计分板数字、手牌和牌河行。日志记录画面识别、模型和鼠标操作各阶段耗时。

手牌、弃牌、宝牌指示牌或副露读不清，以及立直座位无法确定时，置顶窗可能显示确认问题。可以点选、输入牌名或跳过。确认前照常给出已有建议，确认后会用当前小局保存的读屏记录重新同步。

牌河按每行可见的牌缝重新定位，横牌按实际宽度调整之后的牌位。本场和供托的数字模板无法匹配时会改用数字识别。开局本场暂时读不到时会保留当前牌局并尝试同步，读到真实数值后会更新模型记录。

「跳过」按钮的校准图可以省略。模板不匹配时，助手还会用实战按钮的底板、颜色和计时区定位。副露组合面板按实际边框和牌间距读取，支持不同数量的候选。吃牌选择会区分普通五与赤五。暗杠、加杠和大明杠分别核对四张牌的来源。出现多个杠牌候选时，助手会核对整组牌、代表牌或客户端高亮的手牌。局数模板缺失时可以用数字识别补读。场风默认提供东和南的模板，其他场风可以通过 `round_winds` 加入对应截图。不同桌面主题、牌背和桌面比例需要用相应的实图验证。

置顶窗可切换「手动打」和「自动打」。每次启动默认手动打，照常显示建议，由玩家点牌。选择自动打后，从本巡识别完成起随机等 2–5 秒，鼠标沿轻微弯曲的轨迹移动到选中的牌，点击后向上移出手牌区，避免让牌一直浮起。选牌比较模型排名前 3 的切牌。最高达 80% 时直接选它。与最高分相差不超过 15 个百分点的选项有两项时，较低项取 60%，较高项取 40%。有三项时均分。只有最高分符合时直接选它。按 Esc 可切回手动打。轮到自己时开始计时，超过 5 秒、计时进入备用时间，或确认完成副露后的切牌会直接执行。吃、碰、杠、跳过和立直按模型建议点击。自动打会在南四以外开启客户端左栏的「和」，由客户端自动荣和或自摸。如果「和」还没开，自动打会直接处理识别到的荣和或自摸按钮。南四会关闭左栏自动和牌。荣和、自摸和放弃和牌按 Mortal 的首选动作执行，包括跳过或切出模型选中的牌。当前牌面无法交给模型评估时，等待核对。切回手动时，如果这个开关由助手开启，助手会在识别到左栏后将它关闭。立直后，从客户端高亮且切掉后仍听牌的候选里按模型顺序选牌。点击前核对窗口和画面。按下与松开之间留出短暂间隔。同一选择在更新画面中仍确实存在时最多补点一次。自动打还会识别局间结算右下角的「确认」，随机等 1–2 秒，移动鼠标后点击。和牌明细和点数变动是两页时分别确认。手动打时由玩家确认。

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

1. 准备雀魂客户端或 Edge、Git、WSL Ubuntu，以及 Windows Python。已经有 `D:\konten-dojo` 和 `D:\majlearn\mahjongsoul-WhatShould-I-Play` 环境时，启动器会复用已有的 `.venv` 和权重，代码从仓库的 `vendor/` 加载。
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
4. 双击 `start-simulation.bat`。将雀魂客户端设为全屏，或在 Edge 中按 `F11`。进入四人牌桌并从起手牌开始。两个窗口都打开时，优先采集前台的雀魂窗口。窗口的关闭按钮可结束采集和模型进程。

在 Windows 命令行可以通过 `MAISOUL_DATA`、`MAISOUL_DOJO`、`MAISOUL_CAPTURE` 和 `MAISOUL_DISTRO` 调整数据目录、两个运行环境和 WSL 发行版。识别和推理在本机完成，各动作百分比表示模型偏好权重。

## 校准数据

截图和标注保存在本地数据目录。当前识别区域按 16∶9 的四人桌标定，和桌布、牌面、分辨率有关。已有 `D:\majlearn` 样本可以直接使用。新环境可参照 `examples/` 建立自己的校准：

- 给清晰截图建立 `hand_labels.json`，列出自家按屏幕顺序排列的手牌和独立摸牌。可选的 `replay_group` 用于留出同一牌谱的样本。
- 用 `calibration.json` 标明局数字形、场风、立直棒计数、本场计数及「跳过」按钮的参考截图。路径相对于本地数据目录。可用 `reaction_references` 列出多张按钮截图。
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
