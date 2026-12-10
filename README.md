<div align="center">

# 🀄 Maisoul

**面向雀魂四人麻将的端到端视觉读屏、牌局重建与本地 Mortal-S42 AI 置顶助手**

*End-to-End Computer Vision, Riichi Mahjong State Reconstruction & Local Mortal-S42 AI Assistant for Mahjong Soul*

<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img alt="PyTorch Mortal-S42" src="https://img.shields.io/badge/AI%20Engine-Mortal--S42%20(Local)-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img alt="Platform" src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20%2B%20WSL2-0078D6?style=flat-square&logo=windows&logoColor=white" />
  <img alt="Standalone" src="https://img.shields.io/badge/Standalone-Self--Contained-2EA44F?style=flat-square" />
  <img alt="Vision Speed" src="https://img.shields.io/badge/Vision-44ms%20Warm%20%7C%205ms%20Inference-7952B3?style=flat-square" />
</p>

[快速开始](#-快速开始) · [系统架构](#-系统架构) · [麻将领域算法优化](#-麻将领域算法与工程优化) · [自动打与安全护栏](#-置顶浮窗与自动打策略) · [自检与测试](#-自检与离线测试)

</div>

---

## ✨ 项目亮点

- **📦 完全独立 · 开箱即用**：仓库内置经 SHA-256 校验的 `Mortal-S42` 推理权重、完整 37 种麻将牌面与界面特征库 (`profiles/reference-features.npz`)，以及官方 `libriichi` Rust 编码器固定源码与预编译 wheel 校验清单。**不依赖任何外部兄弟仓库或本地私有数据，克隆或下载 ZIP 后即可直接部署运行。**
- **⚡ 麻将领域驱动的高速视觉读屏**：针对立直麻将几何与规则特性重构识别流水线——单次 4 通道光栅化字形提取、副露文法剪枝搜索、基于暗手张数的副露上限早停、抗光照抖动增量缓存，以及后台 Tesseract OCR 与多进程副露解码并行重叠。冷启动提速 **2.68×**，牌局中稳态增量帧低至 **~44 ms**。
- **🧠 基于守恒律的牌局重建与容错**：内置精确立直麻将状态机，结合 **100,000 点总分守恒**、**牌山剩余张数精确守恒**、**赤五唯一性约束**与**四张同牌上限**，在 OCR 抖动、短暂切窗、动画遮挡或漏看副露时自动修复并维持合法 MJAI 历史；无法自动消歧时通过非阻塞确认面板交由玩家一键修正并回放重同步。
- **🎯 本机 Mortal-S42 推理 · 毫秒级建议**：所有识别与深度学习推理均在本机完成（GPU 自动 `bfloat16/fp16` + TF32 加速，CPU 多线程），单巡推理仅需 **~5 ms**。Win32 原生防截屏置顶浮窗实时展示前三切牌、立直、吃碰杠、荣和/自摸偏好权重与四家立直提示。
- **🖱️ 前台 / 后台双运行模式**：默认手动模式；开启自动打后支持两种后端——
  - **前台模式（`start-simulation.bat`）**：支持雀魂桌面客户端与 Edge 网页版，具备贝塞尔曲线拟人轨迹、焦点与帧新鲜度校验、以及 `Esc` 随时接管。
  - **后台 CDP 模式（`start-background.bat`）**：零新增依赖的纯标准库 Chrome DevTools Protocol 虚拟鼠标 + 无闪烁 WGC 混合采集，支持浏览器被其他窗口完全遮挡时全自动后台对局，**完全不抢物理鼠标、不抢前台焦点**。
  - 两种模式均内置**南四 / 西入（西1–西4局）All-Last 和牌控制**与局间结算自动确认。

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    subgraph WIN["Windows Host (Python 3.12)"]
        CAP["WGC / CDP 混合采集<br/>桌面端 / Edge 后台无闪烁抓帧"]
        OVL["防截屏置顶浮窗<br/>Overlay & Confirmation"]
        AI["本地 Mortal-S42 推理<br/>PyTorch + libriichi (~5ms)"]
        AUTO["可选自动打执行器<br/>前台拟人鼠标 / 后台 CDP 虚拟鼠标"]
    end

    subgraph WSL["WSL2 Ubuntu (Vision Engine)"]
        SB["记分板 & 计数器<br/>模板 + 并行 OCR + 10万点修复"]
        HR["手牌 / 牌河 / 宝牌<br/>光照容错缓存 + 牌缝重对齐"]
        ML["副露解码器<br/>麻将文法剪枝 + 暗手上限早停"]
        UI["按钮 / 面板 / 结算检测<br/>FFT 匹配 + 几何兜底"]
    end

    subgraph CORE["牌局同步核心 (RoundTracker)"]
        TRK["MJAI 状态重建<br/>牌山守恒剪枝 + 摸切补录 + 断点回滚"]
    end

    CAP -->|"Binary Frame Stream"| SB & HR & ML & UI
    SB & HR & ML & UI -->|"Public Table JSON"| TRK
    TRK -->|"Verified MJAI Events"| AI
    AI -->|"Ranked Q / Probabilities"| OVL
    AI -->|"Action Decision"| AUTO
    OVL -.->|"用户确认修正"| TRK
```

---

## 🔬 麻将领域算法与工程优化

Maisoul 并非简单的通用 OCR / 目标检测拼装，而是将**四人立直麻将的数学守恒律与物理约束**深度嵌入视觉识别与状态重建的每一层：

| 模块 | 麻将领域特性 / 算法设计 | 解决的实际问题 |
| :--- | :--- | :--- |
| **牌面特征提取** (`tile_templates.py`) | 4 通道（墨迹/红/绿/中性）单次 CMYK 无预乘光栅化 + `2×2` 均值池化下界剪枝（精确欧氏距离下界） | 与 4 次独立缩放模糊保持 **0.000000 比特级一致**，单次特征提取提速 **1.43×** |
| **副露文法束搜索** (`meld_reader.py`) | 右向左构造副露时实时施加立直麻将合法文法（吃必为左横置 3 张同花色顺子、字牌不可吃、暗杠为 `背-X-X-背`、单组最多 1 张赤五），并利用暗手张数 `M = (14 - C) // 3` 早停搜索与左边界守卫缓存 | 消除无效组合爆炸，重副露场景识别耗时从 **~1.9 s 降至 ~0.6–0.7 s**，且 rail 瞬时遮挡不再触发全量重扫 |
| **100,000 点总分守恒** (`scoreboard.py`) | 结合 `sum(scores) + 1000 × riichi_sticks == 100000`，同时修复单数字 OCR 误读（如 `24700 → 24200`）与轮次高亮串扰导致的超范围多数字乱码（如 `217400 → 21100`）；多候选冲突时强制独立复读，绝不臆造点数 | 大幅消除因对家回合高亮光晕导致的记分板冲突与断同步 |
| **赤五唯一性守恒** (`table_reader.py`) | 四人雀魂每种花色严格仅有 1 张赤五（`5mr / 5pr / 5sr`）；当手牌、副露或宝牌指示牌已锚定某张赤五时，自动纠正牌河中受光照/蓝光偏色误判的重复赤五 | 消除牌河偏色导致的赤五重复冲突 |
| **牌山守恒与西入识别** (`table_reader.py` / `round_tracker.py`) | 利用全合法动作不变量 `remaining + Σlen(rivers) + kans + [phase == discard] = const` 单向修复单位数残读并检测牌河遮挡截断；结合局势递推与封闭横框字形原生支持 **西入（西1–西4局）** | 防止动画遮挡牌河反向污染牌山数，并在南四进西入时无缝接续且按 All-Last 控制和牌 |
| **流水线重叠与抗抖动缓存** (`table_reader.py`) | 模板识别先行，将后台 Tesseract OCR 子进程、多进程副露解码与主线程牌河/手牌识别完全重叠；手牌、牌河、记分板均采用 `L∞ ≤ 10–12` 光照容错缓存 | 屏蔽实时窗口轻微光照/合成抖动，稳态帧延迟压至 **~44 ms**，显著减少帧过期阻塞 |

### 实测性能对比（18 帧全量实局截图验证集）

| 指标 | 优化前基线 | 优化后 | 提升幅度 | 正确率对比 |
| :--- | :---: | :---: | :---: | :---: |
| **18 帧冷启动总耗时** | `11,949 ms` | **`4,467 ms`** | **2.68×** | **0 语义差异（100% 一致）** |
| **最重帧冷耗时（`10.png`：67 张牌河 + 7 组副露）** | `1,989 ms` | **`702 ms`** | **2.83×** | **29/29 字段 · 67/67 牌河 · 7/7 副露全对** |
| **稳态实局帧（含 ±4 实时合成抖动）** | `~1,989 ms` | **`43.9 ms`** | **45×** | **100% 一致** |
| **本地 Mortal-S42 推理耗时（单巡）** | `~5 ms` | **`~5 ms`** | — | **SHA-256 校验一致** |

---

## 🚀 快速开始

### 环境要求

- **操作系统**：Windows 10 / 11 (x64) + **WSL2 Ubuntu**
- **Windows Python**：[Python 3.12 (x64)](https://www.python.org/downloads/)（安装时勾选 `py` launcher）
- **显卡（可选）**：支持 NVIDIA CUDA 自动加速，无独立显卡自动回退 CPU 多线程

### 1. 获取仓库

克隆仓库，或直接从 [GitHub](https://github.com/zhangmai19/maisoul) 下载 ZIP 并解压：

```bash
git clone https://github.com/zhangmai19/maisoul.git
cd maisoul
```

### 2. 一键初始化并启动

- **前台模式（桌面端 / Edge 全屏）**：双击 **`start-simulation.bat`**
- **后台全自动模式（Edge 网页版 · 不抢鼠标不抢焦点）**：双击 **`start-background.bat`**
  - 自动拉起独立配置目录（`.edge-cdp-profile`，保留登录态且不干扰日常浏览器）的无边框 Edge 应用窗口并附加防后台降帧参数；
  - 画面采用 WGC 被动显存抓帧（**零闪屏、原生锐度**），点击采用纯标准库 CDP `Input.dispatchMouseEvent` 后台虚拟注入；
  - 登录进入牌桌并切到「自动打」后，直接用其他窗口盖住浏览器即可（**请勿点击最小化**），办公/娱乐与后台打牌完全互不干扰。

首次运行任意入口均会自动调用 `setup-windows.bat`，在本地 `.venv-win/` 安装固定版本的 Windows 依赖、PyTorch 及 Mortal 编码器，并在 WSL Ubuntu 中自动配置 `tesseract-ocr` 与 `.venv/`。
- 如需单独安装或重试环境配置，可直接运行 `setup-windows.bat`。
- 编码器默认优先安装经 SHA-256 校验的预编译 Windows wheel（见 `requirements-encoder.txt`）；若下载失败且本机已安装 Rust (`cargo`) 与 C/C++ 工具链，会自动切换为仓库内置的官方 `libriichi` 源码编译。

### 3. 开始对局

1. 打开雀魂桌面客户端并设为**全屏**，或在 **Microsoft Edge** 中打开雀魂并按 `F11` 全屏（双开时优先采集前台雀魂窗口）。
2. 进入**四人麻将**牌桌，起手牌出现后浮窗自动同步牌局并给出本巡 Mortal-S42 建议。
3. 关闭置顶浮窗即自动清理所有采集与识别子进程。

### 常用环境变量

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MAISOUL_DATA` | `<项目目录>\profiles` | 指定自定义校准目录（切换非默认桌布、牌背或桌面比例时使用） |
| `MAISOUL_DISTRO` | `Ubuntu` | 指定运行视觉引擎的 WSL 发行版名称 |
| `MAISOUL_TORCH_INDEX` | 自动检测 CUDA / CPU | 手动指定 PyTorch 安装源（如 `https://download.pytorch.org/whl/cpu`） |
| `MAISOUL_BUILD_ENCODER` | `0` | 设为 `1` 时强制从仓库内置 Rust 源码编译 `libriichi` 编码器 |
| `MAISOUL_CDP_PORT` | `9222` | 后台 CDP 模式使用的本地 Edge 调试端口（`start-background.bat`） |
| `MAISOUL_URL` | `https://game.maj-soul.com/1/` | 后台模式默认打开的雀魂网址（国际服可设为 `https://mahjongsoul.game.yo-star.com/`） |
| `MORTAL_DEVICE` | 自动 (`cuda` / `cpu`) | 指定 Mortal-S42 推理设备 |
| `MORTAL_CPU_THREADS` | `min(cores, 8)` | CPU 推理线程数 |

---

## 🎮 置顶浮窗与自动打策略

<details>
<summary><b>展开查看浮窗状态说明、交互确认与自动打详细规则</b></summary>

### 置顶浮窗与状态恢复
- 实时展示前三项切牌及当前可选的**立直、吃、碰、杠、荣和/自摸、跳过**偏好权重，并在底部提示已立直的对手座位（横置牌被遮挡时自动结合扣分与供托变化补认）。
- 切出、最小化或短暂遮挡时保留已同步状态；回到牌桌后漏看的弃牌优先按摸切补录，新副露按最早一致位置插入，若使用过默认补录会标注 **「本局已补录」**。
- 当历史暂时无法回放时，优先保留仍可核对的本巡模型建议；若仅能读取当前牌面，则提供向听数与有效进张参考（副露场景支持基于局部牌面估算 Mortal 权重）。
- 个别牌面、宝牌指示牌、副露或立直座位读不清时，浮窗底部会弹出非阻塞确认问题，可点选、输入牌名（如 `三索` / `3s`、`碰 白 上家`）或跳过，确认后自动基于当前小局历史重新同步。

### 自动打模式与安全护栏
- 每次启动默认处于 **「手动打」**，按 **`Esc`** 可随时立即切回手动模式。
- **切牌策略**：从本巡识别完成起随机等待 `2–5 s`，沿轻微弯曲的贝塞尔轨迹移动点击，点击后将光标移出手牌区避免牌面悬停浮起。
  - 模型首选权重 ≥ `80%` 时直接选择首选；
  - 若前 3 候选中与首选分差 ≤ `15` 个百分点的有 2 项，按 `60% / 40%` 权重倾向次选与首选；有 3 项时均分；否则直接选首选。
- **响应与快速出牌**：本巡计时超过 `5 s`、进入备用时间、刚完成副露、或刚处理上家副露提示后立刻轮到自己时，核对模型建议后直接出牌。
- **南四 / 西入与和牌控制**：东场及南1–南3自动开启客户端左栏「和」开关；南4局及西入（西1–西4局）主动关闭自动和牌，严格按 Mortal-S42 对顺位与分差的首选动作执行荣和、自摸或放弃和牌；切回手动时若该开关由助手开启则自动还原。
- **安全校验与结算确认**：点击前校验前台窗口、客户区尺寸、帧新鲜度与光标未被人为移动；同一动作仅在后续新帧确认仍存在时最多补点一次；自动识别局间结算页右下角「确认」，随机等待 `1–2 s` 后逐页确认。

</details>

---

## 🛠️ 自定义校准数据

仓库内置 16∶9 默认主题四人桌特征库 (`profiles/reference-features.npz`)。若更换桌布、牌面或非标准比例，可通过 `MAISOUL_DATA` 指向本地校准目录（格式示例见 [`examples/`](examples/)）：

- `hand_labels.json`：标注清晰截图的自家站牌、独立摸牌及可选的 `replay_group`（用于留出同牌谱样本）。
- `calibration.json`：指定局数、场风（默认含东/南，可通过 `round_winds` 扩展）、立直棒、本场及可选的 `reaction_references` 按钮截图（省略「跳过」图时自动启用底板+颜色+计时区几何定位）。
- `river_labels.json`（可选）：补充牌河样本与 `extra_tiles` 额外裁块。
- 运行 `python3 tools/build_calibration_profile.py <数据目录> <输出.npz>` 可将本地标注导出为紧凑的 `.npz` 特征库而不保留原始截图。

---

## 🧪 自检与离线测试

以下命令**无需任何外部仓库或额外素材**，克隆仓库后即可直接运行：

```bash
# 1. 验证仓库完全自包含（导入审计、SHA-256 权重校验、37 牌面特征库、LF 脚本检查）
python3 tools/check_standalone.py

# 2. 运行核心逻辑与视觉单元测试
python3 -m unittest discover -s simulation_assistant
python3 -m unittest discover -s table_vision

# 3. 使用内置特征库测试单张 16:9 雀魂截图
python3 table_vision/table_reader.py /path/to/screenshot.png --references profiles
```

若本地准备了实局截图与牌谱真值目录，可通过 `MAISOUL_DATA` 运行完整回归与真值核对：

```bash
MAISOUL_DATA=/path/to/your_dataset python3 -m unittest discover -s simulation_assistant
MAISOUL_DATA=/path/to/your_dataset python3 -m unittest discover -s table_vision

# 与 replay_snapshot.py 导出的牌谱公开状态逐字段核对
python3 table_vision/table_reader.py /path/to/frame.png --references profiles > /tmp/reading.json
python3 table_vision/compare_reading.py /tmp/reading.json /path/to/visible-state.json
```

---

## 📁 项目结构

```text
maisoul/
├── start-simulation.bat          # Windows 前台模式一键启动入口（自动触发首次初始化）
├── start-background.bat          # Windows 后台 CDP 全自动模式一键启动入口（不抢鼠标/焦点）
├── setup-windows.bat             # Windows + WSL 依赖与编码器自动安装脚本
├── requirements-windows.txt      # Windows 端固定 Python 依赖
├── requirements-wsl.txt          # WSL 视觉端固定 Python 依赖
├── requirements-encoder.txt      # 经 SHA-256 校验的 Mortal 编码器预编译 wheel
├── profiles/
│   └── reference-features.npz    # 内置 37 牌面、计数器、场风与按钮匹配特征库
├── weights/
│   ├── s42-inference.pth         # 内置 Mortal-S42 推理权重（启动时强制 SHA-256 校验）
│   ├── LICENSE & NOTICE
├── table_vision/                 # WSL 视觉读屏与离线验收模块
│   ├── table_reader.py           # 主读屏流水线、流水线重叠调度与赤五守恒校验
│   ├── tile_templates.py         # 4 通道牌面字形提取与池化下界剪枝匹配
│   ├── meld_reader.py            # 立直麻将文法剪枝副露解码器与守卫区域缓存
│   ├── river_geometry.py         # 牌河透视矫正与动态牌缝重定位
│   ├── closed_counts.py          # 暗手张数检测与副露数量推断
│   └── compare_reading.py        # 读屏结果与牌谱真值逐字段比对工具
├── simulation_assistant/         # Windows 采集、状态重建、AI 推理与交互层
│   ├── overlay.py                # 原生防截屏置顶浮窗与主控流水线
│   ├── round_tracker.py          # 牌山守恒剪枝 MJAI 状态机与断点恢复
│   ├── advice.py                 # 模型决策绑定、向听回退与局部副露估算
│   ├── mortal_advice.py          # 本地 Mortal-S42 PyTorch 推理封装
│   ├── mortal_runtime/           # Mortal 模型定义与内置官方 libriichi Rust 源码
│   ├── auto_discard.py           # 拟人轨迹自动打、南四/西入策略与安全护栏
│   ├── cdp_client.py             # 零依赖纯标准库 CDP 协议客户端与后台虚拟鼠标
│   ├── confirmation.py           # 非阻塞缺失/歧义信息交互确认与历史重放
│   ├── reaction_prompt.py        # 吃/碰/杠/立直/和牌按钮与选择面板识别
│   ├── settlement_screen.py      # 局间结算页检测与双页确认
│   └── capture_stream.py         # WGC / CDP 混合采集与多窗口前台优选
├── tools/
│   ├── check_standalone.py       # 仓库自包含与资产完整性验证脚本
│   ├── build_encoder.py          # 从内置 Rust 源码构建 libriichi 编码器
│   ├── build_calibration_profile.py  # 标注截图导出为 .npz 特征库
│   └── setup_vision.sh           # WSL Tesseract 与虚拟环境初始化脚本
├── hand_recognizer.py            # 独立手牌定位与留一法验证工具
├── scoreboard.py                 # 记分板 OCR 与 100,000 点守恒纠错
└── replay_snapshot.py            # 雀魂牌谱 JSON 公开状态提取工具
```

---

## 📄 许可与声明

- Mortal 推理运行时及官方 `libriichi` 源码许可详见 [`simulation_assistant/mortal_runtime/LICENSE`](simulation_assistant/mortal_runtime/LICENSE) 与 [`UPSTREAM-NOTICE`](simulation_assistant/mortal_runtime/UPSTREAM-NOTICE)。
- Mortal-S42 模型权重许可与声明详见 [`weights/LICENSE`](weights/LICENSE) 与 [`weights/NOTICE`](weights/NOTICE)。
- 本项目仅面向立直麻将视觉识别、牌局重建与 AI 决策分析的本地学习与研究场景，请自觉遵守游戏平台服务条款。
