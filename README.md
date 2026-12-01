# 第二方向：半监督超声病灶分割（BCP 改进与系统化消融总库）

> 本仓库为课题工作区 `/home/zyf/Desktop/第二方向` 的**纯代码 + 划分名单 + 最佳权重评测结果 + 实时进展镜像库**。  
> 目的：让任何协作者或 AI 助手无需访问训练服务器，即可完整理解**研究目标、统一实验协议、已完成的全量对比实验、前期失败诊断、正在进行的第二批 10 沙盒 5 通道并行消融，以及每一步代码与指标变更**。  
> **仓库体积约束**：不上传模型权重（`*.pth`）、原始数据集图片或超大 TensorBoard/文本日志；每个实验仅保留配置与**验证集选出的最佳权重一次性测试结果**（`config.json`、`test_metrics.json`、`run_summary.json`）。

---

## 1. 任务目标与统一公平实验协议

### 1.1 研究目标
围绕 **BCP (Bidirectional Copy-Paste, CVPR 2023)** 半监督医学图像分割框架，面向**低对比度、斑点噪声强、边界模糊的超声病灶分割**，通过严格单变量消融与渐进叠加，寻找在 **4 个超声数据集 × 2 个标注比例（共 8 格）** 上均能稳定超越原版 BCP 及当前最强对比方法（`β-FFT` / `AD-MT` / `ABD`）的**模块化、可解释、可消融、可画模块图**的改进方法。

### 1.2 统一实验协议（所有对比基线与创新沙盒严格对齐）
- **数据集（共 4 个，全量固定 2D PNG，数值与 `semi_supervised_splits/*/seed1337/split_info.json` 严格一致）**：
  - `BUSI`（乳腺超声，`train=517`）：`10% = 52 labeled / 465 unlabeled`、`20% = 103 labeled / 414 unlabeled`、`val = 64`、`test = 66`
  - `DDTI`（甲状腺超声，`train=509`）：`10% = 51 labeled / 458 unlabeled`、`20% = 102 labeled / 407 unlabeled`、`val = 63`、`test = 65`
  - `TN3K`（甲状腺结节超声，`train=2303`）：`10% = 230 labeled / 2073 unlabeled`、`20% = 461 labeled / 1842 unlabeled`、`val = 576`、`test = 614`
  - `BUSI-WHU`（乳腺超声外部验证，`train=647`）：`10% = 65 labeled / 582 unlabeled`、`20% = 129 labeled / 518 unlabeled`、`val = 139`、`test = 141`
  - 全部病例名单固定在 `semi_supervised_splits/<DATASET>/seed1337/` 下（无跨方法数据划分差异）。
- **骨干网络与训练设置**：
  - 主干：2D `UNet_2d`（`1.8265M` 参数，`in_chns=1, class_num=2`，输入 `256×256`）
  - 确定性种子：`seed=1337`，全流程固定 `DataLoader` 生成器与 cuDNN 确定性（详见 `semi/repro.py`）
  - BCP 组训练节奏：`10,000` 步预训练 + `30,000` 步自训练（`batch=24 = 12 labeled + 12 unlabeled`，`SGD lr=0.01`）
  - 权重选择与评测边界：**仅按验证集 `val_dice` 保存最佳权重 `unet_best_model.pth`**，训练结束后加载该最佳权重**在测试集一次性单遍评测**（绝不拿测试集调参或选模型）。

---

## 2. 已完成的实验（一）：全量 13 个对比方法基准（97 格最佳权重重测核对完毕）

> 数据来源：`docs/全量对比模型重测核对表_20261201.md`（2026-12-01 对 97 个正式 `seedfix-r1` 最佳权重统一重测，与原始 `test_metrics.json` 最大差异 `max|ΔDice| = 1.13e-4`）。

### 2.1 半监督对比方法测试集 Dice (%) ↑（9 个全量 8/8 完赛方法 + 3 个部分方法）

| 方法 | 8 格均值 | BUSI 10% | BUSI 20% | DDTI 10% | DDTI 20% | TN3K 10% | TN3K 20% | BUSI-WHU 10% | BUSI-WHU 20% | 代码目录 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **β-FFT** | **75.40** | **67.74** | 70.10 | 71.12 | 69.87 | 76.51 | 78.14 | **85.88** | 83.85 | `对比/beta-FFT-main` |
| **AD-MT** | 75.03 | 60.09 | 68.68 | **74.79** | **76.58** | **76.74** | 78.20 | 82.12 | 83.00 | `对比/AD-MT-main` |
| **ABD** | 74.51 | 65.51 | **71.68** | 65.40 | 72.25 | 75.50 | **79.01** | 82.23 | **84.53** | `对比/ABD` |
| **ICT** | 73.02 | 64.05 | 69.49 | 68.17 | 69.86 | 74.07 | 77.40 | 78.82 | 82.29 | `对比/ICT` |
| **BCP（本课题基线）** | **72.23** | **60.36** | **67.60** | **62.87** | **68.47** | **73.02** | **77.69** | **83.56** | **84.30** | `对比/BCP` |
| MC-Net+ | 66.37 | 48.26 | 60.12 | 54.51 | 65.58 | 70.37 | 75.66 | 77.50 | 78.94 | `对比/MC-Net` |
| URPC | 65.02 | 49.93 | 58.29 | 49.39 | 62.08 | 70.35 | 75.25 | 75.32 | 79.58 | `对比/SSL4MIS` |
| UA-MT | 64.20 | 53.39 | 57.62 | 50.92 | 53.99 | 68.72 | 73.42 | 76.48 | 79.06 | `对比/UA-MT-master` |
| MeanTeacher | 62.96 | 47.41 | 59.34 | 51.31 | 50.65 | 67.63 | 74.71 | 75.37 | 77.26 | `对比/MeanTeacher_SSL4MIS` |
| CPS | 62.21 | 46.99 | 58.54 | 55.58 | 64.56 | 63.02 | 64.31 | 70.43 | 74.22 | `对比/CPS_TorchSemiSeg` |
| CSC-PA（部分） | — | 65.17 | 66.51 | 67.73 | — | — | — | — | — | `对比/CSC-PA` |
| RA-BUSSeg（部分） | — | 61.51 | 65.18 | — | — | — | — | — | — | `对比/RA-BUSSeg` |

### 2.2 全监督上下界 `UNet-Sup`（`对比/UNet_SupOnly`）
| 数据集 | 10% Test Dice / IoU / HD95 | 20% Test Dice / IoU / HD95 | 100% Full-Sup Test Dice / IoU / HD95 |
|---|---:|---:|---:|
| BUSI | 45.48% / 37.46% / 168.01 | 55.73% / 47.31% / 183.45 | 67.39% / 58.84% / 134.09 |
| DDTI | 16.00% / 11.18% / 291.59 | 43.14% / 30.77% / 88.55 | 73.70% / 62.19% / 41.16 |
| TN3K | 64.81% / 54.52% / 113.54 | 72.76% / 62.66% / 92.91 | 79.15% / 70.11% / 69.55 |
| BUSI-WHU | 72.08% / 61.57% / 85.50 | 77.10% / 66.83% / 79.27 | 84.84% / 75.61% / 37.31 |

### 2.3 原版 BCP 8 格同协议 `Validation Dice` 基线（`基线/bcp_val_baseline.json`）
| 数据集 | 10% Val Dice (n_val) | 20% Val Dice (n_val) | 10% Test Dice | 20% Test Dice |
|---|---:|---:|---:|---:|
| BUSI | **72.02%** (64) | **76.97%** (64) | 60.36% | 67.60% |
| DDTI | **66.09%** (63) | **71.26%** (63) | 62.87% | 68.47% |
| TN3K | **71.89%** (576) | **75.57%** (576) | 73.02% | 77.69% |
| BUSI-WHU | **84.78%** (139) | **85.29%** (139) | 83.56% | 84.30% |

---

## 3. 已完成的实验（二）：第一批创新点（3 个，已停跑归档）与根因诊断

第一批在原始 BCP 上分别单独测试了 3 个特征/原型结构模块（均完成 `BUSI / DDTI × 10% / 20%` 共 12 格后停跑）：

| 沙盒 | 核心设计 | BUSI 10% Δtest (Δval) | BUSI 20% Δtest (Δval) | DDTI 10% Δtest (Δval) | DDTI 20% Δtest (Δval) | 状态与结论 |
|---|---|---:|---:|---:|---:|---|
| `基线/only_MLSD` | 多尺度局部-周围差分特征块 | `+2.74` (`+0.79`) | `-0.46` (`-1.83`) | `+1.37` (`+3.50`) | `-3.81` (`-1.59`) | 已停跑：10% 涨分但 20% 明显掉点 |
| `基线/only_CFAF` | 跨尺度双向互导 + 仲裁融合头 | `-2.14` (`+1.97`) | `-0.21` (`+0.52`) | `+2.46` (`+3.66`) | `+0.83` (`-1.13`) | 已停跑：BUSI 10% 负增益且辅助头损害预训练 |
| `基线/only_FSPC` | 前景-外围环带三元原型校准 | `+3.16` (`+2.01`) | `-2.98` (`-0.40`) | `+0.22` (`+2.00`) | `-1.35` (`-0.39`) | 已停跑：20% 泛化下滑 |

### 关键实证诊断发现（决定第二批策略转向）
1. **结构分支塌缩与辅助监督冲突**：对 `only_CFAF` 做分支诊断发现两分支像素分歧仅 `0.23%–0.52%`（几乎塌缩）；在 `DDTI 20%` 置 `aux_weight=0` 重跑预训练后，`pre_best_val` 从 `62.38%` 恢复到 `64.07%`，但仍低于原 BCP `67.04%`，说明在 `10%–20%` 少量标注 + 恒定 `lr=0.01` 下，**非零初始化的重型静态结构模块极易拖垮早期特征学习**。
2. **多视图分歧 vs 单视图低置信度探针（CPU 实测）**：在原 BCP 最佳权重上对比“原图 / 水平翻转 / 224缩放 / 288缩放”四视图分歧与单视图置信度：
   - **同标记预算下，零成本单视图低置信度（`1 - |2p0 - 1|`）在 4/4 设置上的错分检出均优于四视图分歧与尺度变换**。
   - 难例归因：BUSI `10%` 验证集 `<0.50 Dice` 难例中，平均 **`93.6%` 的漏分像素在四个弱视图里都被一致判为背景**；DDTI `10%` 难例中 **`57.0%` 的误分像素四视图一致判为前景**。说明仅靠弱几何多视图无法救回大片系统性漏分。
3. **验证集 vs 测试集相关性审计（以上 12 格实测）**：`Δval` 与 `Δtest` 涨跌方向一致率 **9/12 (75.0%)**，Pearson `r = 0.560`、Spearman `ρ = 0.636`；但 `BUSI (64张)`、`DDTI (63张)` 极小验证集存在 `±1–1.5%` 波动（如 `only_CFAF DDTI 20%` 为 `Δval=-1.13%` 但 `Δtest=+0.83%`）。因此第二批采用**严格无测试集泄露的防误杀分档验证集熔断阈值**：`BUSI / DDTI` 允许 `-1.50%`，`TN3K / BUSI-WHU` 允许 `-1.00%`。
4. **对比榜揭示的核心启示**：同样使用未改结构的 `1.8265M` `UNet_2d`，`β-FFT (75.40%)` / `AD-MT (75.03%)` / `ABD (74.51%)` 比 `BCP (72.23%)` 高 2.3–3.2 个百分点——说明**混合/监督/强弱流/伪标签策略优先级高于单纯堆网络结构；结构改动若要做，必须坚持轻量化、零初始化残差和对准真实超声痛点**。

---

## 4. 当前正在进行的任务：第二批 10 沙盒 5 通道并行候选池

当前由 `基线/dispatch_bcp_pool_queue.py` 在单卡 RTX 3090 (24GB) 上以 **5 通道并发（总显存硬上限 `20,000 MB`）** + **防误杀验证集熔断（`BUSI/DDTI > 1.50%`、`TN3K/BUSI-WHU > 1.00%`）** 自动调度运行。最新实时进度见 [`LIVE_STATUS.md`](./LIVE_STATUS.md)。

| 池序号 | 沙盒目录 | 类别 | 核心模块 / 实现说明（真实边界） | 核心代码路径 | 参数量 |
|---:|---|---|---|---|---:|
| 1 | `基线/only_ConfMixSup` | 训练/监督 | **#1 单视图置信度降权简版**：无标注源像素按教师单视图置信度对硬伪标签同步加权 `Dice + CE`（当前 `soft_weight=0.0`，先单独验证降权收益） | `code/ACDC_BCP_train.py`, `code/networks/modules_conf_mixsup.py` | 1.8265M |
| 2 | `基线/ctrl_SpatialStrong` | 配对对照 | **#4 的空域强增强配对对照**：同混合/同预算，学生看普通空域 gamma/对比度/位移/斑点噪声/模糊，不含小波，用来验证小波子带是否真优于普通强增强 | `code/ACDC_BCP_train.py`, `code/networks/modules_spatial_strong.py` | 1.8265M |
| 3 | `基线/only_WSP_Dual` | 频域/强弱双流 | **#4 小波子带结构保持强弱双流**：Teacher 看弱视图，Student 看 2D Haar DWT/IDWT 仅扰动风格与局部斑点高频的强视图（`apply_prob=0.85`） | `code/ACDC_BCP_train.py`, `code/networks/modules_wsp_dual.py` | 1.8265M |
| 4 | `基线/only_HIP_BCP` | 混合掩膜 | **#2 前景完整性引导固定面积随机矩形混合**：在可靠前景连通块中心附近采样带随机抖动的小范围 `2/3×2/3` 矩形掩膜（首版无粗网格/高熵保护） | `code/ACDC_BCP_train.py`, `code/networks/modules_hip_mix.py` | 1.8265M |
| 5 | `基线/only_UMS_BCP` | 混合掩膜 | **#3 尺度自适应金字塔切块**：按前景预测尺度自适应切换粗/中/细粒度区域混合 | `code/ACDC_BCP_train.py`, `code/networks/modules_ums_mix.py` | 1.8265M |
| 6 | `基线/only_DACR_Head` | 结构头 | **#7 多尺度空洞上下文零初始化修正头**：瓶颈/解码末端并联 `d=1,3,6` 空洞卷积 + GroupNorm + 严格零初始化 `alpha=0` 残差修正，`aux=0` | `code/networks/unet.py`, `code/networks/modules_dacr.py` | 1.8457M |
| 7 | `基线/only_FeatDrop` | 特征扰动 | **#6 共享解码器瓶颈双掩码扰动**：编码后共享同一解码器做干净→瓶颈 Channel Dropout + DropBlock 单向特征一致性（非原双头/特征对齐） | `code/ACDC_BCP_train.py`, `code/networks/modules_feat_drop.py` | 1.8265M |
| 8 | `基线/only_WFD_Skip` | 频空结构 | **#8 小波频空解耦跳连注意力块**：在 `x1, x2` 跳连上做 Haar 分解，低频通道注意 + 高频空间门控，零初始化 `gamma` | `code/networks/unet.py`, `code/networks/modules_wfd_skip.py` | 1.8605M |
| 9 | `基线/only_DualStrong` | 双强流 | **#5 频空异质双强流协同**：外观/空域流 + 结构/频域小波流双向互监督一致性 | `code/ACDC_BCP_train.py`, `code/networks/modules_dual_strong.py` | 1.8265M |
| 10 | `基线/only_DC_UNet` | 双路架构 | **#9 结构隔离双路径凸组合网络**：Detail 路径与阻断浅层直连的 Context 路径凸组合路由（附 `基线/DC_UNet/diagnose_branches.py` 分支核查） | `code/networks/unet.py`, `code/networks/modules_dcunet.py` | 2.4605M |

---

## 5. 后续储备方向（待第二批结果筛出胜出机制后再决定叠加或扩展）
1. **超声各向异性扩散 / 热传导残差头（Perona-Malik 物理先验）**：针对超声斑点噪声与模糊边界（`93.6%` 一致漏分），在解码末端引入 1–2 步可微非线性扩散残差更新（病灶内强平滑去斑、大梯度边缘处抑制扩散防外溢），可严格零初始化。
2. **特征亲和度图拉普拉斯伪标签扩散（图论先验，零推理开销）**：仅训练期利用特征相似度构造局部亲和图拉普拉斯，将高置信病灶核心沿低对比同质区域柔和外扩，修正“只圈出中心一小块”。
3. **保相自适应傅里叶 BCP / 瓶颈层超轻 2D-SSM**：利用超声相位谱载几何结构、幅值谱载机器增益的物理先验做置信度自适应幅值扰动（对标榜一 `β-FFT`）；或仅在 `16×16` 瓶颈以零初始化残差做线性全局扫描。

---

## 6. 仓库目录与协作 AI 导航

```text
.
├── README.md                              # 本总览说明（AI 入口文档）
├── LIVE_STATUS.md                         # 自动同步的实时运行状态、已完成 Val/Test 指标与熔断判定
├── CHANGELOG.md                           # 每次自动/手动提交的变更摘要
├── requirements.txt                       # 运行依赖清单（基于 PyTorch + CUDA 环境）
├── SPLIT_MANIFEST.json                    # 原始数据划分总清单（所有沙盒启动完整性校验必需）
├── publish_bcp_create.py                  # BCP_create 状态看板发布脚本
├── sync_second_repo.py                    # 纯代码+结果允许清单镜像与 GitHub 自动同步脚本
├── semi/                                  # 公共数据加载(common.py)、可复现性(repro.py)与清单定义
├── semi_supervised_splits/                # 4 数据集 × seed1337 固定 labeled/unlabeled/val/test 名单
├── tools/                                 # 划分生成、显存测速、后处理与重测工具
├── docs/                                  # 历次全量对比重测报告与超参显存耗时总表
├── runs/                                  # 13 个对比基线的统一启动与重测评估入口脚本
├── 对比/                                   # 13 个对比基线源码与各自 result/*/*/seed1337/seedfix-r1/*.json
└── 基线/                                   # 创新沙盒调度器、bcp_val_baseline.json 与 14 个沙盒源码及结果 JSON
    ├── dispatch_bcp_pool_queue.py         # 5 通道 + 分档验证集熔断主调度器（使用 sys.executable 可跨机运行）
    ├── dispatch_bcp_create_queue.py       # 第一批旧调度器（已停跑归档）
    ├── bcp_val_baseline.json              # 原版 BCP 8 格同协议 Validation Dice 基准
    ├── only_MLSD / only_CFAF / only_FSPC  # 第一批（已停跑归档）
    └── only_ConfMixSup ... only_DC_UNet   # 第二批 10 沙盒（+ 辅助诊断版 DC_UNet）
```

> **协作说明**：本仓库配置了变化触发式自动同步（检测到代码、文档、配置或新完成结果 `*.json` 变更后自动更新 `LIVE_STATUS.md`、记录 `CHANGELOG.md` 并推送到 `main`）。如需审查最新代码改动，直接查看最近 `git log` / diff 即可。
---

## 7. 独立克隆运行指南（Quick Start）

本仓库除原始图像数据集外，已包含运行全部实验所需的**源码、依赖清单、`SPLIT_MANIFEST.json`、`semi_supervised_splits/` 固定名单及 `runs/` 启动器**；将仓库单独 `git clone` 到另一台有 GPU 的机器后，按以下步骤即可直接运行：

### 7.1 安装环境
```bash
git clone https://github.com/Cc-zyf/second.git
cd second
pip install -r requirements.txt
```

### 7.2 准备本地数据集目录（需自行放置）
在仓库根目录下准备 `数据集/当前/`（或创建软链接指向本地数据盘）：
```text
数据集/当前/
├── BUSI/{train,val,test}/{img,mask}/*.png
├── DDTI/{train,val,test}/{img,mask}/*.png
├── TN3K/{train,val,test}/{img,mask}/*.png
└── BUSI-WHU/{train,val,test}/{images,masks,metadata.csv}
```

### 7.3 启动自检与单沙盒训练
```bash
# 1) 无需数据集即可做启动预检（验证模块构建、参数量与配置读取）
python 基线/only_ConfMixSup/run.py --dataset BUSI --ratio 10 --dry-run
python 基线/dispatch_bcp_pool_queue.py --dry-run

# 2) 备齐 数据集/当前/ 后，直接运行单个创新沙盒（10k pre_train + 30k self_train + 自动测试）
python 基线/only_ConfMixSup/run.py --dataset BUSI --ratio 10 --tag seedfix-r1

# 3) 或启动 5 通道 + 分档验证集熔断自动调度器（按显存上限 20GB 调度 10 个第二批沙盒）
python 基线/dispatch_bcp_pool_queue.py --num_channels 5 --budget 20000

# 4) 运行原始对比基线（示例：原始 BCP / β-FFT / AD-MT / ABD / UNet-Sup）
python runs/dual/run.py --method BCP --dataset BUSI --ratio 10 --tag seedfix-r1
python runs/beta_fft/run.py --dataset BUSI --ratio 10
```

> **预训练权重说明**：全部 14 个 `基线/*/` 沙盒以及 `UNet_2d` 系列的对比方法（`BCP`、`β-FFT`、`AD-MT`、`ABD`、`ICT`、`MC-Net+`、`URPC`、`UA-MT`、`MeanTeacher`、`UNet-Sup`）**均从零初始化训练，无需任何外部预训练权重即可直接开跑**；仅使用 ResNet-50 骨干的 `对比/CSC-PA` 与 `对比/RA-BUSSeg` 需按其 `models/resnet.py` 第 19 行说明自行下载并放置 ImageNet 预训练权重 `resnet50_u2pl_style.pth`。
