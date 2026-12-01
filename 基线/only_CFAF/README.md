# only_CFAF 实验沙盒

- **定位**：`BCP + Innovation 2: Cross-Scale Bidirectional Guidance & Feature-Arbitrated Fusion Head (CFAF)`（与 `对比/BCP` 及其余沙盒完全隔离）
- **核心模块源码**：`code/networks/modules_cfaf.py` 与 `code/networks/unet.py`
- **训练协议**：与原始 BCP 完全对齐（`10,000` 步预训练 + `30,000` 步自训练，`256×256`，`batch=24 (12+12)`，`SGD lr=0.01`，`seed=1337`）
- **结果保存路径规范**：
  `result/<BUSI|DDTI|TN3K|BUSI-WHU>/<10pct|20pct>/seed1337/seedfix-r1/`
  自动生成并保留：
  - `self_train/unet_best_model.pth`（自动清理其余中间 `.pth`，仅留 1 个最佳权重）
  - `train.log`、`config.json`
  - `test_metrics.json`（含逐图 `per_sample` 及 `pred_fg_px` / `gt_fg_px`）
  - `training_curve.csv`、`training_curve.png`
  - `run_summary.json`（含训练耗时、峰值显存、推理参数量、FLOPs、单图推理耗时）

## 启动示例

```bash
PY=/home/zyf/anaconda3/envs/mamba/bin/python

# Dry-run 检查
$PY /home/zyf/Desktop/第二方向/基线/only_CFAF/run.py --dataset BUSI --ratio 10 --dry-run

# 正式训练单格
$PY /home/zyf/Desktop/第二方向/基线/only_CFAF/run.py --dataset BUSI --ratio 10 --tag seedfix-r1
```
