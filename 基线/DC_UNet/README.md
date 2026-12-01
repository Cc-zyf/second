# DC_UNet 实验沙盒（真互补双路径 + 特征引导融合）

- **定位**：解决第一批 `only_CFAF` 两分支同质化坍缩（分歧率仅 0.23%–0.52%），构建结构隔离的细节-上下文双路径解码器与特征引导凸组合融合头，严格按 4 行消融验证。
- **核心模块**：`code/networks/modules_dcunet.py`（`ASPPContext`、`ContextDecoder`、`DualPathFusionHead`）与 `code/networks/unet.py`
- **4 行对照命令**：
  1. 原 BCP：已有基线 `对比/BCP/result/...`
  2. 双路径固定平均：`python run.py --dataset <DS> --ratio <10|20> --fusion_mode fixed_avg --disagree_soft 0`
  3. 双路径特征引导融合：`python run.py --dataset <DS> --ratio <10|20> --fusion_mode gated --disagree_soft 0`
  4. 第 3 行 + 教师分歧区软伪标签：`python run.py --dataset <DS> --ratio <10|20> --fusion_mode gated --disagree_soft 1`
- **分支互补性只读诊断**：
  `python diagnose_branches.py --dataset <DS> --ckpt result/.../self_train/unet_best_model.pth --fusion_mode gated --device cpu`
