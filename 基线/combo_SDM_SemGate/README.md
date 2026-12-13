# combo_SDM_NormalSample

- 第三点 v2：DualStrong + DACR + 对称符号距离引导的边界内外法向特征采样模块 (SDNS)
- 关键设计：256×256 对称截断 SDF (R=24 px) 监督 SDMHead -> 沿截断法线 ±4 px 在 d4 特征图采样内外组织差异特征 -> 边界带门控 + 末层零初始化残差送入 DACR_Head；不翻转教师伪标签。
