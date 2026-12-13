# combo_DualStrong_DACR

- **组合构成**：`#5 only_DualStrong`（异质双强视图一致性学习） + `#7 only_DACR_Head`（多尺度空洞上下文零初始化修正头，aux=0）
- **统一协议**：`seed=1337`、`256x256`、`10k pre_train + 30k self_train`、`batch=24 (12+12)`、`SGD lr=0.01`、`num_workers=4`
- **选模规则**：仅依据验证集 `val_dice` 选模，测试集严格单次评估
