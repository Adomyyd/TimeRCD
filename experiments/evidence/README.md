# 最小科研证据

本目录只保留追溯结论所需的配置、状态、环境、指标和审计结果，不参与实验执行。

| 目录 | 内容 |
|---|---|
| `legacy_runs/` | 旧 run 的配置、状态、环境和 metrics；不含 epoch 权重与原始分数缓存 |
| `audits/` | 历史审计说明、结果 JSON、汇总 CSV、压缩日志及 probe4 脚本 |
| `original_400k_stop/` | 原 400k 路线停止记录 |
| `legacy_registry.jsonl` | 旧 registry 原样快照，仅作历史记录 |

稳定 P0/P1-clean 的可评测权重位于 `checkpoints/legacy/`。P1、P2、Peri-LN 等已退役实验的详细源码由 Git 基线 `50839e2` 追溯，既有 tar 包位于 `archive/`。

迁移账本：`archive/v10_migration_20261209.json`。
