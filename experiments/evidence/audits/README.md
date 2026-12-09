# 审计证据索引

当前目录保留仍在使用的证据：三个回归测试依赖的源码快照、稳定版探针、2026-11-21 四组机制探针、2026-11-25 冻结编码器实验队列与 2026-11-30 P1-clean 审计与运行队列。其余历史审计已归并到 `experiments/_archive/audits_history_20261110_20261121.tar.gz`。

| 目录 | 内容 |
|---|---|
| `patch_20261110/sources/`、`eval_20261112/sources/`、`spike_20261111/sources_cleanup_20261114/` | 回归测试依赖的历史源码快照，原位保留，不随归档移动 |
| `stability_20261117/` | 共同优化控制、稳定版真实评测与两个只读探针，见 [说明](stability_20261117/README.md) 和 [真实评测](stability_20261117/REAL700_RESULTS.md) |
| `frozen_classifier_20261121/` | 冻结表示上的成对逐点分类探针，见 [说明](frozen_classifier_20261121/README.md) |
| `frozen_readout_20261121/` | 冻结编码器的小型读出探针，见 [说明](frozen_readout_20261121/README.md) |
| `context_ablation_20261121/` | 固定异常点与冻结探针的配对上下文消融，见 [说明](context_ablation_20261121/README.md) |
| `residual_readout_20261121/` | 残差读出探针，见 [说明](residual_readout_20261121/README.md) |
| `p2_frozen_classifier_20261125/` | P2 冻结分类探针与 P1 未遮挡原头微调队列及日志，结果见 [实验记录](../../../实验记录.md#冻结编码器实验2026-11-25) |
| `p1_clean_20261130/` | 400k 冲突点全量核查、真实 700 条场景分层复核与 P1-clean 正式训练评测队列（已完成），见 [说明](p1_clean_20261130/README.md) |
| `layer2_norm_probe_20261202/` | 残差流激活爆炸诊断、31 条重灾区清单、700 条快速探针、80k 出口归一化五方证伪、400k 逐层 GEGLU 解剖与 `Peri-LN`（Arm 4A/4B）对照，见 [说明](layer2_norm_probe_20261202/README.md) |
| `decision_probes_20261208/` | 官方单变量权重零爆炸与步数/谱范数审计、400k `P0` vs `P1-clean` 冻结骨干分类探针（含 UCR 官方 `Recall_T` 反转）与清洗后 `P1-clean` 显式残差读出探针，见 [说明](decision_probes_20261208/README.md) |

## 归档包

`experiments/_archive/audits_history_20261110_20261121.tar.gz` 含 177 个文件：

- 日期目录：`bench_20261111`、`bucket_review_20261111`、`docs_review_20261111`、`padding_20261110`、`parallel_20261110`、`eval_20261114`、`spike_20261114`、`p1_20261115`、`p1_failure_20261116`。
- 根级清理与提案：`CLEANUP_20261116.md`、`CLEANUP_20261121.md`、`RUN_CLEANUP_PROPOSAL.md`、`cleanup_20261116.json`、`cleanup_20261121.{json,py}`、`run_cleanup_execution_20261116.json`、`run_cleanup_proposal_20261116.json`、`run_cleanup_proposal_checkpoint_checks_20261116.json`。
- `stability_20261117/` 中除两份文档和两份探针外的启动、日志、结构映射与队列文件。

解包后按同名相对路径引用。日期目录里的路径、参数、状态和章节号按报告日期解释。历史清理账本见 [cleanup_20261124.json](../../_archive/cleanup_20261124.json) / [CLEANUP_20261124.md](../../_archive/CLEANUP_20261124.md)，2026-12-07 增量清理与压缩账本见 [cleanup_20261207.json](../../_archive/cleanup_20261207.json) / [CLEANUP_20261207.md](../../_archive/CLEANUP_20261207.md)。

当前运行、方法和检测成绩分别见[实验记录](../../../实验记录.md)、[工程规范](../EXPERIMENT_SPEC.md)和[结果表](../RESULTS.md)。
