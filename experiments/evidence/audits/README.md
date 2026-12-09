# 审计证据索引

本目录保留 v10 迁移后仍作为结论支撑的只读审计文档、结果 JSON、汇总 CSV、压缩日志及 `probe4` 脚本。2026-11-10 至 2026-11-21 的早期审计正文已归并打包至 `experiments/archive/audits_history_20261110_20261121.tar.gz`，历史训练源码统一通过 Git 基线 `50839e2` 追溯。

| 目录 | 内容 |
|---|---|
| `stability_20261117/` | 共同优化控制、稳定版 `P0/P1/P2` 真实评测与只读探针，见 [说明](stability_20261117/README.md) 与 [真实评测](stability_20261117/REAL700_RESULTS.md) |
| `frozen_classifier_20261121/` | 冻结表示上的成对逐点分类探针（`P0/P1`），见 [说明](frozen_classifier_20261121/README.md) |
| `frozen_readout_20261121/` | 冻结编码器的小型重构读出探针，见 [说明](frozen_readout_20261121/README.md) |
| `context_ablation_20261121/` | 固定异常点与冻结探针的配对上下文消融，见 [说明](context_ablation_20261121/README.md) |
| `residual_readout_20261121/` | 原始未清洗 `P1` 残差读出探针，见 [说明](residual_readout_20261121/README.md) |
| `p2_frozen_classifier_20261125/` | `P2` 冻结分类探针与 `P1` 未遮挡原头微调日志及配置归档 |
| `p1_clean_20261130/` | 400k 冲突点全量核查、真实 700 条场景分层复核与 `P1-clean` 正式训练评测说明，见 [说明](p1_clean_20261130/README.md) |
| `layer2_norm_probe_20261202/` | 残差流激活爆炸诊断、31 条重灾区清单、700 条快速探针、80k 出口归一化五方证伪、400k 逐层 GEGLU 解剖与 `Peri-LN`（Arm 4A/4B）结案报告，见 [说明](layer2_norm_probe_20261202/README.md) |
| `decision_probes_20261208/` | 官方单变量权重零爆炸与步数/谱范数审计（`Probe 1`）、400k `P0` vs `P1-clean` 冻结骨干分类探针与 UCR 反转（`Probe 2`）、清洗后显式残差读出与普通重构对照（`Probe 3/4`），见 [说明](decision_probes_20261208/README.md) |

## 归档与迁移账本

- `experiments/archive/audits_history_20261110_20261121.tar.gz`（177 个文件）：包含 `bench_20261111`、`bucket_review_20261111`、`docs_review_20261111`、`padding_20261110`、`parallel_20261110`、`eval_20261114`、`spike_20261114`、`p1_20261115`、`p1_failure_20261116` 等早期报告，解包后按同名相对路径查看。
- 历史清理与迁移账本见 [CLEANUP_20261124.md](../../archive/CLEANUP_20261124.md)、[CLEANUP_20261207.md](../../archive/CLEANUP_20261207.md)、[CLEANUP_PADDING_20261208.md](../../archive/CLEANUP_PADDING_20261208.md) 及 [MIGRATION.md](../../MIGRATION.md)。

当前运行与活跃任务见 [实验记录](../../../实验记录.md)，历史结果表与旧版工程规范见 [legacy RESULTS.md](../legacy_docs/RESULTS.md) 与 [v9 工程规范](../legacy_docs/EXPERIMENT_SPEC.md)。
