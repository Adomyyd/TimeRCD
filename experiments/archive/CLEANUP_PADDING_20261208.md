# 2026-12-08 历史 padding 产物清理

在将 padding 最终结论补入根目录《实验记录》、`experiments/ablation_v9/RESULTS.md` 与稳定训练审计说明后，清理已结案的历史 P0 padding 对照中不再需要的权重和逐序列分数缓存。

## 清理范围

- 删除 `p0_official_dp_20261111_003608` 与 `p0_ignore_dp_20261112_170107` 的全部 4 份 checkpoint。
- 删除两组配对评测 run 的 `scores/*.npz`。
- 共删除 **1804 个文件**，合计 **2035.84 MiB**。

## 保留

- 两组训练与评测的 `config.json`、`status.json`、manifest、日志和 `metrics/`。
- `eval.json`、`per_series.csv`、`domain_summary.csv` 等全部结果表。
- registry 记录、稳定版 P0/P1/P2 与 P1-clean 的全部权重和评测产物。

逐文件大小与 SHA-256 见 [cleanup_padding_20261208.json](cleanup_padding_20261208.json)。历史数值仍可由保留的指标表复核；如需重新生成逐序列分数，可从原始数据与保留配置重跑评测。
