# v10 迁移说明

重构基线为 `50839e220b7b439ea78a66fb96ab42f715ab8d72`。旧 `ablation_v9` 与 `original_400k` 入口已删除，不提供旧 CLI 兼容层。

## 路径映射

| 旧路径 | 新路径 |
|---|---|
| `experiments/original_400k/data/` | `experiments/data/400k/` |
| `experiments/ablation_v9/runs/` | `experiments/runs/` |
| 稳定 P0 best | `experiments/checkpoints/legacy/p0_stable_20261117/best.pth` |
| 稳定 P1-clean best | `experiments/checkpoints/legacy/p1_clean_stable_20261130/best.pth` |
| 稳定 P1-clean recon+cls best | `experiments/checkpoints/legacy/p1_clean_stable_20261130/best_recon_cls.pth` |
| `experiments/ablation_v9/audits/` 结果与说明 | `experiments/evidence/audits/` |
| 旧 run 配置、状态与 metrics | `experiments/evidence/legacy_runs/` |
| `experiments/_archive/` | `experiments/archive/` |

400k pickle 的 SHA256 保持 `00a22b916b60a91f5561292142e7c02a3ebe9df5df528173df7c68217432b2a8`。数据移动不改变内容；manifest 内的旧 `data_path` 作为历史 provenance 保留，新配置使用 `experiments/data/400k/`。

## 历史产物

- 保留稳定 P0 与 P1-clean 的 best 权重，以及 P1-clean `best_recon_cls.pth`。
- 保留旧 run 的配置、状态、环境和 metrics。
- 保留审计 README、结果 JSON、汇总 CSV、压缩日志和 probe4 脚本。
- 删除旧 epoch、诊断快照、重复逐序列分数、旧训练路线代码、一次性队列和历史源码快照。
- 所有复制项记录 SHA256；删除项记录路径与字节数。

完整账本见 `archive/v10_migration_20261209.json`。

## 历史源码

旧实现可通过 Git 基线读取：

```bash
git show 50839e2:experiments/ablation_v9/src/train.py
git show 50839e2:experiments/ablation_v9/run_experiment.py
```

新框架不依赖旧源码快照。`tests/golden/` 是在旧实现上生成的数值基准，用于持续约束重构行为。
