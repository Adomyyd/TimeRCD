# Time-RCD 项目协作与工程规范

本文件定义 v10 框架下的工程与实验操作约束。研究问题、方法细节与实验结果分别只维护在各自唯一事实来源中，**禁止跨文档重复抄写结论**：

| 文档 | 唯一职责 |
|---|---|
| `AGENTS.md`（本文件） | 协作铁律、v10 入口约束、对照协议与资产保护规则 |
| [研究问题和思路](研究问题和思路.md) | 论文研究主线、命题证伪状态、下一步 RQ 与相关工作边界 |
| [方法设计](方法设计.md) | v10 冻结实现公式、目标优化/双路架构设计与升格门禁定义 |
| [实验记录](实验记录.md) | 有效基线总表、关键裁决证据摘要、活跃待办与历史归档索引 |

运行状态一律以 `experiments/runs/<run-id>/status.json`、日志和实际进程为准。历史授权仅适用于对应运行。

## 开发与运行规范

- **统一入口**：所有实验通过 `python -m experiments.timercd_lab` 执行（`doctor`、`validate`、`smoke`、`bench`、`train`、`evaluate`、`runs`），详见 [experiments/README.md](experiments/README.md)。当前冻结主干实现为 `p0` 与 `p1_clean`；已退役的 `P1`、`P2`、`Peri-LN` 等不保留兼容层，源码统一通过 Git 基线 `50839e2` 追溯。
- **配置与逻辑分离**：新方法、新优化配方或新协议通过 `experiments/configs/` 分层配置接入，不得在训练脚本里硬编码一次性分支。入口必须保存解析后的完整配置快照，并校验关键组合、损失分母与失败路径。
- **回归门禁**：修改 `experiments/timercd_lab/` 核心实现前先检查调用关系与未提交改动；修改后必须通过 `python -m pytest experiments/tests -q`（含 `tests/golden/` 数值回归基准）。
- **授权边界**：未获当前任务明确授权，不得启动或恢复正式训练、生成大规模数据、运行全量耗时评测、覆写已有 run 目录或替换官方权重。明确区分 `doctor`/`validate`/`smoke` 与正式任务。
- **环境与书写**：命令示例从仓库根目录执行，使用相对路径与 `python`。共享文档不记录主机名、GPU 型号或本机绝对路径。临时文件集中在项目内并在收尾时清理。

## 对照与评测铁律

- **同协议配对**：消融对照必须共享同一份数据与划分、采样器（长度分桶）、等效总 batch、梯度累积步数、优化器分组与权重衰减、随机种子和并行协议。主线分类 padding 固定为 `official`（历史对照已证实 `official` 与 `ignore` 平台期无可分辨差异）。
- **配置透明**：编码器 `patch_size` 与遮挡块 `mask_patch_size` 分开配置（当前均为 `16`，比例 `0.15`）。`DataParallel` 按样本分卡，先在全 batch 上完成标准化与遮挡生成，再汇总计算损失；保存不带并行包装的完整权重。诊断只观察，优化控制独立于可移除的诊断模块。
- **训练与评测分离**：训练验证（合成集）与正式检测评测（`official_real700`，700 条 `TSB-AD-U`，5000 点滑窗）严格分离。合成重构或验证损失下降本身不足以推出真实检测改善。
- **门禁不可缺项**：80k 快筛与 400k 验证均须完整核对 [方法设计](方法设计.md#6-评测协议与升格门禁) 中的全部硬门禁，尤其必须包含官方口径的 `UCR Recall-T / F1-T`、`norm_max > 50` 计数、未爆炸 669 条、11 组 macro 及关键子集（`ev_len <= 3`、`YAHOO`、`IOPS/WSD/TODS`、`zmax >= 8`）。

## 文档同步与资产保护

- **实验前后同步**：实验前在 [实验记录](实验记录.md) 登记目标与对照配置，完成后只更新事实表与状态；算法或配置接口变动同步更新 [方法设计](方法设计.md) 与 [experiments/README.md](experiments/README.md)；研究假设状态变化同步更新 [研究问题和思路](研究问题和思路.md)。
- **只读资产**：`experiments/data/`、`experiments/checkpoints/legacy/`、`experiments/evidence/` 与 `experiments/archive/` 为只读追溯资产，清理前须核实引用、影响并获授权。迁移与清理账本见 [MIGRATION.md](experiments/MIGRATION.md) 与 [archive/README.md](experiments/archive/README.md)。
