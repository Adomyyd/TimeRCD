# Time-RCD 实验框架

本框架支撑主线实验 **`P0 → P1 → P1-S → P2`**（代号约定见 [AGENTS.md](../AGENTS.md#统一实验代号约定)）：
- **`p0`**：原生 TimeRCD（15% 遮挡观测重构 + 异常分类）；
- **`p1`**：干净反事实正常参考监督（排除 `Y=0` 且 `|X-X^0| > 1e-5` 阶跃后冲突点，固定分母为全部有效遮挡点）；
- **`P0-S` / `P1-S`**：在 `p0` / `p1` 上配合稳态优化协议 `opt_80k` / `opt_400k`（`grad_accum_steps=8` + 仅 2D `weight_decay=1e-2`）；
- **`P2` 系列**：单次前向无泄漏 1D 移位盲点双路融合架构（当前冻主干消融阶段通过 `timercd_lab/train_blindspot.py` + `configs/methods/p2_*.json` 运行，定型后并入统一 CLI）。

早期已退役路线（早期未清洗正常参考版、早期仅异常块版、`Peri-LN` 等）不保留兼容层，历史证据见 [evidence/README.md](evidence/README.md)，旧源码可由 Git 基线 `50839e2` 追溯。

## 目录

| 路径 | 职责 |
|---|---|
| `timercd_lab/` | 实验框架核心：配置、数据、模型、损失、训练、评测、盲点支路（`blindspot.py` / `train_blindspot.py`）、纯分类旁路对照（`side_cls.py` / `train_side_cls.py`）、诊断与产物管理 |
| `configs/methods/` | `p0.json`、`p1.json` 及 `p2_v1_shared_r0.json` / `p2_v2_dual_r0.json` / `p2_v3a_dual_r02_mse.json` / `p2_v3b_dual_r02_bnll.json` / `p2_obs_dual_r02_mse.json` / `p2_cls_side_branch.json` |
| `configs/protocols/` | `opt_80k.json`（默认 80k 稳态协议）、`opt_400k.json`（400k 稳态协议）、`legacy_400k_wd1e5.json`（仅供复现早期 `wd=1e-5` 400k 基线） |
| `configs/runtimes/` | `single_gpu.json` / `dual_gpu.json` |
| `configs/evaluation/` | `official_real700.json`（`TSB-AD-U` 全量 700 条 5000 点滑窗官方评测协议） |
| `tests/` | 单元测试、`tests/golden/` 数值回归基准、盲点零泄漏自动求导断言、训练恢复与历史权重加载测试 |
| `data/400k/` | 共享 400k 合成语料、manifest 与 mmap 缓存（只读，不提交 Git） |
| `checkpoints/legacy/` | 历史 400k `P0` / `P1` 权重（只读，不提交 Git） |
| `runs/` | 统一运行产物（只读历史目录不改名，不提交 Git） |
| `evidence/` & `archive/` | 科研裁决证据与历史归档包（只读） |

## 环境检查与回归测试

所有命令从仓库根目录执行：

```bash
python -m experiments.timercd_lab doctor
python -m experiments.timercd_lab validate --method p0 --protocol opt_80k --runtime dual_gpu
python -m experiments.timercd_lab validate --method p1 --protocol opt_80k --runtime dual_gpu
python -m pytest experiments/tests -q
```

`doctor` 仅检查数据、manifest、CUDA 和可见 GPU，不启动训练。

## 冒烟与短时基准

```bash
python -m experiments.timercd_lab smoke \
  --method p0 --protocol opt_80k --runtime single_gpu --run-id p0_smoke_001

python -m experiments.timercd_lab bench \
  --method p1 --protocol opt_80k --runtime dual_gpu --batches 30 --run-id p1_bench_001
```

每个 run 保存解析后的完整配置快照、命令、环境、状态、数据清单和指标；已有 run 目录拒绝覆盖。

## 主干正式训练（`P0-S` / `P1-S`）

```bash
# 80k 稳态快筛协议（默认）
python -m experiments.timercd_lab train \
  --method p0 --protocol opt_80k --runtime dual_gpu --run-id p0_s_80k_001

python -m experiments.timercd_lab train \
  --method p1 --protocol opt_80k --runtime dual_gpu --run-id p1_s_80k_001

# 400k 稳态正式协议
python -m experiments.timercd_lab train \
  --method p1 --protocol opt_400k --runtime dual_gpu --run-id p1_s_400k_001 --checkpoint-keep-last 2
```

物理 GPU 通过 `CUDA_VISIBLE_DEVICES` 选择，`--runtime dual_gpu` 使用可见卡中的前两张。`opt_80k` / `opt_400k` 固定使用 `batch_size=32`、`grad_accum_steps=8`（等效总 batch 256）、仅 2D `weight_decay=1e-2`、长度分桶、FP32、梯度裁剪 5 与 warmup-cosine 调度。

> 仅在需要复现早期未稳态化 `wd=1e-5, ga=1` 基线时才显式指定 `--protocol legacy_400k_wd1e5`。

## `P2` 盲点支路冻主干训练（定型过渡入口）

```bash
python experiments/timercd_lab/train_blindspot.py \
  --config experiments/configs/methods/p2_v3a_dual_r02_mse.json \
  --run-id p2_v3a_80k_001
```

## 评测与运行记录

```bash
# 评测新框架训练结果
python -m experiments.timercd_lab evaluate \
  --run p1_s_80k_001 --protocol official_real700 --runtime dual_gpu \
  --run-id p1_s_80k_001_eval_real700

# 读取历史权重
python -m experiments.timercd_lab evaluate \
  --legacy-checkpoint experiments/checkpoints/legacy/p1_clean_stable_20261130/best.pth \
  --method p1 --protocol official_real700 --runtime dual_gpu \
  --run-id p1_legacy_eval_real700

# 查看运行记录
python -m experiments.timercd_lab runs list
python -m experiments.timercd_lab runs inspect p1_s_80k_001
```

官方评测固定 700 条 `TSB-AD-U`、5000 点滑窗和既有 `OfficialMetricWorker` 多进程协议，默认不保存逐序列分数缓存。

## 配置与数值约束

方法、协议和运行时配置分层合成，来源见 `configs/`。`p0` / `p1` 的数学定义、`p1` 冲突过滤（`atol=1e-5`）与固定分母、盲点支路严格零泄漏性质以及官方评测协议均冻结。`tests/golden/` 保存固定 batch 的输出、损失、梯度和单步更新数值基准；修改核心实现后必须全量通过 `pytest`。
