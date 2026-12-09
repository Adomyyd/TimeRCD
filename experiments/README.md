# Time-RCD 实验框架

当前框架只支持 **P0** 与 **P1-clean**。P0 学习遮挡观测的重构与异常分类；P1-clean 额外学习正常参考，并在正常参考损失中排除 `Y=0` 且 `|X-X0|>1e-5` 的冲突点，分母固定为全部有效遮挡点。

P1、P2、Peri-LN、旧 padding 对照和原 400k 训练路线已退役。历史结论与最小证据见 [evidence/README.md](evidence/README.md)，旧源码由 Git 基线 `50839e2` 追溯。

## 目录

| 路径 | 职责 |
|---|---|
| `timercd_lab/` | 唯一实验框架：配置、数据、模型、训练、评测、诊断、产物与 legacy 读取 |
| `configs/methods/` | P0/P1-clean 方法定义 |
| `configs/protocols/` | 数据划分与优化协议 |
| `configs/runtimes/` | 单卡/双卡运行方式 |
| `configs/evaluation/` | 官方 700 条真实序列评测协议 |
| `tests/` | 单元、新旧数值对照、训练恢复与 legacy 加载测试 |
| `data/400k/` | 共享 400k 数据、manifest 与 mmap 缓存，不提交 Git |
| `checkpoints/legacy/` | 历史 P0/P1-clean best 权重，不提交 Git |
| `runs/` | 新框架统一运行产物，不提交 Git |
| `evidence/` | 最小科研证据，不参与执行 |
| `archive/` | 历史归档包与迁移/清理账本 |

## 环境检查

命令从仓库根目录执行：

```bash
python -m experiments.timercd_lab doctor
python -m experiments.timercd_lab validate --method p0 --runtime dual_gpu
python -m experiments.timercd_lab validate --method p1_clean --runtime dual_gpu
python -m pytest experiments/tests -q
```

`doctor` 检查数据、manifest、CUDA 和可见 GPU，不启动训练。

## 冒烟与短时基准

```bash
python -m experiments.timercd_lab smoke \
  --method p0 --runtime single_gpu --run-id p0_smoke_001

python -m experiments.timercd_lab bench \
  --method p0 --runtime dual_gpu --batches 30 --run-id p0_bench_001
```

每个 run 保存解析后的配置、命令、环境、状态、数据清单和指标。已有 run 目录拒绝覆盖。

## 正式训练

```bash
python -m experiments.timercd_lab train \
  --method p0 --protocol stable_400k --runtime dual_gpu \
  --run-id p0_stable_001 --checkpoint-keep-last 2 \
  --diagnostics --diagnostic-detailed --diagnostic-start-epoch 0 \
  --diagnostic-detail-interval 100 --diagnostic-snapshot-interval 250 \
  --diagnostic-max-events 12

python -m experiments.timercd_lab train \
  --method p1_clean --protocol stable_400k --runtime dual_gpu \
  --run-id p1_clean_stable_001 --checkpoint-keep-last 2
```

物理 GPU 通过 `CUDA_VISIBLE_DEVICES` 选择，`--runtime dual_gpu` 使用可见卡中的前两张。稳定协议保持总 batch 32、长度分桶、seed72、FP32、AdamW、梯度裁剪 5、warmup-cosine 和早停设置。

## 评测

评测新框架训练结果：

```bash
python -m experiments.timercd_lab evaluate \
  --run p0_stable_001 --protocol official_real700 --runtime dual_gpu \
  --run-id p0_stable_001_eval_real700
```

读取历史权重：

```bash
python -m experiments.timercd_lab evaluate \
  --legacy-checkpoint experiments/checkpoints/legacy/p0_stable_20261117/best.pth \
  --method p0 --protocol official_real700 --runtime dual_gpu \
  --run-id p0_legacy_20261117_eval_real700
```

官方评测固定 700 条 `TSB-AD-U`、5000 点窗口和既有指标协议。默认不保存逐序列分数缓存，只保留指标与汇总表。

## 运行记录

```bash
python -m experiments.timercd_lab runs list
python -m experiments.timercd_lab runs inspect p0_stable_001
```

状态以 `runs/<run-id>/status.json` 为准；`runs/registry.jsonl` 只记录新框架的追加事件。

## 配置与数值约束

方法、协议和运行时配置分层合成，来源见 `configs/`。P0/P1-clean 的数学定义、P1-clean 冲突过滤与固定分母、官方评测协议均冻结。`tests/golden/` 保存旧实现生成的固定 batch 输出、损失、梯度和单步更新基准；修改核心实现后必须通过数值对照。
