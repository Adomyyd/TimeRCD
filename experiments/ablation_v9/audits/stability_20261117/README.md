# 共同稳定训练与模块归并（2026-11-17）

用户授权 P0/P1 从头训练并启用诊断，后要求减少 src 文件。两组训练及 700 条真实序列的配对评测均已完成。[检测结果](REAL700_RESULTS.md)与[总表](../../RESULTS.md)使用各自 best。P2 于 2026-11-21 至 11-23 以同协议单独训练，11-24 完成同范围评测，见[实验记录](../../../../实验记录.md)。

## 协议与证据

P0 正常完成后自动启动 P1，失败或中断时队列停止。两组在启动前均校验源码和配置 SHA256，本次任务为训练和逐轮验证。固定设置、调度、诊断及检查点定义见 [运行说明](../../RUNTIME_NOTES.md)。

启动记录、源码快照、队列状态、结构映射、测试日志和短测记录都在 `experiments/_archive/audits_history_20261110_20261121.tar.gz` 的 `stability_20261117/` 下，按同名文件引用。

## 文件归并

本轮整理前 src 有 17 个 Python 文件（含新增优化控制及 `__init__`），归并后 10 个：config、data、models、losses、train、diagnostics、evaluate、benchmark_eval、metric_worker 和 `__init__`。不保留兼容转发模块。映射和原 hash 见归档包内 `stability_20261117/structure_mapping.json`。历史审计源码保留原字节，测试使用隔离命名空间解析其旧导入。

## 检查证据

以下日志与短测记录同在归档包内。

- `tests.log`：初次 123 项通过，旧配置清单断言未包含新两份配置；修正后的 `config_recheck.log` 为 124 项全通过。
- `consolidated_tests.log`：归并后 123 项通过，剩余全尺寸测试调用遗漏新夹具参数；仅修正该调用，`structure_recheck.log` 为该项通过。合并后的 124 项均已通过，未把失败日志删除。
- `test_optimization` 覆盖 CPU/双卡 P0/P1 连续与恢复模型/Adam/RNG 及调度位置一致，裁剪方向与范数、非有限拒绝更新、历史关闭路径与配对配置。
- `fullsize_smoke.json`：正式模型、双卡 batch32×10000、前后向/裁剪/AdamW/详细诊断/rolling 现场两组均通过，峰值约 8.8–8.9 GB。首次短测脚本发生临时文件 `inspect.py` 遮蔽标准库的启动错误，改名后通过；未影响正式入口。
- 源码迁移后的活动导入无退役模块；训练期间不修改启动快照中的源码/配置。

这些检查验证实现与短程执行，不证明长期无尖峰，也不能分别估计 clip 与调度的因果贡献。11 月 21 日已按共同协议完成真实数据比较；P0/P1 总 loss 不同，不据此判优。

## 用户要求清理重启

原 125330 队列已停止，本次 P0 run 及日志/登记和启动文件已清理；原 P1 未启动。删除账本 `restart_cleanup.json` 在归档包内。日志现仅 P1 显示正常参考 loss（batch/epoch/validation 及权重提示），P0 省略。计算和配置不变，4 项 CPU/双卡 P0/P1 检查通过。

新队列 `p0_official_stable_20261117_130401` → `p1_official_stable_20261117_130401` 于 2026-11-17T13:04:01.184759+08:00 启动。启动核查时 P0 已进入训练，P1 在等待。源码快照和命令已重新生成，首批核实见归档包内 `startup_verification.json`。启动核实（2026-11-17T13:08:09.616201+08:00）：新 P0 已完成 16 批更新，实际日志不含 Normal Reference Loss，梯度防护和诊断生效；P1 显示行为由 CPU/双卡测试验证。旧 run 与对应 registry 已清理，历史实验保留。

## 只读探针

两个探针都读取两组 best，只做前向，不更新权重，脚本与结果原位保留。

- `paired_head_probe.py`：在验证集前缀上配对比较两个重构头的正常/异常目标误差与分类输出，结果见 `paired_head_probe.json`。
- `level_shift_probe.py`：在合成的孤立持续阶跃上比较检测响应，按 pre/event/post 六个带统计，结果见 `level_shift_probe.json`。阶跃后远端响应 P0 0.0401 → P1 0.0583，近端 0.1481 → 0.1810，与 P1 把新稳态拉向旧基线的判断一致。

## 运行目录清理

2026-11-21 与 11-24 两次清理后，`runs/` 保留 10 个目录：三组稳定训练及各自的真实评测、两组历史 padding 训练及配对评测。

- 稳定 P0 保留 best（19）与末轮（26）；稳定 P1 保留 best（23）与末轮（30）；稳定 P2 保留 best（33）与末轮（40）。
- 历史 padding 两组各保留 best 与末轮（official 31/38，ignore 26/33）。
- 11-21 删除稳定 P0 的 epoch 25、稳定 P1 的 epoch 29，合计 905,447,692 字节。
- 11-24 删除稳定 P1 的 epoch 0（原为首次事件前驱）、历史 padding 的中间轮次和 P2 的 epoch 39；事件张量包已随临时快照退役。
- 12-08 将 padding 最终结论补入根目录《实验记录》和 `RESULTS.md` 后，删除两组历史 padding 的全部 4 份权重与两组评测的 `scores/*.npz`，保留训练/评测元数据、日志、`metrics/` 和逐序列指标 CSV。删除账本见 `experiments/_archive/cleanup_padding_20261208.json`。

退役的完整输入 P1（`p1_official_dp_20261115_005859`）和中断的混合评测（`p0_official_stable_20261117_130401_eval_20261120_s200_r700`）已移出 runs。`experiments/_archive/retired_runs_20261121.tar.gz` 保存两目录的 36 份文件，移除前逐文件核对 SHA-256。旧 registry 记录保留用于追溯。需要复查合成序列 31454 时，可从包内恢复混合评测目录至 `runs/` 供原探针读取。中断评测不计入结果表。
