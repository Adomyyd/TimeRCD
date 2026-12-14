# Time-RCD

Time-RCD 用于时间序列异常检测，支持单变量和多变量零样本推理。本仓库同时提供合成数据生成与主线改进实验框架（`P0 → P1 → P1-S → P2`）。

## 安装

建议使用 Python 3.10+ 与本机驱动兼容的 PyTorch/CUDA。在仓库根目录激活项目环境后安装：

```bash
python -m pip install .
```

## 零样本检测

以下示例从 Hugging Face 获取单变量权重，并直接处理一条合成序列：

```python
import numpy as np
from time_rcd import TimeRCDDetector

data = np.sin(np.linspace(0, 40, 1000))
detector = TimeRCDDetector.from_pretrained(variant="uni")
scores = detector.predict(data)
print(scores.shape)  # (1000,)
```

已有本地权重时使用：

```python
detector = TimeRCDDetector.from_local(
    "best_model/pretrain_checkpoint_best_uni.pth", variant="uni"
)
scores = detector.predict(data)
```

单变量输入为 `(T,)` 或 `(T, 1)`；多变量输入为 `(T, C)` 且 `C > 1`，对应 `variant="multi"`。输出是逐时间点的异常概率，阈值由验证数据或正常数据确定。

## 实验主线与文档

所有实验命令均从仓库根目录执行。数据、权重和完整检查点需单独准备。

| 文档 / 入口 | 说明 |
|---|---|
| [AGENTS.md](AGENTS.md) | 统一实验代号约定、协作铁律与工程边界 |
| [研究问题和思路.md](研究问题和思路.md) | 研究主线、已证伪/证实命题与相关工作边界 |
| [方法设计.md](方法设计.md) | `P0 → P1 → P1-S → P2` 算法公式、消融矩阵与升格门禁 |
| [实验记录.md](实验记录.md) | 全阶段成绩单、下一步计划、运行登记与历史归档索引 |
| [experiments/README.md](experiments/README.md) | 实验框架使用手册与配置目录说明 |

详细推理参数见 [Tutorial.md](Tutorial.md)，数据生成器用法见 [dataset_gen/README.md](dataset_gen/README.md)。

## 许可证

Apache License 2.0，详见 [LICENSE](LICENSE)。
