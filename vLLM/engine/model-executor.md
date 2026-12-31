# EngineCore 如何选择 model executor

以下以 vLLM V1 v0.30.0 为准。启动参数 distributed_executor_backend 默认为 None，表示自动选择。引擎从并行配置得到具体的 executor 类，再交给 EngineCore 实例化。后端决定模型 worker 的组织方式；例如，uni 表示模型 worker 在 EngineCore 所在进程内执行，API server 仍可以运行在另一个进程。

| 常见部署条件 | 自动选择 | 对应类 |
| --- | --- | --- |
| 默认单卡，TP、PP、DP 均为 1 | uni | UniProcExecutor |
| 普通单机多卡并行，无 Ray placement group，使用默认 DP backend | mp | MultiprocExecutor |
| 分布式配置命中 Ray 选择分支，例如使用 Ray DP backend 或已有 Ray placement group | ray | 默认 RayDistributedExecutor |

自动选择还考虑平台和节点数。例如 CUDA 显式配置多节点时优先选择 mp；按单节点配置启动且所需设备数超过本机可用 GPU 时，会报错并提示配置 Ray 或节点数。仅安装 Ray 不会触发切换。[自动选择条件](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/config/parallel.py#L962-L1011) · [后端到 executor 类的映射](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/executor/abstract.py#L49-L95)

## 手动指定

命令行通过 `--distributed-executor-backend` 选择。例如在单机四卡上启用 TP=4，并明确使用多进程 executor：

```bash
vllm serve /path/to/model --tensor-parallel-size 4 --distributed-executor-backend mp
```

Python 使用同名的下划线参数：

```python
from vllm import LLM

llm = LLM(
    model="/path/to/model",
    tensor_parallel_size=4,
    distributed_executor_backend="mp",
)
```

常用值还有单 worker 场景的 `uni`、用于已配置 Ray 环境的 `ray`，以及由外部启动器管理各 rank 的 `external_launcher`。并行规模由 tensor_parallel_size 等参数单独指定。[CLI 参数定义](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/engine/arg_utils.py#L1053)
