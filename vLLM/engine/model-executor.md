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

## 单机多卡时，execute_model RPC 发给谁？

以 TP=4、PP=DP=PCP=1 为例。EngineCore 进程持有 MultiprocExecutor，后者初始化时创建 4 个常驻 WorkerProc 子进程。每个进程负责一个 rank，通常绑定一张卡。一次调度后，4 个进程都收到同一份调度指令，各自执行本 rank 的模型分片。

```text
EngineCore 进程
  Scheduler → SchedulerOutput → MultiprocExecutor.execute_model()
                                  └─ collective_rpc("execute_model", ...)
                                      ↓ rpc_broadcast_mq
                          ┌────────┬────────┬────────┐
                        rank 0   rank 1   rank 2   rank 3
                         NPU 0    NPU 1    NPU 2    NPU 3
```

1. EngineCore 调用 executor。collective_rpc 将方法名、参数和回复规则写入广播队列。non_block=True 时调用方拿到 Future，之后再取结果。[调用入口](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/engine/core.py#L601) · [广播与响应队列](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/executor/multiproc_executor.py#L340-L448)
2. 每个子进程的 worker_busy_loop 从队列取消息。_execute_worker_rpc 用 getattr 找到 WorkerWrapperBase.execute_model，再由它转给平台 worker。在 Ascend 上，NPUWorker 调用本进程的 model_runner.execute_model。[接收和执行](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/executor/multiproc_executor.py#L1029-L1050) · [worker 包装层](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/worker/worker_base.py#L370-L375)
3. 每个 worker 执行完方法后才检查是否需要回复。没有输出聚合器时，本例由 rank 0 通过响应队列回复。启用 KV 或 EC 输出聚合器时，executor 将 output_rank 设为 None，收集所有 rank 的回复并合并 connector 输出。排查单 rank 的 KV 加载时，即使该 rank 无需回复，也会执行自己的模型调用。[输出 rank 的选择](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/v1/executor/multiproc_executor.py#L541-L555)
