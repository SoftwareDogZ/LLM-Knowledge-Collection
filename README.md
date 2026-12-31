# LLM-Knowledge-Collection

按模块整理大语言模型推理系统的实现原理与性能分析案例。

| 目录 | 主要内容 |
| --- | --- |
| [vLLM/connectors/](vLLM/connectors/) | KV cache connector 的加载路径与设备侧执行。[LMCache 本地 DDR 加载与 Ascend profiling](vLLM/connectors/lmcache-ascend-kv-load.md) 涵盖 chunk 与 block 的映射、分组搬运及 forward 前的空闲分析。 |
| [vLLM/engine/](vLLM/engine/) | 引擎启动与模型执行。[EngineCore 如何选择 model executor](vLLM/engine/model-executor.md) 介绍默认选择、手动配置及单机多卡 RPC 的执行与回复流程。 |
