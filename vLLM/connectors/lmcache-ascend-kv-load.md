# 从本地 DDR 加载 KV cache：vLLM、LMCache 与 Ascend NPU

在 LMCache in-process 模式下，L1 可以位于推理节点的本地 DDR。一次请求可以命中多个 LMCache chunk。要估算加载量，看需要从 L1 取回多少 token 及每个 token 的缓存布局；要估算算子下发次数，还要看 connector 如何把每个 chunk 分组送入 NPU。

## 从请求命中到 HBM block

在 vLLM V1 的非逐层加载路径中，adapter 根据 LMCache 命中的前缀确定 retrieve 范围，并用 mask 跳过 vLLM 设备缓存已经覆盖的完整 chunk。若设备命中边界落在 chunk 中间，边界 chunk 可能与设备已有数据部分重叠。开启逐层加载后，入口变为 retrieve_layer，需另行分析调用粒度。[vLLM adapter 的加载分支](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_integration/vllm_v1_adapter.py#L843-L900)

chunk 按请求的逻辑 token 顺序组织。vLLM 则把 token 分配到设备上的物理 block，并为各 token 生成目的 slot：

    slot = physical_block_id × block_size + offset_in_block

例如 chunk 为 256 token、block 为 16 token 且起点对齐时，一个 chunk 在每层覆盖 16 个 block。如果前两个物理 block 编号为 7、42，前 32 个 token 的目的 slot 依次为 112–127、672–687。一次 kernel launch 可以携带整段 slot 映射，在设备端完成多段写入。物理 block 数、设备内存事务数和 Host 下发次数是三个不同的计数。[slot_mapping 的构造](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/distributed/kv_transfer/kv_connector/v1/lmcache_integration/vllm_v1_adapter.py#L368-L375)

对于各层形状一致的常规 MHA/GQA，单 rank 的完整 chunk 字节数为：

    chunk token 数 × 本 rank 层数 × 2 × 本 rank KV 头数 × head_dim × 元素字节数

例如 256 token、32 层、8 个本地 KV 头、head_dim 为 128、BF16，对应 32 MiB。GLM-5.2 应按实际缓存组分别统计 latent、位置编码、indexer 及量化 scale 等已物化分量的字节数。模型权重的 MXFP4 位宽不能直接代入这个公式。

## Ascend multi-plane 加载路径

以下源码对照固定到 LMCache-Ascend 的 dsv4_support_045 分支提交 39f2b04。部署版本及缓存精度配置会影响分组和元数据的准备方式。

| 阶段 | Host 侧 | NPU 侧 | 粒度 |
| --- | --- | --- | --- |
| 上传启动参数 | acl_memcpy_host_to_device | MEMCPY_ASYNC | 批量准备路径为每个有工作的 chunk、缓存组上传 starts 和 counts 两个数组 |
| 加载 KV 正文 | multi_layer_kv_transfer_multi_plane_kernel_v2 | multi_layer_paged_kv_copy_v2_multi_plane_int8_t_int64_t | 每个有效 chunk、组调用一次，设备端遍历组中的层和 plane |

一个 plane 是组中有独立目标缓冲区的缓存分量。connector 为每组取得当前 chunk 的缓存张量和对应的设备指针。加载方向上，kernel 从传入的 chunk 源地址读取 KV，按各 plane 的 slot 映射写入 HBM 分页缓存。kernel 名中的 int8_t、int64_t 反映按字节处理数据和 slot 索引类型，无法据此确定模型的 KV 数值精度。[按组加载](https://github.com/LMCache/LMCache-Ascend/blob/39f2b040dad4b0b8a5b8e0a0f41282b3a700e43c/lmcache_ascend/v1/npu_connector/npu_connectors.py#L1730-L1775) · [设备 kernel 与 launcher](https://github.com/LMCache/LMCache-Ascend/blob/39f2b040dad4b0b8a5b8e0a0f41282b3a700e43c/csrc/kernels/kernels/multi_layer/multi_layer_mem_kernels_v2_multi_plane.cpp#L891-L944)

build_mp_launch_meta 按组遍历 chunk。对每个有效组合，starts 给出各 plane 的 slot 映射起点，counts 给出有效 slot 数，二者分别通过一次异步 copy_ 上传。每个数组占 4 × plane 数字节。另有指针表在 chunk 循环外上传，因此统计区间若包含准备工作，还可能看到固定次数的 H2D。元数据可以集中提交，时间线上无需每两条 memcpy 紧跟一条 KV kernel。[启动参数准备循环](https://github.com/LMCache/LMCache-Ascend/blob/39f2b040dad4b0b8a5b8e0a0f41282b3a700e43c/lmcache_ascend/v1/npu_connector/npu_connectors.py#L56-L106)

## 单 rank 案例：GLM-5.2-w4a4c8-mxfp4，509 个 chunk

一次请求在 forward 前加载 509 个 chunk。单 rank profiling 观察到 1018 次 multi-plane KV kernel 和 2036 次 MEMCPY_ASYNC。与上述实现吻合的解释是：每个 chunk 有两个有效缓存组，每组一次 KV kernel、两次参数上传，分别得到 509 × 2 和 509 × 2 × 2。

GLM-5.2 的主注意力缓存与 Lightning Indexer 缓存是值得核对的组成员。计数本身仅给出平均每个 chunk 两次 launch。要确认分组，应核对运行时组编号、成员层、plane 数和实际缓存精度。要确认 H2D 内容，应核对复制字节数和 Host 调用栈。例如两组分别有 1、2 个 plane 时，预测 starts/counts 对应 1018 次 4 B 和 1018 次 8 B，共 12,216 B。这是可以拿 trace 验证的预测，案例没有提供实测 size 分布。[GLM-5.2 部署与缓存量化配置](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/GLM5.2.md)

## 如何读 forward 前的计算核空闲

Host 提交异步复制、设备执行复制、AIV 执行 KV kernel 属于不同时间线。AIV 显示 free 时仍可能有 H2D 在执行。判断耗时来源，先在同一 rank 上对齐 Host 提交、Device memcpy 和第一条 KV kernel 的执行时间。

| 时间线上看到什么 | 如何判断 |
| --- | --- |
| AIV 空闲，Device 上有连续 memcpy | 复制与计算核空闲可以同时发生。查看复制大小、持续时间和总字节数。 |
| Device 上复制之间有空洞，Host 仍在准备参数，尚未提交 KV kernel | 检查逐 chunk 分配和小复制的提交耗时，以及它们是否推迟了第一条 KV kernel。 |
| Host 已提交 KV kernel，Device 在前序复制完成后才开始执行它 | 核对 stream ID、同 stream 排队和跨 stream 的 event 等待。 |

仅凭 free 区间无法判定 DDR→HBM 带宽瓶颈。估算 KV 正文的有效带宽时，应使用实际搬运的 KV 字节数和对应搬运时段；评估请求延迟时，还应计入 Host 准备及设备等待时间。
