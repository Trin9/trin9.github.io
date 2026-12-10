---
title: vLLM V1 源码解析：KV Cache 与 Block 管理机制
date: 2026-12-10
description: 解析 vLLM V1 的 KV Cache 块分配、前缀复用、引用计数和 GPU 映射。
tags:
  - vllm
  - source-code
  - kv-cache
sourceId: cccad40d7dc156e128815259f6623d515618b4f472ce42b75cdb43f22ab8c25b
---

大语言模型在自回归生成过程中，需要不断访问此前 Token 对应的 Key / Value 状态。KV Cache 的作用是保存这些计算结果，避免每次生成新 Token 时都重新计算整个历史上下文。

随着请求数量与序列长度增加，KV Cache 会成为重要的显存资源约束。因此，vLLM 不仅需要高效执行模型，还需要解决一系列资源管理问题：如何分配缓存、如何在多个请求之间共享前缀、如何回收不再使用的 Block，以及抢占之后如何恢复计算。

本文重点分析 V1 中 `KVCacheManager`、`KVCacheCoordinator`、`SingleTypeKVCacheManager` 和 `BlockPool` 的职责边界，以及从 CPU 侧调度决策到 GPU 侧缓存访问的完整过程。

> 版本说明：本文以原笔记中的 V1 架构为基础，未绑定具体 Commit。历史上的 BlockSpaceManager 等管理接口与 V1 实现不应混用；本文不对旧版本的 RadixAttention 归属、缓存 API 的完整演进历史作未验证的断言。代码片段为机制示意，具体类名、参数、分配路径及清零条件须以本地源码为准。

## 1. 先理解 Block：逻辑序列如何映射到显存

从请求角度看，Token 形成连续的逻辑序列，但其对应的 KV Cache 不必在物理显存中按请求顺序连续存放。vLLM 使用 Block 对缓存进行管理，每个 Block 可以容纳一定数量的 Token 位置，并通过 Block ID 建立逻辑位置与物理存储之间的映射。

以每个 Block 容纳 4 个 Token 为例，一个包含 10 个 Token 的请求需要覆盖 3 个逻辑 Block。假设它们分别映射到物理 Block 7、2、9，则访问这些 Token 时可以通过 Block Table 找到对应缓存位置。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/1f4ae98121707c0fd066.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

这里的物理 Block 是 KV Cache 存储槽位的抽象，而不是操作系统直接分配给应用的物理内存页。实际张量布局与寻址方式取决于模型和 Attention 后端。Block 管理的关键是将请求逻辑位置与缓存存储位置解耦，而不是要求每个请求拥有一段连续的独占显存。

## 2. 核心组件及职责边界

V1 的 KV Cache 管理逻辑可以按职责划分为三个主要层次：统一管理入口、差异化缓存策略、底层 Block 资源池。Coordinator 与具体的 SingleType Manager 共同承担差异化策略的协调与落实。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/e3b24b7012dfd122c8e4.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

| 组件 | 主要职责 | 不负责什么 |
|---|---|---|
| `KVCacheManager` | 对接 Scheduler，查询可复用前缀，组织分配、释放和预算校验 | 不执行模型前向 |
| `KVCacheCoordinator` | 协调不同 KV Cache 组及缓存策略 | 不直接执行 GPU Attention |
| `SingleTypeKVCacheManager` 及子类 | 根据缓存类型管理请求的 Block 映射与生命周期 | 不负责全局请求调度 |
| `BlockPool` | 管理 Block ID、引用计数、空闲队列、缓存哈希索引 | 不直接保存 GPU 上的 K/V 张量内容 |

### 2.1 BlockPool：底层资源账本

`BlockPool` 管理已经建立的 Block 资源集合。它跟踪哪些 Block 被请求引用、哪些可以重新分配，以及哪些仍保留可复用的前缀缓存信息。

两个基础机制是：

- **空闲队列（Free Queue）**：维护当前可供重新分配的 Block。空闲意味着没有活跃请求持有该 Block，并不必然意味着其中没有有效缓存。
- **引用计数（Reference Counting）**：记录 Block 被多少请求或相关持有者引用。引用计数大于零时，不能作为普通空闲块直接重新分配；最后一个引用释放后，Block 才重新成为可回收资源。

### 2.2 KVCacheCoordinator：协调不同缓存类型

不同模型结构对缓存的需求不完全相同。如果 Scheduler 必须直接感知每一种模型的缓存规则，调度主逻辑就会变得复杂。因此，V1 通过 Coordinator 与具体缓存 Manager 隔离差异。

| 模型或缓存类型 | 缓存特征 | 管理重点 |
|---|---|---|
| Full / Dense Attention | 通常需要保留越来越长的历史上下文 | 随序列增长扩展逻辑 Block 映射，不要求物理 ID 连续 |
| Sliding Window Attention | 只需要特定窗口内的历史信息 | 回收不再需要的旧块，维护有效窗口 |
| Chunked Local Attention | 按局部或分块规则访问历史 | 根据局部注意力边界管理缓存 |
| Mamba / SSM | 以状态缓存为主，不同于逐 Token 保存标准 K/V | 管理状态及其有效生命周期，具体容量和复用规则取决于实现 |
| Encoder-Decoder | 可能同时涉及 Decoder 自注意力和 Encoder / Cross-Attention 状态 | 分别维护不同类型缓存的约束 |

`KVCacheSpec` 及相关配置用于描述缓存特征，例如 Block 大小和注意力类型。Coordinator 据此协调具体的 Manager，例如原笔记中的 `SlidingWindowCacheManager` 和 `MambaCacheManager`。具体类名和注册机制需与本地版本对应。

需要注意，滑动窗口管理可以释放不再需要的缓存，但不意味着每个实现都使用固定物理地址的循环覆写。重要的是有效上下文范围与资源生命周期，而不是某一种固定内存布局。

### 2.3 KVCacheManager：Scheduler 的统一接口

`KVCacheManager` 将底层缓存策略封装为 Scheduler 可以使用的资源管理接口，主要包括：

| 接口或机制 | 作用 |
|---|---|
| `get_computed_blocks()` | 查询请求可复用的前缀 Block 及对应计算进度 |
| `allocate_slots()` | 为计划计算的 Token 等需求分配必要的缓存槽位 |
| `free()` | 释放请求持有的 Block 引用 |
| Watermark / `reserved_blocks` | 在适用的分配路径中考虑安全余量与在途请求资源预留 |

Watermark 可以理解为资源分配时需要保留的安全余量。它与 Token Budget 不同：Token Budget 限制本轮计算量，缓存水位和预留机制约束本轮可以占用的缓存资源。并非所有版本或所有分配分支都使用完全相同的水位判断。

## 3. 控制面与数据面：管理 ID，而不是搬运张量

### 3.1 CPU 侧管理什么？GPU 侧执行什么？

缓存管理中最重要的设计是将资源控制与实际张量计算分离。

| 层次 | 持有的数据 | 核心工作 |
|---|---|---|
| 控制面（EngineCore / Scheduler） | 请求进度、Block ID、引用计数、哈希索引 | 分配、复用、回收与调度 |
| 通信与执行计划 | `SchedulerOutput` 中的请求数据、Token 数、Block ID 等 | 传递本轮计算所需的信息 |
| 数据面（GPU Worker / ModelRunner） | 实际 KV Cache 张量、设备侧 Block Table 等 | 根据映射访问缓存并执行模型计算 |

<figure><img src="../../../media/vllm/source-code/04-blockmanager/9ecf050e751f3aa56a6a.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

CPU 侧的 Block 分配通常是对预先建立的缓存资源进行逻辑分配，并不等于每次都调用 CUDA 分配一块新显存。Worker 根据调度计划更新设备侧映射，Attention 后端再读取或写入对应的缓存位置。具体通信可能通过 RPC 或其他 Executor 机制完成。

### 3.2 初始化与运行时分配的区别

在 EngineCore 启动阶段，系统需要确定可用的 KV Cache 容量，并协调 Worker 初始化实际缓存张量与控制侧 Block 资源。运行时，则主要围绕已有的 Block ID 进行分配、引用和回收。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/fc1e9be1af89fb18c035.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

初始化图表示逻辑依赖关系，不限定实际版本中各方法的严格调用顺序。它帮助理解为什么运行时缓存管理无需为每个 Token 单独创建一个 GPU Tensor。

## 4. Prefix Caching：为什么不同请求可以复用 KV Cache？

### 4.1 基于内容哈希的前缀识别

当多个请求具有相同的有效前缀时，已经计算出的 KV Cache 有机会被复用。V1 使用 Block 级哈希信息识别可复用的前缀，而不能仅凭某个 Block 内的 Token 内容相同就认为缓存一定相同。

从概念上，一个 Block 的缓存键可以包含前一 Block 的哈希、当前 Block 的 Token 序列，以及区分其他影响缓存结果的额外信息：

```text
hash_i = H(parent_hash, block_tokens, extra_hashes)
```

该公式用于表达原笔记系列涉及的哈希键设计，不是对具体哈希函数或序列化格式的定义。缓存复用应基于匹配且有效的缓存键，而不是利用偶然的哈希碰撞。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/870db454a34fac755354.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

完整 Block 才可能按照对应的缓存规则进入可复用索引；部分填充或尚未计算完成的 Block 不应简单认为已经可复用。具体可缓存范围仍受模型类型和实现约束影响。

### 4.2 引用计数如何支持共享？

假设物理 Block 7 已保存有效前缀，两个请求先后引用它：

| 操作 | Block 7 的引用计数 | 是否可以作为普通空闲块分配 |
|---|---:|---|
| 请求 A 引用 | 1 | 否 |
| 请求 B 命中并引用 | 2 | 否 |
| 请求 A 释放 | 1 | 否 |
| 请求 B 释放 | 0 | 是，但可能仍保留有效缓存 |

Block 进入空闲队列后，如果尚未被重新分配或失效，其他请求仍有机会查询到它的缓存键。引用计数只表示活跃持有关系，不直接表示缓存内容是否仍然有效。

## 5. Block 的生命周期：分配、复用、释放与驱逐

### 5.1 为什么 Free 之后仍然可能命中缓存？

原笔记提出了一个很重要的问题：既然抢占时已经调用 `free()`，为什么后续重新调度时还能找回部分 KV Cache？

原因是这里的 Free 首先表示**释放逻辑引用**。当引用计数降至零，Block 可以重新进入空闲队列，但旧缓存内容及哈希索引可能仍然保留。只有当 Block 被重新分配、驱逐或通过其他机制失效后，旧缓存才不能继续作为有效命中使用。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/8a621888d0833a676979.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

其中，`touch()` 可理解为对已命中 Block 重新建立活跃引用的操作。如果 Block 当前位于空闲队列，则需要将其从可回收状态移出，避免其他请求在它被使用期间覆盖对应缓存。

### 5.2 Prefix Cache Lookup 与新块分配应区分

原笔记中的 `allocate_block(block_hash)` 将哈希查找和新块分配写在同一个概念函数中。为了避免把这一伪代码误认为 V1 的真实 API，这里将两条路径明确拆开：

```python
# 概念伪代码：描述资源管理语义，并非 BlockPool 的真实方法签名
cached_blocks = lookup_valid_prefix_blocks(request)

# 对可复用的缓存建立引用，防止其被作为空闲块回收
for block in cached_blocks:
    touch(block)

# 对无法复用的部分分配新槽位
for _ in range(num_additional_blocks):
    block = take_from_free_queue()
    remove_old_cache_mapping_if_needed(block)
    acquire_reference(block)

# 计算完成并满足缓存条件后，再登记可复用的缓存键
```

<figure><img src="../../../media/vllm/source-code/04-blockmanager/67291bdae80699d18fe8.svg" alt="PlantUML 图 7" loading="lazy"><figcaption>PlantUML 图 7</figcaption></figure>

这张图表示两种资源来源及逻辑依赖，并非事务执行顺序。实际实现通常会先校验容量，再按规定顺序建立引用和分配 Block，以避免失败路径留下不一致状态。

## 6. `allocate_slots()`：从 Token 计算需求到 Block 分配

### 6.1 三个关键计数及其关系

调度器提出的是本轮计算多少 Token，缓存管理器需要将其转换为缓存资源需求。原笔记关注以下三个计数：

| 参数或计数 | 含义 |
|---|---|
| `num_computed_tokens` | 请求已有的计算进度（具体语义需考虑乐观调度） |
| `num_new_local_computed_tokens` | 本次新识别出的、本地前缀缓存可复用计算量 |
| `num_new_tokens` | 本轮需要新增计算的 Token 数 |

<figure><img src="../../../media/vllm/source-code/04-blockmanager/434309073b382db64766.svg" alt="PlantUML 图 8" loading="lazy"><figcaption>PlantUML 图 8</figcaption></figure>

该图仅用于解释普通连续序列中的逻辑关系。真实实现还可能涉及外部已计算 Token、投机 Lookahead、Encoder Cache、缓存组对齐和滑动窗口等因素，不能直接将这三个数相加当作所有模型的通用分配公式。

### 6.2 一个具体的 Block 容量示例

假设一个普通 Full Attention 请求已持有 2 个 Block，每个 Block 可以容纳 16 个 Token，目前已经占用 28 个位置。本轮需要再处理 12 个 Token，且无额外缓存命中或 Lookahead 需求。

- 已有容量：2 × 16 = 32。
- 已占用位置：28，因此现有尾块还有 4 个可用位置。
- 本轮目标长度：28 + 12 = 40。
- 目标所需 Block 数：ceil(40 / 16) = 3。
- 本轮新增 Block 数：3 - 2 = 1。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/2554a3cc247d3a9df841.svg" alt="PlantUML 图 9" loading="lazy"><figcaption>PlantUML 图 9</figcaption></figure>

这个例子说明，不能简单地将 `ceil(num_new_tokens / block_size)` 当作所有情况下的新增 Block 数。还要考虑已有 Block 容量、命中缓存和相应缓存策略。

### 6.3 资源校验与分配流程

<figure><img src="../../../media/vllm/source-code/04-blockmanager/1d65622c4baeecd06e2f.svg" alt="PlantUML 图 10" loading="lazy"><figcaption>PlantUML 图 10</figcaption></figure>

分配失败后，是等待、跳过还是抢占，由 Scheduler 根据请求状态和调度策略决定。缓存管理器负责回答资源能否满足当前申请，而不直接决定系统的全局调度顺序。

## 7. 抢占与重计算：释放显存资源后如何继续推理？

原笔记将 V1 抢占路径与早期使用 Swap 的方案进行对比。前者的核心思想是释放请求的缓存引用，在重新调度时尝试恢复可复用前缀，并重新计算缺失部分；Swap 则涉及将缓存数据转移到其他存储位置，之后再恢复。

| 对比项 | Swap 思路 | 重计算与前缀复用思路 |
|---|---|---|
| 主要动作 | 搬运并保存缓存数据 | 释放引用，后续查找有效缓存并重新计算缺失部分 |
| 恢复成本 | 数据搬运及同步 | 前缀查询与必要的 GPU 计算 |
| 性能影响 | 受数据量、带宽与传输机制影响 | 受命中率、上下文长度、模型算力影响 |

二者是不同的资源回收策略，不能脱离具体硬件和负载断言哪一种始终更快。本文所关注的 V1 抢占路径以原笔记中的重计算逻辑为主，也不意味着所有外部 KV 传输或其他缓存机制都被取消。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/83ed5d4a667699673170.svg" alt="PlantUML 图 11" loading="lazy"><figcaption>PlantUML 图 11</figcaption></figure>

这里的重计算针对所需上下文，并不意味着用户已经收到的文本必须重新交付。抢占如何更新请求状态和队列，详见 <a href="https://trin9.github.io/vllm/source-code/03-scheduler/">Scheduler 调度原理</a>。

## 8. GPUModelRunner：缓存如何真正用于模型计算？

### 8.1 预分配缓存张量

Worker / ModelRunner 侧会根据缓存配置建立实际的 KV Cache 张量。原笔记使用 `torch.zeros()` 举例说明初始化行为：

```python
# 示意：单个缓存张量的简化形状，非实际 V1 后端通用布局
kv_cache = torch.zeros(
    (num_blocks, block_size, num_heads, head_dim),
    dtype=torch.float16,
    device=device,
)
```

真实缓存可能按层、缓存组、K/V 布局、数据类型及 Attention 后端采用不同形状和初始化方式。因此，上述示例只用于说明缓存张量与 Block 数的关系，不应直接作为实际显存容量公式。

初始化阶段预先建立缓存存储，可以减少运行时频繁进行小粒度显存分配的需求。但不能据此保证所有 GPU Page Fault 都在启动阶段消失，也不能保证后续运行完全没有显存相关延迟。

### 8.2 Block Table 与设备侧访问

在执行阶段，Worker 根据 `SchedulerOutput` 中的调度信息更新请求的 Block 映射及模型输入。Attention 后端依据这些映射访问已存在的历史 KV，同时将本轮计算产生的新 KV 写入对应缓存位置。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/43789a4b2520400e4df7.svg" alt="PlantUML 图 12" loading="lazy"><figcaption>PlantUML 图 12</figcaption></figure>

PagedAttention 可以帮助理解这类分页式缓存访问，但实际使用的算子和布局取决于所选 Attention 后端，并非所有模型都通过同一个具体核函数执行。

### 8.3 为什么某些新块需要清零？

物理 Block 可能被反复利用，因此重新分配时，存储槽位中可能仍存在旧值。在原笔记涉及的实现中，调度数据可能包含 `new_block_ids_to_zero`，用于通知 Worker 对需要清零的块进行初始化。

这一机制主要服务于特定缓存类型或算子的数值正确性，避免旧状态影响新的计算。不能将其理解为所有新分配块都必须无条件清零，也不能将其等同于通用的安全擦除机制。具体清零范围及触发条件应对照本地 `GPUModelRunner` 和缓存类型实现。

## 9. 完整时序：从调度计划到缓存读写及资源回收

前面的章节分别解释了管理器分层、缓存复用、资源分配和设备访问。下面将这些过程串联起来。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/4a464c467ff9b8bf32df.svg" alt="PlantUML 图 13" loading="lazy"><figcaption>PlantUML 图 13</figcaption></figure>

图中的调用代表逻辑协作过程，省略 EngineCore 的部分中转、具体参数、缓存登记时机和失败回滚细节。它不是对所有 V1 配置下精确调用栈的断言。

## 10. 扩展：为什么这种架构适合 P/D 分离？

P/D 分离（Prefill/Decode Disaggregation）将 Prefill 与 Decode 放到不同的执行节点或服务实例上。Prefill 节点先计算上下文，再通过相应传输机制向 Decode 节点交付可继续使用的 KV Cache。

<figure><img src="../../../media/vllm/source-code/04-blockmanager/227e7107416f750b708d.svg" alt="PlantUML 图 14" loading="lazy"><figcaption>PlantUML 图 14</figcaption></figure>

由于 Scheduler 以计算进度和缓存资源为核心进行规划，来自外部的有效计算结果也可以纳入统一的资源管理框架。但远端 KV Cache 并不等同于普通的本地哈希命中。实际使用仍需要处理接收完成状态、资源预留、缓存兼容性和映射等问题，并由相关 Connector 与 Scheduler 共同协调。

## 11. 源码阅读路线与总结

建议从 Scheduler 的资源申请入口逐层向下追踪，再返回设备侧观察实际执行：

| 阅读顺序 | 模块 / 方法 | 重点关注 |
|---|---|---|
| 1 | `vllm/v1/core/sched/scheduler.py` | `schedule()` 如何计算 Token 需求并处理分配失败 |
| 2 | `vllm/v1/core/kv_cache_manager.py` | `get_computed_blocks()`、`allocate_slots()`、`free()` |
| 3 | `KVCacheCoordinator` / `SingleTypeKVCacheManager` | 不同缓存组及模型类型的资源管理策略 |
| 4 | `BlockPool` | Block ID、引用计数、空闲队列、哈希索引与驱逐 |
| 5 | `EngineCore` / `ModelExecutor` | 缓存初始化、调度计划传递 |
| 6 | `GPUModelRunner` / Attention 后端 | 实际缓存张量、Block Table、设备侧读写及初始化 |

V1 KV Cache 管理机制可以归结为三个关键问题：**Scheduler 决定需要多少资源，缓存管理器决定如何分配和复用资源，GPU 执行层根据 Block 映射读写实际缓存。**

理解这种控制面与数据面的职责分离，就能把 Prefix Caching、抢占重计算、滑动窗口缓存以及 P/D 分离等机制放在同一个资源管理框架中分析。

相关笔记：<a href="https://trin9.github.io/vllm/source-code/01-architecture/">整体架构与阅读路线</a> · <a href="https://trin9.github.io/vllm/source-code/02-dataflow/">请求处理与数据流转</a> · <a href="https://trin9.github.io/vllm/source-code/03-scheduler/">Scheduler 调度原理</a>。
