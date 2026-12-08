---
title: vLLM 推理引擎核心工程要点与难点解析
date: 2026-12-08
description: 从 KV Cache、调度与前向计算，到投机采样、并行策略和 PD 分离，梳理 vLLM V1 的核心机制。
tags:
  - vllm
  - kv-cache
  - speculative-decoding
  - distributed-inference
sourceId: 3713b1c0d99ea43b59632465ab2567083db5b4dfaab28c719e24ff13251a24a2
---

这篇笔记整理读 vLLM（以 V1 架构为主）文档和源码时最容易卡住的几个问题，按“由底向上、由单机到分布式”的顺序展开：先看显存怎么管，再看调度器怎样把请求凑成一批、一次前向算完，然后是解码加速（投机采样），最后是多卡、多机和高并发。每章开头有一句“本章要点”，只想抓主线的话，先读这些要点就够了。文中的缩写第一次出现时会写出全称，也可以到附录 C 速查。

> **版本说明：** 源码对照基于 vLLM v0.23.1rc0（2026-06）。类名、字段名和默认值会随版本变化，笔记以机制为主；文中出现的文件名、函数名可以直接在源码里搜索。
>
> 这个版本默认开启**异步调度**（调度器在上一步的结果返回之前，就已经排好下一步），部分模型（如 Llama、Qwen3、Mistral 的标准架构）还默认走 **Model Runner V2**（代码在 `vllm/v1/worker/gpu/`），其余走 `gpu_model_runner.py`。本文按“同步调度 + 两个计数”的简化模型讲机制，涉及的概念（`query_start_loc`、`seq_lens`、`slot_mapping`、`logits_indices` 等）在两条路径里是一致的，文中提到的具体函数以 Model Runner V1 的代码为准。

---

## 全景：一个请求在 V1 里走过哪些地方

后面每一章都会回到图 1 上的某个组件，先有个整体印象，读起来不容易迷路。

<figure><img src="../../media/vllm/vllm-core/aa6530b75f2b021afa96.svg" alt="vLLM V1 全景：API Server、EngineCore、GPU Worker 的分工" loading="lazy"><figcaption>vLLM V1 全景：API Server、EngineCore、GPU Worker 的分工</figcaption></figure>



*图 1　V1 的进程与组件分工。上两层是 CPU 进程（API Server、EngineCore），最下层是 GPU Worker；圆圈数字是一个请求的旅程顺序，右上角的小标签指向本文对应的章节。*

一个请求的旅程：

1. 请求到达 API Server，解析 HTTP / OpenAI 协议。
2. `Renderer` 套用对话模板并 Tokenize 成 Token ID，`InputProcessor` 再校验参数、整理多模态输入，封装成请求，经 ZeroMQ 交给 EngineCore 进程，进入 Scheduler 的 waiting 队列。
3. 每一步，Scheduler 决定哪些请求上场、各算几个 Token，并向 KV-cache Manager 要块；调度结果（`SchedulerOutput`）由 Executor 广播给各 GPU Worker。
4. Worker 里的 ModelRunner 把这些 Token 拼成一条超级序列（二.2），一次前向并采样。
5. 采样出的 Token ID 沿原路回到 Scheduler，更新请求状态，追加或释放块。
6. 新 Token ID 经 ZeroMQ 回到 API Server。
7. `OutputProcessor` Detokenize，以 SSE（Server-Sent Events）流式返回给客户端。

各章和图上组件的对应关系：

| 章节 | 对应的组件 | 回答的问题 |
| :--- | :--- | :--- |
| 一、显存管理 | KV-cache Manager；Worker 里的 KV Cache 张量 | 显存怎么切、请求怎么拿到块、相同的前缀怎么复用 |
| 二、执行引擎与前向 | Scheduler；ModelRunner | 每一步算哪些 Token、怎么拼成一批一次算完 |
| 三、投机采样 | Scheduler + ModelRunner + 采样器 | 怎样一步产出多个 Token，又不改变输出分布 |
| 四、分布式与高并发 | Executor / Worker；API Server | 多卡怎么切、Prefill 与 Decode 要不要拆开、进程怎么分工 |
| 五、参数对照 | 启动参数 | 前面的机制对应哪些旋钮 |

---

## 一、显存管理与 KV Cache 底层架构

> **本章要点：** 显存被切成固定大小的块，CPU 侧只记块的编号、GPU 按编号读写；内容相同的前缀靠哈希共享同一批块，不必重复计算。

大模型推理的显存瓶颈主要在于不断增长的 KV Cache。vLLM 借鉴操作系统的虚拟内存分页（PagedAttention），把显存管理抽象成“逻辑块”与“物理块”的映射：一个请求的 KV 在逻辑上是连续的，在物理上却可以分散在显存各处。

### 1. 块有多大：物理块大小与逻辑块容量

对标准的 Transformer 层（非 MLA 架构；MLA 即 Multi-head Latent Attention，会把 KV 压缩后再缓存），**单层**里一个物理显存块的大小是：

$$
\text{Block Size (Bytes)} = 2 \times \text{block\_size} \times \text{num\_kv\_heads} \times \text{head\_size} \times \text{dtype\_num\_bytes}
$$

公式左右两侧都出现了“block”，含义却不同，工程上很容易混淆：

* **等号左侧的 `Block Size`（物理块大小）：** 单个物理块占用的**字节数（Bytes）**，是显存分配器真正关心的开销。
* **等号右侧的 `block_size`（逻辑槽位数）：** 单个块能容纳的 **Token 数量**（CUDA 上通常是 16，具体由平台和注意力后端决定）。
* **系数 `2`：** Key 和 Value 各存一份。

> **计算示例：** 若模型有 8 个 KV 头，每个头维度为 128，使用 BF16（2 字节），则单个 Token 在一层里的 KV 占用 $2 \times 8 \times 128 \times 2 = 4096\text{ Bytes (4 KiB)}$。当 `block_size = 16` 时，一层里单个物理块的显存开销为 $16 \times 4\text{ KiB} = 64\text{ KiB}$。

这里算出的只是**一层**的开销。模型有 $N$ 层，每层各有一块独立的 KV 张量，但同一个块 ID 在每一层都指向各自张量里的同一个位置，所以**一个块 ID 实际占用的显存还要再乘以层数**。接着上面的例子，如果模型是 32 层（Llama-3-8B 量级），一个 Token 的 KV 共 $4\text{ KiB} \times 32 = 128\text{ KiB}$，一个块（16 个 Token）共 2 MiB。

**总块数是怎么来的。** vLLM 启动时先做一次空跑（profile），测出权重、激活等非 KV 的显存开销，再把 `gpu_memory_utilization × 总显存` 里剩下的部分全部划给 KV Cache，按下式算出块数（对应源码 `get_num_blocks`，其中“单层块大小”就是上面公式算出的 Block Size）：

$$
\text{num\_blocks} = \left\lfloor \frac{\text{可用 KV 显存}}{\text{单层块大小} \times \text{层数}} \right\rfloor
$$

举例：80 GB 显卡、权重约 16 GB，假设扣掉权重和激活后还剩 50 GiB 给 KV Cache，则可分到 $50\text{ GiB} / 2\text{ MiB} = 25600$ 个块，共能存 $25600 \times 16 = 409600$ 个 Token，大约相当于 50 个 8K 上下文的请求同时在场。这个容量就是并发的硬约束，后面的 `max_num_seqs`、抢占（见二.1）面对的都是它。

### 2. KV Cache 的动态分配与映射

KV-cache Manager 跑在 EngineCore 进程里（CPU），**只管理块的编号，不碰 KV 数据本身**，数据在 GPU 显存里。它靠一组数据结构管理显存池，这里先看其中两个（第三个，前缀缓存的哈希表，见一.3）：

* **空闲块队列（`free_block_queue`）：** 一个双向链表，存放所有没被占用的物理块。它同时也是**淘汰队列**：队首是最久没被用到的块，下一次分配最先拿它（详见一.3 的“惰性回收”）。
* **请求映射表（`req_to_blocks`）：** 一个字典，记录每个 `request_id` 拥有的物理块列表，例如 `req_A -> [42, 105, 8]`（实际存的是 `KVCacheBlock` 对象，块号是它的 `block_id`，这里为了直观直接写块号）。

新请求到达，或旧请求生成新 Token 把当前块写满时，管理器从 `free_block_queue` 队首摘下 $n$ 个块，追加进 `req_to_blocks` 里该请求的列表（图 2）。之后构建 GPU 计算所需的 `block_table` 元数据时（二.2 会细讲），只要查这张字典，就能定位分散在显存各处的物理块。

<figure><img src="../../media/vllm/vllm-core/b492461b0e667111bef0.svg" alt="fig_vllm_block_mapping.svg" loading="lazy"><figcaption>fig_vllm_block_mapping.svg</figcaption></figure>

*图 2　KV-cache Manager 的两个数据结构，以及它们和 GPU 物理块的对应关系。颜色表示块属于哪个请求（A 蓝、B 橙、C 绿，第二章的图沿用这套配色），灰色是空闲块。*

### 3. 自动前缀缓存（Automatic Prefix Caching, APC）

在单个 vLLM 引擎实例内，Prefix Cache 是跨所有请求全局共享的，核心是**内容哈希**：

1. **链式哈希。** 请求的 Prompt 按 `block_size` 切成块，每个满块的哈希由“本块的 Token ID + 前一个块的哈希 + 额外键”算出。因为是链式依赖，只有从头到当前块的整段前缀完全一致才会命中。额外键包括 LoRA（低秩适配器）名、多模态输入的内容哈希、请求级的 `cache_salt`（只加在第一个块，靠链式哈希传给后面所有块）等。
2. **全局哈希表与引用计数。** 管理器维护全局映射 `cached_block_hash_to_block`。新请求的某个块哈希命中时，直接复用那个物理块：`ref_cnt` 加 1，并把它从空闲队列里摘出来（防止被淘汰），对应部分的 Prefill 就不用算了。
3. **惰性回收。** 请求结束时块不会被擦掉：`ref_cnt` 减为 0 后，块带着哈希挂回空闲队列的队尾。后续请求再命中它，就能直接“复活”；否则它会慢慢排到队首，被分配出去时才真正被覆盖，这就是 LRU（最近最少使用）淘汰。回收时有两个细节：
   * 一个请求的块是倒序挂回去的：最后一个块覆盖的前缀最长、最不容易被别人复用，所以最先淘汰。
   * 没写满、没有哈希的块不可能命中，直接放队首优先复用。

两个容易漏掉的边界：

* **只有写满的块才会进缓存**，所以命中是按块对齐的：一个 20 Token 的 Prompt 最多命中第一块的 16 个 Token。
* **即使整个 Prompt 都命中，最后一个 Token 也要重算**，因为需要它的 logits 来采样下一个词（源码里命中长度的上限是 `Prompt 长度 − 1`）。

共享边界：

* **跨实例隔离：** 默认情况下，每个引擎实例的显存池相互隔离。单机起多个 Data Parallel 进程时，每个都有自己独立的 KV Cache 和前缀缓存；想跨实例共享，需要借助 LMCache、Mooncake 等 KV 传输层。
* **配置隔离：** 不同的 LoRA、不同的 `cache_salt`（多租户隔离）会得到不同的哈希，天然不会互相命中。采样参数不进哈希，同样的前缀、不同的 temperature 可以共享；个别请求也可以用 `skip_reading_prefix_cache` 显式跳过缓存读取。
* **命中率取决于流量落在哪个实例上：** Prefix Cache 是实例私有的，多实例部署时，路由有没有“亲和性”决定了命中率。这正是网关层 KV 感知 / 亲和路由要解决的问题，不在本文范围内。

---

## 二、执行引擎与前向计算流（Forward Pass）

> **本章要点：** 调度器每步只决定每个请求算几个 Token，引擎把它们首尾拼成一条超级序列、一次前向算完，每层各读写自己的 KV Cache，最后只在每个请求的末位采样。

### 1. 调度器：没有 Prefill 与 Decode 之分

先看 Token 是谁安排的。V1 的 Scheduler 里**没有“Prefill 阶段”和“Decode 阶段”这两个概念**，每个请求只维护两个计数：

* `num_computed_tokens`：已经算好、KV 已写进缓存的 Token 数；
* `num_tokens_with_spec`：Prompt、已生成的 Token，加上本步要验证的草稿 Token 的总数。

每一步，调度器分配 Token 名额，让前者去追赶后者，本步要算的 Token 数就是两者的差（异步调度下还要计入 `num_output_placeholders`，这里略去）。几乎所有场景都是这个“追赶”的特例：

| 场景 | 本步新 Token 数 | 说明 |
| :--- | :--- | :--- |
| 普通 Decode | 1 | 上一步刚采样出的那个 Token，还没写进 KV Cache |
| 整段 Prefill | 整个 Prompt | 一步追上 |
| chunked prefill | 受预算限制，例如 5 | 分多步追上 |
| 前缀缓存命中 | Prompt 长度 − 命中长度 | 命中的部分，`num_computed_tokens` 一开始就有 |
| 投机采样 | 1 + m | m 个草稿 Token（见第三章）也算进 `num_tokens_with_spec` |
| 被抢占后重新调度 | 从头追赶 | `num_computed_tokens` 被清零 |

所以调度器不用为每种情况单独区分阶段，这些特性共用同一套“追赶”逻辑。下文仍用 Prefill / Decode 指“一次要算很多个 Token”和“只算 1 个 Token”的请求，只是调度器自己不区分。

**每一步的流程**（`Scheduler.schedule()`）：

1. 手里有一份 Token 预算（调度器里叫 `max_num_scheduled_tokens`，默认等于 `max_num_batched_tokens`），同时在跑的请求数受 `max_num_seqs` 限制。
2. **先排 running 队列里的请求。** 算出每个请求本步要算几个 Token，向 KV-cache Manager 申请对应的块。官方文档对这个策略的概括是：优先把所有 Decode 请求排进批次，预算还有剩时再安排 Prefill（代码里是按 running 队列的顺序逐个分配）。
3. **块不够就抢占。** 挑一个优先级最低的请求（默认的 FCFS（先来先服务）策略下是 running 队尾那个），释放它所有的块，`num_computed_tokens` 清零，放回 waiting 队首，之后重算。V1 的抢占只有“重算”（RECOMPUTE）一种，没有换出到 CPU（SWAP）的选项。被释放的块还带着哈希挂在空闲队列里，只要没被覆盖，重新调度时前缀缓存往往能把大部分进度捡回来。
4. **本步没有发生抢占，才从 waiting 接新请求。** 先查前缀缓存，得到已命中的 Token 数，再分配名额。装不下的长 Prompt 会被**切成若干 chunk**（chunked prefill，V1 默认开启）：这一步先算一个 chunk，后面几步接着算。
5. 输出 `SchedulerOutput`（每个请求本步的 Token 数、新分配的块等），交给 Executor 去执行。

**一个小例子（数字仅为演示）：** 设 `max_num_batched_tokens = 7`。B、C 处于 Decode，各占 1 个名额，剩下的 5 个名额分给还在 Prefill 的 A，于是这一步的 batch 是 `[5, 1, 1]`。如果 A 的 Prompt 有 40 个 Token，就要分 8 步才能算完，这就是 chunked prefill。下面两节用的正是这一步：A 恰好在这一步算完最后一个 chunk。

### 2. 超级序列拼接（Super Sequence）与 `query_start_loc`

传统 Batch 推理会把较短的序列在右侧补零（Right-Padding）来对齐，算力白白浪费在 Padding 上。vLLM 的做法是：把这一步所有请求的新 Token **首尾拼成一条一维的“超级序列”**，不管它们处于 Prefill 还是 Decode 阶段。

沿用上面的例子：A（Prefill 的最后一个 chunk，5 个新 Token）、B（Decode，1 个）、C（Decode，1 个）。

* 输入 Embedding 不会补齐成 $[3, 5, d]$，而是直接拼成 $[7, d]$（$d$ 是 hidden size）。
* 拼在一起之后没有分隔符，GPU Kernel 需要一把“边界尺子”来区分不同请求，防止注意力跨请求泄露，这就是 **`query_start_loc`**（查询起始位置偏移量）。它是各请求新 Token 数的前缀和：长度 `[5, 1, 1]` 对应 `[0, 5, 6, 7]`，即 A 占 `super_seq[0:5]`，B 占 `[5:6]`，C 占 `[6:7]`。
* 再配上记录各请求总长度（已有历史加本步新 Token）的 **`seq_lens`**（这里是 `[40, 20, 7]`），自定义 Attention Kernel 就能在一次计算里严格隔离不同请求，并施加因果掩码（Causal Mask）。

请求在超级序列里的先后顺序不影响结果（有些注意力后端会要求把 Decode 请求排在前面），这里把 A 放最前只是为了好画。

此外，每个请求还有自己的 **`block_table`**（该请求的块号列表，来自 `req_to_blocks`），以及这一步的 **`slot_mapping`**（每个新 Token 的 KV 该写进哪个槽位，槽位 = 块号 × `block_size` + 块内偏移）。这几组元数据一起，把“拼在一起的 Token”和“散落各处的块”对上了号，具体数值见图 3 右上角。

### 3. 逐层前向与 KV Cache 的读写

KV Cache 不是在网络最后才起作用，而是在**每一层 Decoder 内部**独立起作用。可以把一次 `step()` 的前向想成一条流水线，图 3 画出了数据怎么流、KV Cache 在哪里被读写：

<figure><img src="../../media/vllm/vllm-core/70a80381ee29ee183c07.svg" alt="fig_vllm_forward_pass.svg" loading="lazy"><figcaption>fig_vllm_forward_pass.svg</figcaption></figure>

*图 3　一步前向。超级序列用 `query_start_loc` 划分请求；每一层把新 K、V 写进自己那一份 KV Cache，再按 `block_table` 读回各请求自己的历史；最后只在每个请求的最后一个位置采样。颜色同图 2。*

图里有三点值得单独记住：

1. **每一层都有自己独立的一份 KV Cache。** 所以每一层都会重复“算当前 QKV → 把新 K、V 写进缓存 → 结合历史 K、V 算 Attention → 过 FFN（前馈网络）”这个过程。同一个块 ID 在每一层都指向各自张量里的同一个位置。
2. **拼在一起的只是行，Attention 才让 Token 之间发生关系。**
   * 超级序列里的 7 个 Token 只是同一个矩阵的 7 行。Embedding、QKV 投影、FFN 这些运算对每一行独立进行，Token 之间互不影响，拼接只是为了让 GPU 一次算完。
   * 真正让 Token 之间发生关系的只有 Attention：每个 Token 的 Q 去和 K 做点积，再按权重取 V。Q 不和别的 Q 计算。
   * 关键在于 K、V 从哪里来。每个 Q 要匹配的是**它自己那个请求的全部上下文**，也就是 KV Cache 里的历史 K、V，加上本步新写入的 K、V，而不是这一批里拼在一起的另外几个 Token。只用这 7 个 Token 的 K、V，既丢了历史，又会串到别的请求。
   * 以本例的数字来看：B 的 Q 和 20 个 K 做点积（19 个来自缓存，1 个是它自己）；A 的 5 个 Q 依次和 36、37、38、39、40 个 K 做点积（前 35 个来自缓存，其余是本步写入的、不晚于自己的）；C 的 Q 和 7 个 K 做点积。三个请求之间一次点积都没有。靠 `block_table` 和 `seq_lens` 找到历史，靠 `query_start_loc` 防止串到别的请求。
3. **只在最后才取每个请求的最后一个 Token。** 7 个 Token 穿过全部 $N$ 层后，模型只取每个请求最后一个位置的隐藏状态（源码里是 `logits_indices = query_start_loc[1:] - 1`），投影成词表概率，采样出各自的新 Token；其余位置的最终输出不参与采样。如果 A 这一步算的不是它 Prompt 的最后一个 chunk，它的采样结果会被丢弃、不产出新 Token（源码里为了简单，照样会算 logits）；这里 A 恰好算完了最后一个 chunk。

### 4. 常见疑惑：同步引擎不能中途插入新请求，为什么还说它是 Continuous Batching？

文档里常有一句看似矛盾的话：“Synchronous Engine 不支持中途插入新请求，但底层依然是 Continuous Batching。”两者说的不是同一层的事：

* **“不能插队”说的是接口。** 离线脚本调用 `llm.generate(prompts)` 时，外部一次性传入一批 Prompt，引擎进入阻塞的 `while has_unfinished_requests(): engine.step()` 循环，循环期间外部代码拿不到控制权，自然没法塞新请求。
* **“仍是 Continuous Batching”说的是调度方式。** 它的本质是**迭代级调度**（每一步都由 Scheduler 重新决定上场名单，见二.1）加上**无 Padding 的拼接**（见二.2）。同步引擎背后跑的仍是同一套 EngineCore（默认的多进程模式下，调度在 EngineCore 自己的循环里进行，`step()` 负责把输出取回来）：某个请求一生成结束符（EOS），下一步就让出名额和显存，waiting 里排队的请求立刻补位；被抢占的请求有空位后也会重新排回来。

---

## 三、投机采样（Speculative Decoding）的数学与工程本质

> **本章要点：** 普通 Decode 一步只能出一个 Token，因为下一步的输入要等上一步采样出具体的 Token ID；投机采样让小模型先猜一串、大模型一次并行验证（Decode 受显存带宽限制，多验几个位置几乎不加耗时），再用拒绝采样保证输出分布不变，适合中低 QPS（每秒请求数）的场景。

### 1. 为什么普通 Decode 必须串行？

一个常见的困惑：*“既然 Attention 可以通过矩阵并行计算，为什么普通 Decode 阶段不能一次性并行算出后面 5 个词？”*

症结不在 Attention 公式算不了，而在一次前向的两端，也就是最前面的 Embedding 查表和最后面的采样之间，隔着一道**从连续到离散的断层**。图 4 把一次前向画成一个闭环：

<figure><img src="../../media/vllm/vllm-core/19e7618b478200b430df.svg" alt="fig_vllm_autoregressive_loop.svg" loading="lazy"><figcaption>fig_vllm_autoregressive_loop.svg</figcaption></figure>

*图 4　一次前向是一个闭环：下一步的输入 token_id，只能来自上一步的采样结果。*

回边为什么绕不过去：

* **计算是连续的，语言是离散的。** 在图 4 的 ③（Transformer 层）内部，所有计算都是连续的矩阵乘法。从数学上讲，第 $t+1$ 个词的 Attention 公式完全写得出来，前提是它得有输入向量 $X_{t+1}$。
* **$X_{t+1}$ 从哪来？** 它必须通过图 4 中 ② 的 `Embedding_Table[token_id]` 查表得到，而这个 `token_id`，要等第 $t$ 个词把 ① → ⑤ 整条链路跑完，经 Argmax 或随机采样变成一个具体的整数之后，才存在。
* **“概率云”无法查表。** 在采样之前，第 $t+1$ 个词只是 15 万个可能性组成的概率分布 $P_t$，不知道该取词表的哪一行，GPU 在最前面的查表这一步就无从下手。
* **能不能用概率分布加权 Embedding 来跳过采样？** 不行。一方面，模型训练时输入的永远是词表里某一行的 Embedding，没见过多行混合的向量，硬喂会造成分布漂移和误差累积；另一方面，退一步说，就算可行，也要等第 $t$ 步跑完所有层才能得到 $P_t$，仍然是串行的。

### 2. 投机采样如何打破串行死结

既然被卡住的是“下一个输入还不知道”，那就先**猜**。投机采样引入一个很快的小模型（Draft Model），先“盲猜”并串行生成 $m$ 个候选词 $C_1, \dots, C_m$。对大模型（Target Model）来说，原本未知的未来变成了 $m$ 个具体的 `token_id`，于是它可以把原本 $m$ 次受显存带宽限制（Memory-bound）的串行 Decode，转化为**一次小规模的并行 Prefill**，也就是验证阶段（图 5）。

<figure><img src="../../media/vllm/vllm-core/38362018e6088da4025e.svg" alt="fig_vllm_spec_timeline.svg" loading="lazy"><figcaption>fig_vllm_spec_timeline.svg</figcaption></figure>

*图 5　串行 Decode 与投机采样的时间线（示意）。绿＝被接受，红＝被拒绝，蓝＝拒绝后补抽，金＝全部接受后多得的 bonus Token。“补抽”“bonus”的含义见本章 3。*

#### 验证阶段的核心公式

假设历史前缀长度为 $n$（KV Cache 已存在），小模型猜了 $m$ 个候选词，其特征矩阵为 $X_{\text{cand}} \in \mathbb{R}^{m \times d}$：

1. **并行计算候选词的 $Q, K, V$：**
   $$
   Q_{\text{cand}} = X_{\text{cand}} W_Q, \quad K_{\text{cand}} = X_{\text{cand}} W_K, \quad V_{\text{cand}} = X_{\text{cand}} W_V
   $$
2. **拼接历史缓存与当前候选词的 $K, V$：**
   $$
   K_{\text{total}} = \text{Concat}(K_{\text{cache}}, K_{\text{cand}}), \quad V_{\text{total}} = \text{Concat}(V_{\text{cache}}, V_{\text{cand}})
   $$
3. **带因果掩码的并行 Attention：**
   $$
   Z_{\text{cand}} = \text{Softmax}\left( \frac{Q_{\text{cand}} K_{\text{total}}^T}{\sqrt{d_k}} + M \right) V_{\text{total}}
   $$
   其中下三角掩码 $M \in \mathbb{R}^{m \times (n+m)}$（以 $n=3, m=3$ 为例）确保每个候选词只能看到历史前缀及排在自己前面的候选词：
   $$
   M = \begin{bmatrix} 0 & 0 & 0 & 0 & -\infty & -\infty \\ 0 & 0 & 0 & 0 & 0 & -\infty \\ 0 & 0 & 0 & 0 & 0 & 0 \end{bmatrix}
   $$

输出 $Z_{\text{cand}}$ 的形状是 $m \times d_v$，与输入同形，可以直接送进下一个 Decoder Block。注意力权重矩阵（$m \times (n+m)$）和最终输出是两个不同的东西，维度推导见附录 B；$Q, K, V$ 各自的直观含义见附录 A。

> **一个容易忽略的细节：验证其实有 $m+1$ 个位置。** 为了让第一个候选词 $C_1$ 也能被验证，需要“上一步采样出、但还没写进 KV Cache 的那个 Token”（记作 $C_0$）所在位置的输出分布，所以实际送进大模型的是 $[C_0, C_1, \dots, C_m]$。上面的公式为了简洁只写了候选词那几行，加上 $C_0$ 之后结论不变。第 $i$ 个位置的输出分布用来验证 $C_{i+1}$，最后一个位置的输出则正好用于下面的 bonus Token。这和二.1 里调度器的定义是一致的：开启投机采样的请求，本步要算的 Token 数是 $1 + m$。

### 3. 拒绝采样（Rejection Sampling）与数学无损保证

为了保证**最终生成结果的分布与单独运行大模型完全一致（无损加速）**，投机采样用拒绝采样（Rejection Sampling，论文里也叫 Speculative Sampling）当裁判。

#### （1）裁判规则：采纳还是拒绝？

假设当前要验证小模型猜的第 $i$ 个词 $x$（比如 $x = \text{“苹果”}$），小模型给出的概率是 $q(x)$，大模型并行前向后算出的概率是 $p(x)$：

* **情况 A：大模型比小模型更看好这个词（$p(x) \ge q(x)$）**
  * 举例：小模型觉得“苹果”的概率是 $0.4$，大模型算出来高达 $0.7$。
  * 判决：**直接采纳。** 既然挑剔的大模型比小模型更认可这个词，直接通过。
* **情况 B：大模型觉得这个词没那么靠谱（$p(x) < q(x)$）**
  * 举例：小模型很自信，给了“苹果”$0.8$ 的高概率；但大模型只给它 $0.2$（大模型觉得“香蕉”$0.6$ 才更合理）。
  * 判决：**不直接否决，而是按 $\frac{p(x)}{q(x)}$ 的概率“抽奖”决定。**
    * 这里 $\frac{p(x)}{q(x)} = \frac{0.2}{0.8} = 0.25$，即 25% 的概率仍然采纳，75% 的概率拒绝。
    * 系统在 $[0, 1]$ 之间生成均匀随机数 $r$：若 $r \le 0.25$，通过并采纳（小模型以 0.8 提出它，再乘上 0.25 的通过率，正好是大模型自己给它的 0.2）；若 $r > 0.25$，**拒绝（Reject）**，从该位置起后面的所有候选词及其 KV Cache 全部作废。

#### （2）被拒绝之后，用哪个词替代？

一旦第 $i$ 个候选词被拒绝，需要立刻从大模型的视角补抽一个定稿词。但**不能直接按大模型的原始分布 $p$ 抽**：刚才“苹果”已经享受过一次 25% 的抽奖机会并失败了，若再按 $p$ 抽，它的总被选中概率就会偏高。

因此要扣除小模型过度高估的部分，构建**修正后的残差分布（Adjusted Distribution）**：

$$
p'(v) = \text{norm}\Big( \max\big(0, \; p(v) - q(v)\big) \Big)
$$

沿用上面的数字举例（假设词表只有 3 个词）：

| 词表中的词 | 小模型概率 $q(v)$ | 大模型概率 $p(v)$ | 差值 $\max(0, p(v) - q(v))$ | 归一化后的补抽概率 $p'(v)$ |
| :--- | :---: | :---: | :---: | :---: |
| **苹果**（被拒绝的词） | $0.8$ | $0.2$ | $\max(0, 0.2 - 0.8) = \mathbf{0}$ | **$0\%$**（彻底排除） |
| **香蕉** | $0.1$ | $0.6$ | $\max(0, 0.6 - 0.1) = \mathbf{0.5}$ | $0.5 / 0.6 = \mathbf{83.3\%}$ |
| **橘子** | $0.1$ | $0.2$ | $\max(0, 0.2 - 0.1) = \mathbf{0.1}$ | $0.1 / 0.6 = \mathbf{16.7\%}$ |

**结果：** 系统按 $83.3\%$ “香蕉”、$16.7\%$ “橘子”的概率重新采样出一个新词（大概率抽到“香蕉”），作为这一步的最终定稿词。

> **关于“范围”：这里的 $p$、$q$ 都是整个词表上的分布。** 表里只有 3 个词，是为了好算的玩具词表；真实场景里每个 Token ID 都有一个概率，残差分布 $p'$ 也是在整个词表上定义的。
>
> * **谁提候选、谁打分：** 小模型在每个位置只“提”一个词（从 $q$ 里抽，vLLM 默认按 argmax 取，见三.4）；大模型不产生候选，只在同一个位置算出完整的 $p$，用来判断那个词收不收，被拒后也在整个词表上按 $p'$ 补抽。
> * **前提是共用同一套词表**（同一个 Token ID 对应同一个词），否则 $p(v)$ 和 $q(v)$ 没法比。vLLM 对 draft model（独立的小模型）会检查词表大小一致，不一致直接报错；它检查的只是大小，用同一系列的模型还得自己保证。EAGLE、MTP（Multi-Token Prediction，目标模型自带的多 Token 预测头）这类预测头通常本来就是对着目标模型训练的。
> * **草稿的词表更小也不影响无损：** 个别草稿（如 EAGLE-3 的精简词表）只覆盖一部分词，vLLM 会把它映射回目标模型的完整词表，词表外的词在 $q$ 里记为 0，它们的概率会在 $p'$ 里补回来。
> * **$p$ 是最终的采样分布：** 它已经按 temperature、top-k、top-p 处理过。小模型猜的词如果落在 top-p 之外，$p = 0$，必然被拒。

#### （3）全部通过：多得一个 bonus Token

假设小模型猜的 5 个词 $C_1 \dots C_5$ 全部通过验证。大模型在并行前向时，最后一个位置（$C_5$ 所在位置）的输出，本来就是“给定到 $C_5$ 为止的所有词时，下一个词的概率分布”，因此可以直接用它**额外采样出第 6 个词**，相当于跑一次前向吐出 6 个词。

#### （4）为什么是无损的

* **Greedy（$\text{Temperature} = 0$）：** 规则退化得很简单：大模型概率最大的词等于小模型猜的词就采纳，否则直接替换为大模型概率最大的词。
* **随机采样（$\text{Temperature} > 0$）：** “按比例接受 + 残差补抽”可以严格证明输出分布就是 $p$：

  $$
  \text{最终选出词 } x \text{ 的总概率} = \text{直接被采纳的概率} + \text{被拒绝后由残差分布补抽出的概率} \equiv p(x)
  $$

  具体地，把两条路径加起来：

  * **接受路径：** 词 $x$ 先由小模型抽中（概率 $q(x)$），再以 $\min\big(1, \tfrac{p(x)}{q(x)}\big)$ 的概率被接受，所以经这条路径输出 $x$ 的概率是 $q(x)\cdot\min\big(1, \tfrac{p(x)}{q(x)}\big) = \min\big(p(x), q(x)\big)$。
  * **补抽路径：** 整体被拒绝的概率是 $\beta = 1 - \sum_v \min\big(p(v), q(v)\big) = \sum_v \max\big(0, p(v) - q(v)\big)$。被拒绝后按残差分布 $p'(x) = \max\big(0, p(x) - q(x)\big) / \beta$ 补抽，所以经这条路径输出 $x$ 的概率是 $\beta \cdot p'(x) = \max\big(0, p(x) - q(x)\big)$。

  两者相加：
  $$
  \min\big(p(x), q(x)\big) + \max\big(0, p(x) - q(x)\big) = p(x)
  $$
  无论小模型猜得多准或多离谱，最终每个词被选中的概率都恰好等于大模型自己的 $p(x)$，与单独运行大模型数学等价（Mathematically Lossless）。这是精确算术下的结论；实际受浮点精度和 batch 大小影响，开不开投机采样，输出并不保证逐 Token 相同（官方文档的说明）。

### 4. 在 vLLM 里怎么用

* **有哪些“猜”的方法：** 不需要额外模型的有 n-gram、suffix decoding；需要额外小模型或预测头的有 draft model、EAGLE、MTP、Medusa、MLP speculator 等，还有一次并行猜出多个词的 Parallel Draft Model。启动参数是 `--speculative-config`，对应 `SpeculativeConfig` 里的 `method`，草稿长度由 `num_speculative_tokens` 控制。官方文档的归纳是：基于模型的方法（EAGLE、MTP、draft model 等）降延迟的效果最好；n-gram、suffix 这类简单方法收益有限，但高峰期不会增加负载。
* **草稿怎么取词：** vLLM 默认让草稿按 argmax 取词（`draft_sample_method` 默认是 `greedy`），草稿概率视为 one-hot，即 $q(x)=1$：接受概率就是 $p(x)$，被拒绝后从“去掉草稿词之后的 $p$”里补抽，仍然无损。设成 `probabilistic` 才会按上面的 $p/q$ 计算，代价是额外的 GPU 显存。n-gram、suffix 这类没有草稿分布的方法同理。
* **什么时候划算：** 文档写明它面向**中低 QPS、Memory-bound** 的场景。官方的定性对照表里，基于模型的方法（EAGLE、MTP、draft model 等）在低 QPS 下收益最高，到高 QPS 降为“中等”或“中到高”；n-gram、suffix 反过来，从“低到中”升到“中”。实际收益取决于模型、流量、硬件和采样设置。常见的解释和三.2 一致：Decode 受显存带宽限制，多算几个位置几乎是白送的，所以验证一次的耗时约等于普通 Decode 的一步；batch 变大、算力逐渐吃紧之后，这笔白送的收益就会缩水。
* **和调度器怎么配合：** 草稿 Token 被算进 `num_tokens_with_spec`（二.1）。验证之后，被拒绝的 Token 通过 `num_computed_tokens -= num_rejected` 回拨进度；它们在 KV Cache 里留下的 K、V 不需要擦除，下一步从回拨的位置重新写入就会覆盖。采样由 `rejection_sampler` 完成。

---

## 四、分布式架构与高并发工程演进

> **本章要点：** 单卡放不下或吞吐不够时，先选并行方式（数据并行 DP、张量并行 TP、流水线并行 PP、专家并行 EP），再看要不要拆开 Prefill 与 Decode；V1 靠多进程和前后端解耦，不让 CPU 上的杂活拖住 GPU。

### 1. 并行策略：DP、TP、PP、EP

面对超大模型或高并发的吞吐需求，推理集群通过几种基础并行策略来切分计算与显存：

| 策略 | 切分维度 | 核心机制 | 通信特征 | 典型适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **DP（数据并行）** | 切分请求（Batch） | 每组卡加载完整模型，各自独立处理不同请求 | 稠密模型下零通信¹ | 单卡（或单个 TP 组）能装下模型，目标是线性提升总吞吐（QPS） |
| **TP（张量并行）** | 切分层内矩阵 | 多卡合力计算同一个请求的同一层 | 极其频繁（每层 2 次 All-Reduce：注意力输出投影后、MLP 下投影后各一次） | 降低单次推理延迟，强依赖单机 NVLink（TP=2/4/8） |
| **PP（流水线并行）** | 切分网络层数 | 不同卡负责不同层段，接力传递激活值 | 通信量小（只在段边界做点对点传输） | 单机装不下、需要跨机时；没有 NVLink 的卡（如 L40S）也更适合 PP；要注意流水线气泡 |
| **EP（专家并行）** | 切分 MoE（混合专家）的专家 | 每张卡放一部分专家，Token 按路由结果发往对应专家 | 每个 MoE 层前后各一次集合通信（分发与汇总）；默认用 all-gather + reduce-scatter 实现，DeepEP 等后端才是真正的 all-to-all | DeepSeek 这类 MoE 模型，常与“DP 注意力”搭配 |

¹ MoE 模型例外：只要专家层跨 DP rank 切分（默认是 DP × TP 的张量并行组，开 `--enable-expert-parallel` 则是专家并行），各 DP rank 每一步都必须对齐前向，暂时没有请求的 rank 也要空跑一次（dummy forward）。

官方文档给的选型经验：单机多卡用 TP；单机装不下时，TP 取每台机器的卡数、PP 取机器数（例如 2 台 8 卡：`tensor_parallel_size=8`、`pipeline_parallel_size=2`）；没有 NVLink 的卡优先考虑 PP。

和前面章节的两处衔接：

* **TP 与 KV Cache：** TP 把 KV 头按卡切开，每个 rank 只存自己那部分头（头数少于 TP 数时会复制；MLA 模型是例外，每卡只有 1 个 KV 头），所以第一章公式里的 `num_kv_heads` 指的是**每卡**的头数。块的编号仍由 EngineCore 里唯一的 KV-cache Manager 统一分配，所有 rank 共用同一张 `block_table`，只是每张卡上同一个块存的是不同的头。
* **DP 与前缀缓存：** 每个 DP 副本都有独立的 KV Cache，这就是一.3 里“共享边界”的来源。

### 2. PD 分离（Prefill-Decode Disaggregation）

**问题从哪来。** 两个阶段对硬件的胃口相反：

* **Prefill：** 算力受限（Compute-bound），瞬间打满 Tensor Core，决定首 Token 延迟（TTFT，Time To First Token）；算完临时显存就能释放，不需要长期囤积 KV Cache。
* **Decode：** 显存带宽受限（Memory-bandwidth-bound），算力利用率很低，决定吐字速度（ITL，Inter-Token Latency，即相邻两个输出 Token 的间隔；平均每个输出 Token 的耗时叫 TPOT，Time Per Output Token）；需要大量显存常驻，同时维持上百个并发请求的历史 KV。

两者混跑会互相干扰。单机上的缓解办法是 chunked prefill（二.1）：把长 Prefill 切成 chunk，和 Decode 放进同一批，Decode 就不会被整段 Prefill 堵死。但 chunk 的大小（受 `max_num_batched_tokens` 限制）很难调，Prefill 仍在和 Decode 抢同一批 GPU，带 Prefill chunk 的步更长，Decode 的 ITL 仍会抖动（见图 6 的 (a)）。

**PD 分离怎么做。** 把 Prefill 和 Decode 放到不同的 vLLM 实例上：Prefill 实例算完 Prompt，通过 KV Connector（NIXL、Mooncake、LMCache 等）把 KV Cache 传给 Decode 实例，由 Decode 实例接手生成。Prefill 实例要等 KV 被 Decode 实例取走（或发送完成）之后，才能释放对应的块。

<figure><img src="../../media/vllm/vllm-core/4c82ba1244d7e44acd01.svg" alt="fig_vllm_pd_disaggregation.svg" loading="lazy"><figcaption>fig_vllm_pd_disaggregation.svg</figcaption></figure>

*图 6　混跑与 PD 分离的对比（示意）。本图的颜色只区分 Prefill（橙）与 Decode（蓝），和图 2、图 3 里 A / B / C 的颜色无关。*

**它解决什么、不解决什么。** 按 vLLM 官方文档的说法，价值有两点：一是**分别调 TTFT 和 ITL**，给两个实例选不同的并行策略和资源；二是**压低尾部 ITL**。文档认为调 chunked prefill 的 chunk 大小也能做到后者，但实践中很难调准，PD 分离更可靠。同时文档明确写了：**PD 分离不会提升吞吐。**

**代价。** 每个请求多一次 KV 传输，传输量随上下文长度线性增长。按一.1 的估算（128 KiB/Token × 8192 ≈ 1 GiB），再按理论峰值粗估：走 400 Gb/s 的网卡（约 50 GB/s）要二十毫秒左右，走 NVLink（H100 单向约 450 GB/s）则是几毫秒，实际吞吐会更低。另外还要调 Prefill 与 Decode 的实例配比，部署也更复杂（该特性在官方文档里仍标注为实验性）。所以它适合 TTFT / ITL 的 SLO（服务等级目标）很严、值得为此付出这些代价的场景，而不是默认选项。

### 3. `MultiprocExecutor` 与消息队列的顺序保证

多卡时，V1 把调度（EngineCore）和各卡的 GPU Worker 拆成独立进程（由 `MultiprocExecutor` 拉起 Worker），避免 Python 的 GIL（全局解释器锁）成为瓶颈；单卡时 Worker 就在 EngineCore 进程里。它们之间用 `MessageQueue`（`shm_broadcast.py`）通信：同机的 Worker 走共享内存环形缓冲区（传小数据）加 ZeroMQ 的 PUB/SUB（发布 / 订阅，传大数据），跨机的 Worker 走 ZeroMQ。执行顺序靠三点保证：

1. **单写多读的广播队列。** EngineCore 只有一条“发令”队列 `rpc_broadcast_mq`，所有 Worker 都是它的读者。每条指令（如 `execute_model`）每个 Worker 都会按**相同的顺序**读到，所以各卡严格按 Step 1、Step 2… 同步推进，不会抢任务，也不会乱序。
2. **单点回传。** 每个 Worker 另有自己的回传队列 `worker_response_mq`，但 EngineCore 只读其中一条：负责回传 `ModelRunnerOutput` 的是**最后一个 PP stage 的 TP rank 0**（PP = 1 时就是 rank 0）。只让一个 Worker 回传，避免多路结果重复和乱序。开启 KV Connector（比如 PD 分离）时是例外：EngineCore 会读所有 Worker 的回传，汇总各卡的 KV 收发状态，`ModelRunnerOutput` 本体仍取自上面的 output rank。
3. **按 `req_id` 对号入座。** `SchedulerOutput.num_scheduled_tokens` 是 `req_id → 本步 Token 数` 的字典；Worker 返回的 `ModelRunnerOutput` 带着 `req_ids` 和 `req_id_to_index`，调度器按 req_id 找回每个请求的采样结果，不依赖“下标碰巧一致”。

### 4. 前后端彻底解耦：API Server 与 EngineCore

V1 把面向用户的 **API Server（前端）** 与 **EngineCore（后端推理引擎）** 拆成独立进程，二者之间用 ZeroMQ 通信（图 1 里的 ②、⑥）：

* **API Server 承担所有 CPU 密集的杂活：** HTTP / OpenAI 协议解析、套对话模板与 Tokenize（`Renderer`）、请求校验与封装（`InputProcessor`）、Detokenize（`OutputProcessor`，包括多字节 UTF-8 字符的拼接）以及 SSE 流式推送。
* **EngineCore 只处理已 Token 化的请求：** 进来的是 Token ID 加采样参数等，出去的主要是新 Token ID；它不做 Tokenize / Detokenize，也不处理面向客户端的 HTTP 连接，避免高并发下 CPU 被占满、导致 GPU 饥饿（GPU Starvation）。
* **前端可以横向多开，也可以和引擎分机部署：** API Server 不持有显存和 KV 状态，可以用 `--api-server-count` 起多个进程，同时向后端喂数据（多开的 API Server 仍在 head 节点内）；大规模 DP 部署时，引擎节点可以用 `--headless` 只跑引擎，API Server 单独放在另一个节点。

---

## 五、从原理到参数：调参对照表

> **本章要点：** 每个参数都是前四章某个机制的旋钮；先判断瓶颈在显存、调度还是并行，再回到对应章节去调。

前面几章的机制，最终落到这些启动参数上。下表按“显存 → 调度 → 投机采样 → 并行 → PD 分离 → 前端”分组，每行写它控制什么、调大（或开启）会怎样、要注意什么。各参数的默认值随版本、硬件和使用场景而变，以 `vllm serve --help` 为准。

| 参数                                                     | 它控制什么（对应章节）                                 | 调大 / 开启的效果                                                                              | 注意                                                                                     |
| :----------------------------------------------------- | :------------------------------------------ | :-------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------- |
| `--gpu-memory-utilization`                             | 划给 vLLM 的显存比例，扣掉权重和激活后全部给 KV Cache（一.1）     | 块数变多，并发上限和前缀缓存容量上升，抢占减少                                                                 | 余量太少有 OOM（显存溢出）风险（激活峰值、其他进程占用）                                                              |
| `--max-model-len`                                      | 允许的最长上下文（一.1）                               | 支持更长的请求                                                                                 | 启动时要求 KV Cache 至少能装下一个这么长的请求；装不下就要调大显存比例或调小它                                           |
| `--kv-cache-dtype`                                     | KV 的数据类型，即公式里的 `dtype_num_bytes`（一.1）       | 例如 fp8 比 BF16 少一半字节，同样的显存约多一倍的块                                                         | 会影响精度，需要评估                                                                             |
| `--block-size`                                         | 块容量，即每块放多少 Token（一.1）                       | 管理开销更小，但内部碎片更多、前缀命中粒度更粗                                                                 | 一般保持默认（CUDA 上通常是 16）                                                                   |
| `--max-num-seqs`                                       | 同时运行的请求数上限（二.1，running 队列）                  | Decode 批更大，吞吐更高；但 KV 压力和单步耗时上升，更容易抢占                                                    | 官方建议抢占频繁时调小它                                                                           |
| `--max-num-batched-tokens`                             | 每步的 Token 预算（二.1）                           | Prefill chunk 更大，TTFT 和吞吐更好；Decode 的 ITL 更容易被 Prefill 拖慢                                | 官方建议：想要 ITL 平稳可取 2048 左右；追求吞吐、小模型大卡可取 8192 以上；关闭 chunked prefill 时不能小于 `max_model_len` |
| `--enable-chunked-prefill`                             | 是否把长 Prefill 切成 chunk（二.1）                  | V1 默认开启：Decode 优先，Prefill 用剩余预算                                                         | 关闭后整段 Prefill 一步算完，ITL 抖动更大                                                            |
| `--long-prefill-token-threshold`                       | 单个请求每步最多能占多少 Prefill Token（二.1）             | 调小的效果：长 Prompt 更不容易挤占预算                                                                 | 默认 0 表示不限制                                                                             |
| `--enable-prefix-caching`                              | 前缀缓存（一.3）                                   | V1 对支持的生成模型默认开启（`--no-enable-prefix-caching` 关闭）；系统提示、多轮对话、RAG（检索增强生成）这类前缀重复多的场景命中率高、省 Prefill | 前缀很少重复的场景收益有限；命中按满块对齐                                                                  |
| `--speculative-config`                                 | 投机采样：`method`、`num_speculative_tokens`（三.4） | 中低 QPS、Memory-bound 场景降低 ITL                                                            | 高 QPS 下收益通常降低，具体看官方的方法对照表                                                              |
| `--tensor-parallel-size`<br>`--pipeline-parallel-size` | TP / PP（四.1）                                | 每张卡的权重变少，留给 KV 的显存变多                                                                    | TP 降低单请求延迟但同步开销大，PP 通信少但有气泡；单机优先 TP，跨机 TP 取每机卡数、PP 取机器数，无 NVLink 优先 PP                 |
| `--data-parallel-size`<br>`--enable-expert-parallel`   | DP / EP（四.1）                                | DP 线性提升吞吐；EP 把 MoE 的专家分到不同的卡                                                            | DP 副本各有独立的 KV Cache 和前缀缓存；MoE 配合 DP 时各 rank 每步要同步                                      |
| `--kv-transfer-config`                                 | KV Connector，PD 分离的 KV 传输（四.2）              | 分别调 TTFT 和 ITL，压低尾部 ITL                                                                 | 不提升吞吐；要额外调 P:D 配比；官方标注为实验性                                                             |
| `--api-server-count`                                   | 前端 API Server 的进程数（四.4）                     | 大 DP 规模下，缓解 API Server 成为瓶颈                                                             | 默认等于 `data_parallel_size`（hybrid 负载均衡取本机 DP 数，external 负载均衡取 1）；多开的进程仍在 head 节点内         |

**抢占频繁时怎么办。** 官方文档给的建议是：提高 `gpu_memory_utilization`；降低 `max_num_seqs` 或 `max_num_batched_tokens`；增大 TP（每张卡留给 KV 的显存更多，但同步开销变大）；增大 PP（同样让每张卡的权重更少，但可能带来延迟代价）。抢占次数可以通过 Prometheus 指标观察。

---

## 附录 A：Q、K、V 的直观物理含义

Transformer 把“索引”与“内容”解耦，把 Self-Attention 建模为信息检索与融合：

* **Query（$Q$）—— 查询意图：** 当前词主动发出的检索信号（例如代词 `"it"` 发出“寻找有生命特征的单数主语”的信号）。
* **Key（$K$）—— 索引标签：** 每个词对外展示的特征招牌，仅用于与 $Q$ 做点积匹配（例如 `"animal"` 挂出“动物、单数主语”的标签）。
* **Value（$V$）—— 实际内容：** 词真正携带的语义干货。一旦 $Q \cdot K^T$ 匹配得分高，模型便按 Softmax 权重抽取对应的 $V$ 加权融合，生成送往下一层的向量 $Z$。

## 附录 B：$Z_{\text{cand}}$ 的真实形状（$m \times d_v$）

三.2 里的输出 $Z_{\text{cand}}$，很容易和中间的注意力权重矩阵在维度上混淆。以候选词数量 $m = 3$、历史缓存长度 $n = 3$、特征向量维度 $d_k = d_v = 4096$ 为例（沿用三.2 的简化写法，只看候选词那几行，也只画单头注意力；真实的 Llama-3-8B 是 32 个 Q 头、8 个 KV 头、head_dim = 128，注意力按头分别计算），历史前缀长度 $n=3$ 在矩阵乘法的中间步骤就被**加权求和“吸收”掉了**：

* **第一步：计算注意力权重矩阵（出现 $m$ 与 $n+m$）**
  拿 3 个候选词的 $Q$，与全部 6 个词（3 个历史词 + 3 个候选词）的 $K^T$ 做点积：
  $$
  [3, \; 4096] \times [4096, \; 6] \longrightarrow [3, \; 6]
  $$
  * **行数为 $3$（即 $m$）：** 代表 3 个候选词。
  * **列数为 $6$（即 $n+m$）：** 代表每个候选词对前面所有 $3+3=6$ 个词的关注度百分比（掩码矩阵 $M$ 的维度同样是 $[3, 6]$）。

* **第二步：乘以 $V_{\text{total}}$ 得到 $Z_{\text{cand}}$（中间的 $6$ 被消掉）**
  用 $[3, 6]$ 的权重矩阵，对 6 个词的实际内容 $V_{\text{total}}$（维度 $[6, 4096]$）做加权求和：
  $$
  [3, \; \cancel{6}] \times [\cancel{6}, \; 4096] \longrightarrow [3, \; 4096]
  $$
  * **行数 $= m = 3$：** 输入 3 个候选词，输出依然是这 3 个候选词。
  * **列数 $= d_v = 4096$：** 代表每个词融合上下文信息之后的新特征向量维度。只有保持 $[3, 4096]$ 的形状，它才能原封不动地送进下一个 Decoder Block。

## 附录 C：缩写速查

| 缩写 | 全称 | 含义 |
| :--- | :--- | :--- |
| TTFT | Time To First Token | 从发出请求到收到第一个输出 Token 的时间（首 Token 延迟） |
| ITL | Inter-Token Latency | 相邻两个输出 Token 之间的间隔；看每一个间隔，所以能反映尾部抖动（如 p99） |
| TPOT | Time Per Output Token | 平均每个输出 Token 的耗时（不含第一个），一般按请求取平均；和 ITL 很接近，vLLM 的指标文档里 `inter_token_latency_seconds` 也标注为 TPOT |
| QPS | Queries Per Second | 每秒处理的请求数 |
| SLO | Service Level Objective | 服务等级目标，例如“99% 的请求 TTFT 小于 1 秒” |
| DP / TP / PP / EP | Data / Tensor / Pipeline / Expert Parallelism | 数据 / 张量 / 流水线 / 专家并行（四.1） |
| MoE | Mixture of Experts | 混合专家模型：每层有多组“专家”，每个 Token 只激活其中几组 |
| Q / K / V | Query / Key / Value | Attention 里的查询、索引、内容向量（附录 A） |
| KV | Key / Value | KV Cache 就是缓存历史 K、V 的显存（第一章） |
| MLA | Multi-head Latent Attention | 把 KV 压缩成低维向量再缓存的注意力变体（如 DeepSeek），KV Cache 更小 |
| FFN | Feed-Forward Network | Transformer 层里 Attention 之后的前馈网络（也叫 MLP） |
| LM Head | Language Model Head | 最后把隐藏状态投影成词表概率的线性层 |
| LoRA | Low-Rank Adaptation | 低秩适配器：给基础模型挂的轻量微调权重 |
| MTP | Multi-Token Prediction | 目标模型自带的多 Token 预测头，可直接当投机采样的草稿 |
| APC | Automatic Prefix Caching | 自动前缀缓存（一.3） |
| LRU | Least Recently Used | 最近最少使用，一种淘汰策略 |
| FCFS | First Come First Served | 先来先服务，调度器默认的排队策略 |
| EOS | End Of Sequence | 序列结束符 |
| SSE | Server-Sent Events | 服务端向客户端持续推送文本的 HTTP 机制，流式输出用它 |
| GIL | Global Interpreter Lock | Python 的全局解释器锁 |
| NCCL | NVIDIA Collective Communications Library | NVIDIA 的多卡集合通信库（All-Reduce 等） |
| PUB/SUB | Publish / Subscribe | ZeroMQ 的发布 / 订阅模式：一个发送端，多个订阅者都能收到 |
| OOM | Out Of Memory | 显存（或内存）溢出 |
| RAG | Retrieval-Augmented Generation | 检索增强生成 |
| PD 分离 | Prefill-Decode Disaggregation | 把 Prefill 和 Decode 拆到不同实例上（四.2） |

---

## 参考与延伸阅读

**论文**

* Kwon 等，*Efficient Memory Management for Large Language Model Serving with PagedAttention*，SOSP 2023（[arXiv:2309.06180](https://arxiv.org/abs/2309.06180)）：PagedAttention 与块式 KV Cache。
* Leviathan 等，*Fast Inference from Transformers via Speculative Decoding*，ICML 2023（[arXiv:2211.17192](https://arxiv.org/abs/2211.17192)）；Chen 等，*Accelerating Large Language Model Decoding with Speculative Sampling*（[arXiv:2302.01318](https://arxiv.org/abs/2302.01318)）：投机采样与拒绝采样的无损性。
* Agrawal 等，*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*（[arXiv:2403.02310](https://arxiv.org/abs/2403.02310)）：chunked prefill 与不卡顿（stall-free）调度。
* Zhong 等，*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*，OSDI 2024（[arXiv:2401.09670](https://arxiv.org/abs/2401.09670)）：PD 分离。

**博客与文档**

* Aleksa Gordić，*Inside vLLM: Anatomy of a High-Throughput LLM Inference System*，2025-09-05（[vllm.ai/blog/2025-09-05-anatomy-of-vllm](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)）：V1 架构全景，和本文大部分章节对应。
* vLLM 仓库里的 `docs/`：`design/prefix_caching.md`、`configuration/optimization.md`（chunked prefill 与抢占）、`features/speculative_decoding/`、`features/disagg_prefill.md`、`serving/parallelism_scaling.md`、`serving/data_parallel_deployment.md`。

**源码入口**（v0.23.1rc0）

| 主题 | 文件 |
| :--- | :--- |
| 块池、前缀缓存、块数计算 | `vllm/v1/core/block_pool.py`、`kv_cache_manager.py`、`kv_cache_utils.py`、`single_type_kv_cache_manager.py`（`req_to_blocks`） |
| 调度器 | `vllm/v1/core/sched/scheduler.py` |
| 请求预处理 | `vllm/renderers/`、`vllm/v1/engine/input_processor.py` |
| 元数据与前向 | `vllm/v1/worker/gpu_model_runner.py`、`block_table.py`（Model Runner V1）；`vllm/v1/worker/gpu/`（Model Runner V2） |
| 投机采样 | `vllm/v1/spec_decode/`、`vllm/v1/sample/rejection_sampler.py` |
| 多进程执行与消息队列 | `vllm/v1/executor/multiproc_executor.py`、`vllm/distributed/device_communicators/shm_broadcast.py` |
| 前后端 | `vllm/v1/engine/async_llm.py`、`core.py`、`core_client.py` |
