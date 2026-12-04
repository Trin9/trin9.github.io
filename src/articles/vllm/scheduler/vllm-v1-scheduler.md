---
title: vLLM Scheduler 调度逻辑解析（v1 架构）
date: 2026-12-04
description: 从 Engine Core 的执行闭环出发，梳理请求队列、Token 预算、KV Cache 分配与抢占。
tags:
  - vllm
  - scheduler
sourceId: 90f4fd2c0d49d3c7be682e2ceba651b5713d9b1fbb80329705125ad4158854c9
---

本文基于 vLLM 仓库中的 v1 调度器实现进行解析，核心代码路径包括：

- `vllm/v1/core/sched/scheduler.py`
- `vllm/v1/core/sched/output.py`
- `vllm/v1/core/sched/request_queue.py`
- `vllm/v1/request.py`
- `vllm/v1/engine/core.py`

本文旨在帮助读者理解 vLLM v1 Scheduler 的核心原理：
1. 明确调度器在整条推理链路中的角色与职责。
2. 剖析内部状态与请求队列的管理机制。
3. 深入理解核心调度策略与完整的执行闭环。

---

[上游 Scheduler 源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)

<details><summary>展开调度流程概览</summary><figure><img src="../../../media/vllm/scheduler/vllm-v1-scheduler/c7662bbd6fe8440743d7.png" alt="scheduler-overview.png" loading="lazy" style="width:520px"><figcaption>scheduler-overview.png</figcaption></figure></details>

## 1. 核心概念与背景

### 1.1 调度器在系统中的职责

Scheduler 在整个生命周期中扮演着资源分配和任务规划的角色。在每个 step（调度步）中，它主要承担三个核心任务：

1. **工作量计划**：决定本轮处理哪些 Request、每个 Request 计算多少 Token。
2. **资源分配**：分配所需的 KV Cache Block（包括 Prefix Cache、Encoder Cache 等约束下的分配）。
3. **状态收敛**：在模型前向执行完成后，接收输出，更新 Request 状态（如完成、重入队列或释放资源）。

这个闭环在 Engine 层表现得非常清晰：

```python
# vllm/v1/engine/core.py (代码结构简化)
scheduler_output = self.scheduler.schedule()
future = self.model_executor.execute_model(scheduler_output, non_block=True)
model_output = future.result()
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

- `schedule` 方法只负责“做计划”并“分配资源”。
- 真正的前向计算在 `worker/model_runner` 侧执行。
- `update_from_output` 是确认模型结果，将“计划”变为“事实”的过程。

这三个核心阶段的边界和数据流流转如下：

<figure><img src="../../../media/vllm/scheduler/vllm-v1-scheduler/403e028383780f7ffd95.svg" alt="Engine Core、Scheduler 与 Model Executor 的执行时序" loading="lazy" style="width:100%"><figcaption>Engine Core、Scheduler 与 Model Executor 的执行时序</figcaption></figure>

### 1.2 统一的“进度追赶”模型

为了统一处理 Prefill、Decode 和 Speculative Decode，scheduler用的是一种“进度追赶”的模型。

在 v1 架构中，Request 没有硬性的 Prefill 或 Decode 阶段划分，而是抽象为两个进度指标：
- `num_computed_tokens`：已经计算过的 Token 数量。
- `num_tokens_with_spec`：总共需要计算的 Token 数量（包含推测出的 Token）。

整个调度的核心目标就是计算出**每轮需要多少 Token 才能让前者追赶上后者**。基于此，Chunked Prefill、普通的 Decode，甚至 Speculative Decode 都被收敛到相同的调度逻辑中。

```python
# NOTE(woosuk) on the scheduling algorithm:
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec. num_tokens_with_spec =
# len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec. This is general enough to cover
# chunked prefills, prefix caching, speculative decoding,
# and the "jump decoding" optimization in the future.
```

下面的流程图直观展现这种“不断循环、逐步填补差距”的追赶模式 ：

<details><summary>请求由进队到结束的状态变化</summary><figure><img src="../../../media/vllm/scheduler/vllm-v1-scheduler/99be4142b59b4d110bb0.svg" alt="请求由进队到结束的状态变化" loading="lazy" style="width:100%"><figcaption>请求由进队到结束的状态变化</figcaption></figure></details>

**💡“进度追赶”在不同阶段的实现**

1. **Prefill（Prompt 准备）阶段**：
   当请求刚到达时，带着比如 100 个词的 Prompt，此时系统**明确知道**当前阶段的 Target 就是 100。
   在引入了 **Chunked Prefill（分块预填充）** 之后，系统为了防止这 100 个 Token 霸占所有算力和显存导致别的请求卡顿，会根据当前的 `token_budget`，将它切碎。比如第一步只做 40 个 Token 的前向传播（矩阵乘法天然支持多个 Token 一块算，并非只能一个一个算），下一轮再算 60 个。
2. **Decode（正常解码）阶段**：
   进入了逐字生成阶段。由于大模型的自回归特性，此时每调一次 Scheduler，Target 只会向后推 **1** 位步幅。也就是“逐个 Token 计算追平”。
3. **Speculative Decoding（投机解码）阶段**：
   这是使用“进度追赶”这种模式的初衷。在这个模式下，小模型会一口气先猜出 $K$ 个草稿词（比如 5 个）。这时 Target 会瞬间超前进度 $K + 1$ 个身位。Scheduler 会尝试在一个 schedule step 里面拉平进度。

vLLM放弃了原来的 Prefill 阶段和 Decode 阶段的划分，更新成这种数值追赶的模式，从而更好地兼容这三种完全不同的执行模式。

### 1.3 核心数据结构

在系统的整个流转生命周期中，参与调度的核心实体对象主要有以下三类，它们的作用区分如下：

- **调度对象**：`Request`（携带请求进度、状态和元数据）
- **资源对象**：KV blocks、Encoder cache、Token budget、Running slots
- **输出对象**：`SchedulerOutput`，它是联结 Scheduler 与 Worker 的桥梁，关键字段包括：
  - `num_scheduled_tokens`: 每个 Request 本轮获批计算的 Token 数量。
  - `scheduled_new_reqs` / `scheduled_cached_reqs`: 供 Worker 使用的数据实体。
  - `preempted_req_ids` / `finished_req_ids`: 状态信号，用于资源整理。

---

## 2. 结构与组件设计

### 2.1 调度层级划分

从宏观上看，Scheduler 内部的组件及其交互可以划分为以下几个功能层次：

1. **队列层**：维护 `waiting` / `skipped_waiting` / `running` 队列。
2. **资源层**：`KVCacheManager`、`EncoderCacheManager`，负责物理显存映射管理。
3. **连接器层**：各类 Connector（如 KV connector），处理多节点或分离架构下的依赖约束。
4. **策略层**：控制公平性（FCFS / PRIORITY），以及长序列截断（Long prefill threshold）等。
5. **回写层**：处理模型输出与请求进度的原子收敛（`update_from_output`）。

### 2.2 资源预留与策略开关

在 Scheduler 初始化阶段，会确定一系列决定后续管理行为的关键控制策略和资源预留机制：

```python
# vllm/v1/core/sched/scheduler.py
self.waiting = create_request_queue(self.policy)
self.skipped_waiting = create_request_queue(self.policy)
self.running: list[Request] = []

self._inflight_prefills: set[Request] = set()
```

初始化时即确定的关键行为：
- `policy`: FCFS（先到先得）或 PRIORITY（优先级）。
- `_inflight_prefills`: 维护正在进行异步 KV 载入的请求，预留资源以防死锁。
- `dynamic_sd_lookup`: 动态评估投机解码（Speculative Decoding）的 K 值。

---

## 3. 请求状态与队列管理

### 3.1 队列拆分的设计意图

最新版的 vLLM 并没有将所有处于等待状态的请求塞入一个统一的等待池，而是专门拆分成了多个队列以应对异步依赖：
- `waiting` 队列：条件满足，当前可直接尝试调度的请求。（对应请求的状态：`RequestStatus.WAITING` 或 `RequestStatus.PREEMPTED`）
- `skipped_waiting` 队列：当前被外部条件阻塞的请求。（对应请求的状态：`WAITING_FOR_REMOTE_KVS`、`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`、`WAITING_FOR_STREAMING_REQ` 等特化的阻塞态）
- `running` 队列：本轮之前已经在计算且未被抢占的请求。（对应请求的状态：`RequestStatus.RUNNING`）

其状态转移过程可以描述如下：

<figure><img src="../../../media/vllm/scheduler/vllm-v1-scheduler/892724970cb1a11b74fe.svg" alt="单步调度的运行队列与等待队列处理流程" loading="lazy" style="width:100%"><figcaption>单步调度的运行队列与等待队列处理流程</figcaption></figure>

**状态转移过程：**
1. **入队**：新来的请求默认进入 `waiting` 队列，处于 `WAITING` 状态。
2. **正常调度**：调度器从 `waiting` 提取请求，若显存和 Token 额度充足，赋予物理资源并将状态改为 `RUNNING`，移入 `running` 队列执行计算。
3. **抢占回退**：若系统过载（如生成变长导致缓存耗尽），正在计算的请求会被剥夺物理显存，状态标记为 `PREEMPTED` 并打回至 `waiting` 队列头部重新排队。
4. **异步挂起**：若在调度 `waiting` 时，发现该请求需要等待千兆网络传本地缺失的 KV，或是等待 CPU 后台编译正则表达式约束，则将其置为对应的阻塞态，并扔进 `skipped_waiting` 队列被挂起。
5. **巡检唤醒**：在每一轮调度时，系统会快速扫描 `skipped_waiting` 队列的头部，一发现网络结束或 CPU 编译结束，立刻将其恢复，拉回 `waiting` 队列重获上显卡计算的资格。

**设计优势**：
1. 避免调度器反复扫描明知处于阻塞状态的请求，提升匹配效率。
2. 在 PRIORITY 策略下，可以安全地在两个队列头部比较请求优先级，判断是否需要“抢占”。

### 3.2 队列选择机制

面对拆分后的多个排队区域，代码必须在公平调度和优先级抢断之间做出平衡。`_select_waiting_queue_for_scheduling` 函数负责裁决按何种顺序吸收等待中的新请求：

```python
def _select_waiting_queue_for_scheduling(self):
    if self.policy == SchedulingPolicy.FCFS:
        return self.skipped_waiting or self.waiting or None

    if self.waiting and self.skipped_waiting:
        waiting_req = self.waiting.peek_request()
        skipped_req = self.skipped_waiting.peek_request()
        return self.waiting if waiting_req < skipped_req else self.skipped_waiting

    return self.waiting or self.skipped_waiting or None
```

FCFS 分支里先看 `skipped_waiting`，这是因为：一个请求既然能出现在这里，说明它在其早前的生命周期中已经被接纳过一次并由于外部 IO 被挂起（因此它客观上“来得更早”）。当它的外部依赖满足时，秉持“先到先得”原则，调度器理所当然应该优先将其拉回主道，而不是去处理新队伍 `waiting` 里的请求。若 `skipped_waiting` 为空，才退回到普通的 `waiting` 队列。

如果不是 FCFS 分支，则认为是基于 PRIORITY（优先级）调度。在 Python 中，`<` 符号会自动调用对象的 `__lt__` (less than) 方法。`Request.__lt__` 在代码里被实现为优先级的比较机制（依次比较 `priority` -> `arrival_time` -> `request_id`）。因此 `waiting_req < skipped_req` 就是直接在比较：两个队列头部，谁更迫切需要被处理。

最后的 `return self.waiting or self.skipped_waiting or None` 仅在触发优先级模式且至少有一个队列为空时才到达，它并非强调谁绝对优先，而是一个兜底逻辑：“两个队列中哪个有未处理的请求，就返回谁”。




### 3.3 阻塞状态的唤醒与提升

被暂时挂在 `skipped_waiting` 中的异步请求，会在满足特定外部条件后重新进入主调度流。调度循环会通过 `_try_promote_blocked_waiting_request` 主动巡检，并尝试提升状态：
- `WAITING_FOR_REMOTE_KVS`: 检查对应的连接器是否告知 `finished_recving`。
- `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`: 检查语法树解析是否完成。

```python
if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
    if request.request_id not in self.finished_recving_kv_req_ids:
        return False
    # 如果远端 KV 已就绪，将其提升回常规状态
    self._update_waiting_for_remote_kv(request)
    request.status = RequestStatus.PREEMPTED if request.num_preemptions else RequestStatus.WAITING
    return True
```

---

## 4. 核心调度主干逻辑

### 4.1 schedule 函数的执行骨架

`schedule()` 是每一次调度的主入口，它的执行核心可以提炼为以下动作序列：
1. **预算初始化**：从全局配置中获取本轮可用 Token 额度、并发数上限等状态限制。
2. **优先保障运行中**：分配本轮 `running` 队列所需的 Token 及物理块。
3. **吸收新请求**：如果 `running` 调度没有发生抢占且系统资源充足，尝试接纳新的请求（会处理动态 Speculative K 的运算）。
4. **打包输出与乐观推演**：构建 `SchedulerOutput` 并执行“乐观前推”更新计数。

主干的执行逻辑如下：

**第一步：遍历 `self.running` (正在执行的请求)**
```python
while req_index < len(self.running) and token_budget > 0:
    request = self.running[req_index]

    # 1. 算一下这个请求这轮还需要多少个新 token
    num_new_tokens = request.num_tokens - request.num_computed_tokens

    # 2. 去 KVCacheManager 里申请物理显存块
    new_blocks = self.kv_cache_manager.allocate_slots(...)

    # 3. 如果申请失败，说明显存满了，触发抢占 (Preempt)
    if new_blocks is None:
        self._preempt_request(preempted_req)
        break

    token_budget -= num_new_tokens
```

**第二步：遍历 `self.waiting` / `self.skipped_waiting` (排队中的新请求或被唤醒请求)**
```python
while kwargs and token_budget > 0:
    request = request_queue.peek_request()

    # 1. 算一下新请求需要多少 token
    num_new_tokens = request.num_tokens - num_computed_tokens

    # 2. 为新请求申请物理显存块
    new_blocks = self.kv_cache_manager.allocate_slots(...)

    if new_blocks is None:
        break # 显存不够容纳新请求，直接结束接纳

    # 3. 申请成功，将请求从 waiting 移入 running
    request_queue.pop_request()
    self.running.append(request)
```

**第三步：打包与乐观推演**
将算好的 `num_scheduled_tokens` 打包成 `SchedulerOutput` 丢给底层的 GPU Model Runner 执行。同时调用 `_update_after_schedule` 将进度乐观前推。

### 4.2 处理正在运行的请求 (Handling Running Requests)

这部分的主要逻辑是为正在计算的请求（`running` 序列）续配资源，如果发现物理资源被耗尽，则会触发抢占回退。单次计算的 Token 申请量不仅是一个定值，还受到这些约束：
- 追赶距离 (`num_tokens_with_spec` - `num_computed_tokens`)。
- 全局 Token 资源池限制 (`token_budget`)。
- 长度约束 (`max_model_len` 及各类对齐裁剪)。

当 `allocate_slots`（分配物理 KV Cache）失败时，触发基于策略的 **抢占（Preemption）**。

```python
while True:
    new_blocks = self.kv_cache_manager.allocate_slots(...)
    if new_blocks is not None:
        break # 分配成功

    # 失败则抢占优先级最低的请求（当前策略决定）
    preempted_req = self._get_req_to_preempt()
    self._preempt_request(preempted_req, scheduled_timestamp)
    if preempted_req == request:
        break # 如果抢占了自己，跳出当前请求的调度
```

### 4.3 吸纳全新的/等待中的请求 (Handling Waiting Requests)

当运行队列遍历结束且没有发生抢占，在资源（如剩余的 token_budget）允许的情况下系统会尝试通过内部检查从等待队列吸纳请求开始计算。此阶段发生的操作：
1. 如果是阻塞的请求，尝试调用 `_try_promote_blocked_waiting_request` 提升状态。
2. 计算 Prefix Cache Hit 命中率。
3. 计算所需的新块 `num_new_tokens` 并进行物理分配 `allocate_slots`。
4. 分配成功后将状态移至 `RUNNING`。

### 4.4 状态先行的“乐观推演” (_update_after_schedule)

在这套架构里，紧跟在 `schedule` 打包好 `SchedulerOutput` 之后，调度器在模型尚未完成执行前，就会立刻调用 `_update_after_schedule` 将请求里的 `num_computed_tokens` 向前“乐观推移”（此外也会保存路由专家的缓存快照以供复用）。

> 这里的“路由专家”指的是 MoE / Routed Experts 这类模型里的专家选择信息。调度器先把本轮对应的 block id 快照下来，是为了后面 `update_from_output` 还能根据同一批 token 对应到哪些 expert 来恢复结果；即使中间又发生了一次调度或者抢占，这份快照也能保住上下文。

```python
for req_id, n in scheduler_output.num_scheduled_tokens.items():
    request = self.requests[req_id]
    request.num_computed_tokens += n
```

其工程意义在于：
1. **解除时序强依赖**：使并发流水线中的下一次 schedule 时能正确感知已被计划好的负载进度。
2. **容错与补偿**：这是个“乐观估计”。若模型输出拒绝了投机解码的某些 Token，相关进度会在随后的 `update_from_output` 中被精确回滚。

### 4.5 与模型执行结果闭环 (update_from_output)

如果说 `schedule` 只是一种推测与规划，那么 `update_from_output` 就是接收模型真正计算后的真实果实，并完成调度的核心收敛枢纽。

它负责解析 Worker 回送的 `model_output`，同步并强制纠准 Request 的绝对状态：
1. **Speculative Decode 修正**：处理被拒绝的推测目标，回滚 `num_computed_tokens`。
2. **请求终止检查**：检查 Stop 词、EOS、以及最大长度限制。
3. **生命周期结束**：如果请求完成，释放其关联的所有 `KVCacheManager` 和 `EncoderCacheManager` 资源。

---

## 5. 关键逻辑补充

### 5.1 抢占的精准语义 (Preemption)

系统过载时的避险手段就是“抢占”。在最新的 v1 实现中，发生抢占引发的是一系列深度清理，而不仅是简单暂停：

```python
def _preempt_request(self, request, timestamp):
    self.kv_cache_manager.free(request)        # 释放物理缓存槽
    self.encoder_cache_manager.free(request)
    self._inflight_prefills.discard(request)   # 从飞行队列清理
    request.status = RequestStatus.PREEMPTED
    request.num_computed_tokens = 0            # [关键] 进度归零！
    request.spec_token_ids = []
    self.waiting.prepend_request(request)
```

**深入细节**：
被抢占意味着该请求不仅放弃物理显存块，还会被直接令 `num_computed_tokens = 0`。也就是说，当它被塞回 `waiting` 队列、下一次重新调入时，逻辑上会按“从头重新调度”来处理。这样做最大程度上简化了状态机。

这里还需要澄清一个关于 Prefix Caching（前缀树命中机制）的细节：重处理时，被抢占后的请求是否能极快重新进入 prefill 阶段，并非无条件保证。它取决于该请求后续再次被调度时，其所需的前缀缓存是否仍然命中、相关的 KV block 是否还未被驱逐或正可复用。当命中前缀树索引时，确实可以大幅减少重新计算的开销；但若未命中（例如缓存块已被其它请求复写），则仍需做一遍完整的 prefill 计算。

### 5.2 异步请求资源占位 (Inflight Prefill)

为了避免因并发接收大量请求导致的资源饿死或频繁换入换出，调度器设计了保护机制：

```python
# 确保在调度前为正在飞行的请求预留空间
reserved_blocks = self._inflight_prefill_reserved_blocks()
new_blocks = self.kv_cache_manager.allocate_slots(..., reserved_blocks=reserved_blocks)
```

---

## 6. 一次完整的调度示例

**系统状态**：
- `token_budget` 剩余 16。
- `running` 队列：包含了 `Req 1` 和 `Req 2`。
- `waiting` 队列：包含了 `Req 3`。

**调度步序列**：
1. **运行队列处理**：
   - 调度器分配 `Req 1`（需要 8 个 Token），`token_budget` 降为 8。
   - 调度器分配 `Req 2`（需要 10 个 Token），预算不足且 KV 满了，触发由于资源不足造成的抢占（Preemption）。`Req 2` 被退回至等待队列。
2. **等待队列处理**：
   - 因为发生了抢占，本轮直接放弃扫描 `waiting` 队列，确保资源不再继续竞争恶化。
3. **输出闭环**：
   - 将涵盖了 `Req 1` 参数的 `SchedulerOutput` 交付给 Engine 进行并行计算。
   - 更新 `Req 1` 的虚拟进度变量 `num_computed_tokens`。
   - `model_executor` 完成计算返回后，`update_from_output` 检查是否触发 EOS 终止符。如果触发，释放资源并返回，否则进入下一步循环。

---

## 7. 总结

在 vLLM 的演进中，调度系统已经从基于流水线硬拆分（Prefill/Decode）的模式，演化为一种更通用的**计算目标追赶框架**。

借助清晰的 `RequestStatus` 状态机与 `num_computed_tokens` 步进器，调度器优雅地融合了 Chunked Prefill、Speculative Decoding 和 异步上下文 IO；并在 FCFS 和 PRIORITY 两种隔离策略中，利用统一的 KV Cache Pool 完成资源的竞争与协调。

---

## 8. 状态机推演与源码对读建议

### 8.1 请求状态生命周期推演

理解状态机的边与转移条件是理解系统的捷径：

```text
NEW 请求创建
   ↓
   | (调度接维)
   ↓
WAITING (等待调度)
   |
   |----→ (依赖语法树加载) WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
   |----→ (依赖多节点拉取) WAITING_FOR_REMOTE_KVS
   |
   | (资源分配成功)
   ↓
RUNNING (执行态)
   |
   |----→ (资源冲突引发抢占，退去物理缓存) PREEMPTED -> WAITING
   |----→ (执行中，预算耗尽本轮退出) RUNNING
   |
   | (模型返回并命中终止条件)
   ↓
FINISHED_* (终态结束)
```

### 8.2 核心代码追溯指南

想要彻底搞懂这部分，可以按以下顺序逐步追读源码：

1. **宏观控制流**：阅读 `d:\Projects\aieng\vllm\vllm\v1\engine\core.py` 中的 `step` 方法，体会 `schedule() -> execute_model() -> update_from_output()` 是怎么运转的。
2. **计划与打包**：阅读 `d:\Projects\aieng\vllm\vllm\v1\core\sched\scheduler.py` 中的 `schedule` 主逻辑，注意看它如何处理 `token_budget` 和 `req_to_new_blocks`。
3. **结果收敛与补偿**：阅读 `update_from_output`，探究当发生了误判或到达生成末尾时，资源回收是如何被触发的。
4. **底层物理管理**：查阅 `KVCacheManager.allocate_slots` 了解虚拟 Token 索引如何兑换成真实的显存块。
