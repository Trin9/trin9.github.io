---
title: vLLM V1 源码解析：Scheduler 调度原理与执行闭环
date: 2026-12-10
description: 以一次调度迭代为主线，拆解 Token Budget、请求队列、KV Cache 分配、抢占与结果回写。
tags:
  - vllm
  - source-code
  - scheduler
sourceId: a85d7825621689a7920cfd65ec2187228d88cc92a3517966337ca84dba4ff10d
---

Scheduler（调度器）是 vLLM V1 推理引擎的核心控制组件。它不直接执行模型计算，而是决定每一轮推理应该处理哪些请求、每个请求需要计算多少 Token，以及为这些计算分配哪些 KV Cache 资源。

本文沿着一次调度迭代展开，重点理解统一的 Token 进度追赶模型、请求队列、资源分配、抢占与结果回写机制。

> 版本说明：本文依据原笔记中的 V1 源码结构整理，未绑定具体 Commit。`skipped_waiting`、Inflight Prefill、动态投机解码及专家路由快照等属于版本或配置相关实现。下文的代码片段保留关键语义，标注为伪代码的部分不应视为可直接运行的源码。

主要源码路径：

| 文件 | 阅读重点 |
|---|---|
| `vllm/v1/engine/core.py` | 调度、执行和结果回写的整体闭环 |
| `vllm/v1/core/sched/scheduler.py` | 调度主逻辑、抢占、状态更新 |
| `vllm/v1/core/sched/output.py` | `SchedulerOutput` 的结构 |
| `vllm/v1/core/sched/request_queue.py` | 请求队列与调度策略 |
| `vllm/v1/request.py` | `Request`、`RequestStatus`、优先级比较 |

## 1. Scheduler 在推理引擎中的位置

一次典型的 EngineCore 执行迭代可以分成三个阶段：

1. `schedule()`：根据请求进度、Token Budget 和 KV Cache 资源制定计算计划。
2. `execute_model()`：Executor 将调度结果交给 Worker / ModelRunner 执行。
3. `update_from_output()`：根据实际模型输出修正请求进度、检查结束条件、回收资源并组织输出。

```python
# core.py 中的核心逻辑（简化）
scheduler_output = self.scheduler.schedule()
future = self.model_executor.execute_model(
    scheduler_output, non_block=True
)
model_output = future.result()
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

<figure><img src="../../../media/vllm/source-code/03-scheduler/6c12cd902c71d79122e2.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

这里最重要的区别是：**Scheduler 负责计划与资源管理，Executor 负责执行，模型输出则驱动下一轮调度决策。** 三者构成了一个持续运行的反馈闭环。

## 2. 核心原理：统一的 Token 进度追赶模型

### 2.1 为什么不再按 Prefill 和 Decode 划分调度逻辑？

从模型计算角度，Prefill（预填充）和 Decode（解码）仍有不同特征。但 V1 Scheduler 不必为二者建立完全独立的调度阶段，而是将请求抽象成一个不断变化的计算目标。

源码注释直接说明了这一设计：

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

两个核心指标：

| 字段 | 含义 |
|---|---|
| `num_computed_tokens` | 调度侧记录的已计算或已计划计算的 Token 进度 |
| `num_tokens_with_spec` | 当前需要追赶的目标长度，包含 Prompt、已生成输出及投机 Token |

两者的差值给出需要追赶的 Token 数量：

```text
待追赶 Token 数 = num_tokens_with_spec - num_computed_tokens
```

实际调度数量还需要考虑输出占位、剩余 Token Budget、最大模型长度、长 Prefill 限制、缓存资源等约束，不能简单等同于这个差值。

<figure><img src="../../../media/vllm/source-code/03-scheduler/eefa4eb404dcb3f3fbbc.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

### 2.2 同一个模型如何覆盖不同计算模式？

| 场景 | 目标与进度的关系 | 调度行为 |
|---|---|---|
| Prefill | 初始目标通常为 Prompt 长度 | 一次或分多轮计算 Prompt |
| Chunked Prefill | 目标不变，但本轮预算不足以全部追平 | 按预算分块计算 |
| 普通 Decode | 新采样的 Token 使计算目标继续增长 | 稳态下常表现为每轮追赶一个 Token |
| Speculative Decoding | 草稿 Token 使目标一次增长多个位置 | 在资源允许时批量验证，按接受结果修正进度 |
| Prefix Caching | 已缓存前缀可减少实际需要计算的范围 | 跳过可复用的计算结果 |

例如，一个长度为 100 Token 的 Prompt，如果第一轮只能分配 40 Token，第二轮可继续计算剩余的 60 Token。进入普通 Decode 后，采样出的新 Token 会成为下一轮需要处理的输入。投机解码中，如果已有一个待计算位置，再附加 K 个草稿 Token，那么待计算量可以达到 K+1；具体数量取决于该轮的进度和实现约束。

<figure><img src="../../../media/vllm/source-code/03-scheduler/7c30b8f3116447f56b40.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

图中数字是简化示例：完成 Prompt 计算后，新生成的 Token 推动下一轮计算目标增长。**追平当前目标并不表示请求已经结束**，因为生成过程还可能产生新的目标。

## 3. 调度器内部结构与核心数据对象

<figure><img src="../../../media/vllm/source-code/03-scheduler/047de90350e227a2a555.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

Scheduler 内部涉及三类主要对象：

| 类别 | 对象 | 职责 |
|---|---|---|
| 调度对象 | `Request` | 记录请求元数据、进度与状态 |
| 资源约束 | Token Budget、Running slots、KV Blocks、Encoder Cache | 限制本轮可以执行的任务 |
| 调度输出 | `SchedulerOutput` | 将计算计划传递给模型执行层 |

`SchedulerOutput` 中值得关注的字段包括 `num_scheduled_tokens`（每个请求本轮获批的 Token 数）、`scheduled_new_reqs` / `scheduled_cached_reqs`（供 Worker 更新请求数据），以及 `preempted_req_ids` / `finished_req_ids` 等状态信号（以对应版本字段为准）。

初始化阶段会创建请求队列，并确定调度策略与资源管理机制：

```python
self.waiting = create_request_queue(self.policy)
self.skipped_waiting = create_request_queue(self.policy)
self.running: list[Request] = []
self._inflight_prefills: set[Request] = set()
```

其中，`policy` 控制 FCFS 或 PRIORITY 的队列选择；`_inflight_prefills` 用于追踪原笔记版本中需要保留资源的在途 Prefill；`dynamic_sd_lookup` 则与动态投机解码长度 K 的选择有关。这些功能是否启用取决于版本和运行配置。

## 4. 请求状态与队列管理

### 4.1 为什么需要多个队列？

并非所有尚未运行的请求都能立即尝试分配计算资源。有的请求还在等待远端 KV Cache，有的需要等待结构化输出约束准备完成。将这些请求区分开，有助于调度器处理不同的就绪条件。

| 队列 | 管理对象 | 典型状态 |
|---|---|---|
| `waiting` | 可尝试调度的新请求或抢占后请求 | `WAITING`、`PREEMPTED` |
| `skipped_waiting` | 暂时受外部依赖阻塞的请求 | `WAITING_FOR_REMOTE_KVS`、`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`、`WAITING_FOR_STREAMING_REQ` 等 |
| `running` | 已纳入执行集合、等待持续推进的请求 | `RUNNING` |

<figure><img src="../../../media/vllm/source-code/03-scheduler/5931a2327b3a6ebb4801.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

图中队列迁移表示逻辑状态变化，不要求每个就绪请求都必须先物理移入 `waiting` 才能被调度。实际队列操作应以 `schedule()` 及其辅助函数为准。

### 4.2 FCFS 与 PRIORITY 如何选择等待队列？

原笔记中的 `_select_waiting_queue_for_scheduling()` 逻辑如下（保留主要分支）：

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

- FCFS（First Come, First Served）：优先尝试 `skipped_waiting`，有利于此前已被跳过的请求恢复调度。该顺序并不代表这些请求已经满足全部依赖，也不保证严格按照全局到达时间执行。
- PRIORITY：当两个队列均非空时，比较队首请求。原笔记所对应的 `Request.__lt__()` 依次比较 `priority`、`arrival_time`、`request_id`。
- 最后的返回语句是空队列兜底：选择尚有请求的队列，若均为空则返回 `None`。

<figure><img src="../../../media/vllm/source-code/03-scheduler/9657ea2aadd60336e844.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

### 4.3 阻塞请求如何重新获得调度资格？

调度过程中会通过 `_try_promote_blocked_waiting_request()` 检查相关依赖。比如远端 KV Cache 是否接收完成、结构化输出 Grammar 是否准备就绪。

```python
# 远端 KV 接收完成后的状态恢复（简化）
if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
    if request.request_id not in self.finished_recving_kv_req_ids:
        return False

    self._update_waiting_for_remote_kv(request)
    request.status = (
        RequestStatus.PREEMPTED
        if request.num_preemptions
        else RequestStatus.WAITING
    )
    return True
```

外部依赖满足，只意味着请求可以重新参与资源竞争，并不意味着它必然在这一轮获得 Token Budget 或 KV Blocks。

## 5. `schedule()` 的核心执行流程

一次调度的主要过程可以概括为：初始化预算、优先处理运行中请求、接纳等待请求、打包执行计划并乐观更新进度。

<figure><img src="../../../media/vllm/source-code/03-scheduler/054dd9c3c32ea5d0e749.svg" alt="PlantUML 图 7" loading="lazy"><figcaption>PlantUML 图 7</figcaption></figure>

该图展示主干逻辑；具体版本还可能存在零 Token 分配、编码器预算、异步载入、输出占位等分支。

### 5.1 第一步：处理 Running Requests

对于已经运行的请求，首先计算本轮还需要处理多少 Token，再根据剩余预算、最大模型长度、长 Prefill 限制等条件裁剪，最后调用 `KVCacheManager.allocate_slots()` 获取所需 Block。

```python
# 主干示意，非源码逐行复制
while req_index < len(self.running) and token_budget > 0:
    request = self.running[req_index]
    gap = request.num_tokens_with_spec - request.num_computed_tokens
    num_new_tokens = ...  # 综合 gap、预算和长度等约束
    new_blocks = self.kv_cache_manager.allocate_slots(...)
    # 分配失败时进入抢占及重试逻辑
    # 成功时记录计划，并扣减实际获批的 token_budget
```

需要注意，Token Budget 限制的是本轮计算量，而不是请求总长度。一个需要 10 Token 的请求，即使本轮只剩 8 Token 预算，也可能获得 8 Token 的部分计算额度。**预算不足与 KV Block 分配失败是不同的约束，前者不自动意味着抢占。**

### 5.2 KV Block 不够时：抢占与重试

如果运行中请求无法获得继续执行所需的 Block，调度器可能选择一个请求进行抢占，以释放缓存资源，再尝试分配。

```python
# 原笔记中的抢占重试逻辑（简化）
while True:
    new_blocks = self.kv_cache_manager.allocate_slots(...)
    if new_blocks is not None:
        break

    preempted_req = self._get_req_to_preempt()
    self._preempt_request(preempted_req, scheduled_timestamp)

    if preempted_req == request:
        break
```

抢占对象由调度策略和当前状态决定；如果当前请求本身被抢占，就不再继续为该请求申请本轮资源。

<figure><img src="../../../media/vllm/source-code/03-scheduler/9ce0b8fb599ea02737dc.svg" alt="PlantUML 图 8" loading="lazy"><figcaption>PlantUML 图 8</figcaption></figure>

### 5.3 第二步：处理 Waiting Requests

运行队列处理结束后，在未发生抢占且资源允许的情况下，调度器尝试接纳新请求或恢复被阻塞的请求。

主要过程是：选择等待队列、检查外部依赖、查询 Prefix Cache 命中、计算实际需要处理的 Token 数、申请缓存资源，最后将成功获批的请求纳入 `running`。

```python
# waiting 接纳流程（示意伪代码）
request = request_queue.peek_request()
# 检查依赖是否就绪
# 获取可复用前缀及已计算进度
num_new_tokens = ...
new_blocks = self.kv_cache_manager.allocate_slots(...)
if new_blocks is None:
    # 按对应分支处理无法接纳的请求
    ...
else:
    request_queue.pop_request()
    self.running.append(request)
    # 更新状态及 Token Budget
```

与 Running Requests 相比，Waiting Requests 还需要处理初次接纳、Prefix Cache 命中和外部依赖等条件。其资源分配机制详见 <a href="https://trin9.github.io/vllm/source-code/04-blockmanager/">KV Cache 与 Block 管理</a>。

## 6. 乐观前推与模型结果回写

### 6.1 `_update_after_schedule()`：先记录计划中的进度

调度器完成 `SchedulerOutput` 后，会将本轮已经获批的 Token 数计入请求进度，即使模型尚未真正执行完成。

```python
for req_id, n in scheduler_output.num_scheduled_tokens.items():
    request = self.requests[req_id]
    request.num_computed_tokens += n
```

这种设计称为乐观前推：下一轮调度能够感知已经安排的工作，避免在流水线或异步执行场景中重复安排同一段计算。此时的进度是调度侧记录，并非所有 Token 都已经被模型实际确认。

原笔记还提到 MoE / Routed Experts 的 Block ID 快照：特定版本可保存本轮相关映射，以便后续输出处理恢复对应的专家路由信息。具体字段及使用条件需要对照本地源码。

### 6.2 `update_from_output()`：以实际结果修正进度

模型执行完成后，Scheduler 需要处理投机解码接受与拒绝、更新输出 Token、检查 EOS 或长度等结束条件，并在请求完成后释放相关 KV Cache、Encoder Cache 资源。文本 Stop 字符串等涉及前端反分词的结束处理，也可能由 `OutputProcessor` 触发中止，不能全部归为 Scheduler 的职责。

<figure><img src="../../../media/vllm/source-code/03-scheduler/34989ab38e948cacf58a.svg" alt="PlantUML 图 9" loading="lazy"><figcaption>PlantUML 图 9</figcaption></figure>

例如，假设当前进度为 100，本轮计划计算 6 个位置，乐观进度为 106。若执行后有 2 个投机位置被拒绝且需要回退，修正后的有效进度为 104。数字仅用于解释补偿机制，实际计数受投机解码实现和输出占位规则影响。

## 7. 抢占（Preemption）与 Inflight Prefill

### 7.1 抢占并非简单暂停

抢占需要释放请求持有的缓存资源，并使请求在后续调度中重新获得执行条件。原笔记的关键清理逻辑如下：

```python
def _preempt_request(self, request, timestamp):
    self.kv_cache_manager.free(request)
    self.encoder_cache_manager.free(request)
    self._inflight_prefills.discard(request)
    request.status = RequestStatus.PREEMPTED
    request.num_computed_tokens = 0
    request.spec_token_ids = []
    self.waiting.prepend_request(request)
```

这里的关键是 `num_computed_tokens = 0`：调度进度重置，但请求已有的 Prompt 和已生成输出并不因此被当成不存在。重新调度时，系统可以尝试通过 Prefix Cache 找回仍然有效的前缀计算结果；若没有命中，则需要重新计算。

<figure><img src="../../../media/vllm/source-code/03-scheduler/9aae29621e64410d271d.svg" alt="PlantUML 图 10" loading="lazy"><figcaption>PlantUML 图 10</figcaption></figure>

### 7.2 Inflight Prefill：为在途请求保留资源

原笔记对应的实现中，部分请求可能正在异步加载远端 KV Cache。为了避免后续资源竞争使这些请求无法继续推进，Scheduler 会计算相应的预留 Block 数，并将其作为分配约束传给 KVCacheManager。

```python
reserved_blocks = self._inflight_prefill_reserved_blocks()
new_blocks = self.kv_cache_manager.allocate_slots(
    ..., reserved_blocks=reserved_blocks
)
```

预留机制的目的不是立即执行所有在途请求，而是在分配新资源时考虑尚未完成的依赖，降低资源耗尽及停滞风险。

## 8. 一次完整的调度示例

假设当前可用 Token Budget 为 16，运行队列中有 Req 1、Req 2，等待队列中有 Req 3。为便于观察抢占行为，再假设调度策略选择 Req 2 作为被抢占对象。

| 请求 | 初始状态 | 待计算 Token |
|---|---|---:|
| Req 1 | RUNNING | 8 |
| Req 2 | RUNNING | 10 |
| Req 3 | WAITING | 未确定 |

第一步，Req 1 成功获得 8 Token 的计算额度以及所需 Block，预算剩余 8。

第二步，Req 2 虽然需要 10 Token，但受剩余预算约束，本轮至多尝试 8 Token。假设此时 KV Block 分配失败，并且 Req 2 被选中抢占，则释放 Req 2 的缓存引用并将其退回等待队列。

第三步，由于本轮发生抢占，按原笔记描述的主干逻辑，不继续接纳 Req 3。最终只向 Worker 下发 Req 1 的计算计划。

<figure><img src="../../../media/vllm/source-code/03-scheduler/e7bc00f4c44f8d14338c.svg" alt="PlantUML 图 11" loading="lazy"><figcaption>PlantUML 图 11</figcaption></figure>

模型执行结束后，`update_from_output()` 更新 Req 1 的实际进度，如果满足结束条件则释放资源；否则在下一轮继续调度。Req 2 和 Req 3 则等待后续的接纳机会。

这个例子需要区分两件事：Token Budget 决定计算上限，KV Blocks 决定缓存资源能否支持该计算。它们是独立但相互关联的限制条件。

## 9. 源码阅读建议与总结

建议沿着下面四条路径阅读：

| 阅读顺序 | 入口 | 重点问题 |
|---|---|---|
| 1 | `EngineCore.step()` | schedule、execute_model、update_from_output 如何形成闭环？ |
| 2 | `Scheduler.schedule()` | 如何选择队列、计算 Token Budget、记录 `req_to_new_blocks`？ |
| 3 | `_update_after_schedule()` / `update_from_output()` | 为什么乐观前推？如何修正进度并回收资源？ |
| 4 | `KVCacheManager.allocate_slots()` | Token 计算需求如何转化为可使用的 Block ID？ |

理解 V1 Scheduler 的关键，不是将 Prefill、Decode、投机解码视作互不相关的三套调度算法，而是用统一的进度模型理解它们：**请求提出不断变化的计算目标，Scheduler 在预算和缓存约束下逐轮追赶，模型执行结果再推动或修正下一轮计划。**

相关笔记：<a href="https://trin9.github.io/vllm/source-code/01-architecture/">整体架构与阅读路线</a> · <a href="https://trin9.github.io/vllm/source-code/02-dataflow/">请求处理与数据流转</a> · <a href="https://trin9.github.io/vllm/source-code/04-blockmanager/">KV Cache 与 Block 管理</a>。
