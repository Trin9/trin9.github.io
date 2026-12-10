---
title: vLLM V1 源码解析：请求处理与数据流转机制
date: 2026-12-10
description: 沿着离线和在线推理调用链，梳理从请求输入、预处理到调度、执行和输出的完整数据流。
tags:
  - vllm
  - source-code
  - dataflow
sourceId: 77a4e48a9d9a161a07e5546c4a861d563838a05e1278831aac539a1e7c66f72b
---

## 1. 概述

本文围绕 vLLM V1 的请求处理流程展开，从离线推理入口 `LLM.generate()` 出发，梳理一个推理请求从输入、预处理、调度、模型执行，到最终生成结果的完整过程，并进一步分析在线推理场景下的异步请求处理机制。

阅读过程中，重点关注以下几个问题：

- 一个用户请求是如何进入 vLLM 推理引擎的？
- `LLMEngine`、`EngineCore`、`Scheduler` 等核心组件分别承担什么职责？
- `InprocClient`、`SyncMPClient` 和 `AsyncMPClient` 有什么区别？
- 请求状态如何维护？模型输出如何转换为用户可读的文本？
- 离线推理与在线流式推理在数据流转机制上有什么不同？

> 本文基于原始笔记所对应的 vLLM V1 源码调用路径进行分析。由于未指定具体版本或 Commit，函数名称、源码位置及调用关系可能随版本演进发生变化。图示用于说明职责边界、核心调用关系及数据流向，省略部分实现细节；并非对某一版本源码的逐行验证。图示使用 PlantUML 源码，可在支持 PlantUML 的 Markdown 编辑器中渲染。

## 2. 整体架构

从请求处理的角度来看，vLLM V1 可以划分为两个主要部分：

- **Frontend（前端引擎）**：负责接收请求、处理输入、维护前端请求状态，以及组织用户可见的输出。
- **EngineCore（核心引擎）**：负责请求调度、计算资源管理、模型执行，以及模型执行结果的更新与返回。

两者通过 `EngineCoreClient` 建立连接。根据运行模式的不同，Frontend 与 EngineCore 可以位于同一个进程中，也可以运行在不同的进程中。

<figure><img src="../../../media/vllm/source-code/02-dataflow/b8803889139d0b131701.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

vLLM 并不是简单地接收一个 Prompt，然后直接调用模型的 `forward()` 方法。它在模型计算之外构建了一套完整的请求管理、动态调度、缓存管理和输出处理机制。

| 核心组件 | 主要解决的问题 |
|---|---|
| Frontend | 如何接收请求，以及如何将结果交付给用户 |
| Scheduler | 哪些请求应该在当前迭代中执行，以及如何分配计算资源 |
| ModelExecutor | 如何真正执行模型计算 |

理解这些边界，有助于后续阅读源码时快速判断某段逻辑属于请求管理、调度决策，还是实际的模型计算。

## 3. 离线推理入口：LLM

### 3.1 LLM 类的定位

源码位置：`vllm/entrypoints/llm.py`。

`LLM` 是 vLLM 面向离线推理场景提供的入口类，封装了模型推理所需的主要组件，包括 Tokenizer、语言模型，以及用于保存模型中间状态的 KV Cache。

源码中的类注释如下：

```python
"""An LLM for generating texts from given prompts and sampling parameters.

This class includes a tokenizer, a language model (possibly distributed
across multiple GPUs), and GPU memory space allocated for intermediate
states (aka KV cache). Given a batch of prompts and sampling parameters,
this class generates texts from the model, using an intelligent batching
mechanism and efficient memory management.
"""
```

典型用法：

```python
from vllm import LLM, SamplingParams

llm = LLM(model="your-model-path")
sampling_params = SamplingParams(temperature=0.8, max_tokens=128)
outputs = llm.generate(
    prompts=["Explain what KV Cache is.", "What is continuous batching?"],
    sampling_params=sampling_params,
)
```

对于调用方而言，只需要传入 `prompts` 和 `sampling_params`，即可获得模型生成的结果。内部则由推理引擎完成批量请求管理、模型调度和显存管理。

### 3.2 generate() 的整体执行流程

`generate()` 内部通过 `_run_completion()` 组织两个阶段：请求提交和引擎执行。

<figure><img src="../../../media/vllm/source-code/02-dataflow/33f9674f8206cfc962f6.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

`_add_completion_requests()` 负责将请求提交给引擎，而 `_run_engine()` 负责持续获取和处理引擎输出。**提交请求并不意味着该请求会立即被模型执行**，具体在哪一次迭代中执行，由 Scheduler 根据当前请求状态和可用资源决定。

### 3.3 核心源码调用链

```text
LLM.generate()
└── _run_completion()
    ├── _add_completion_requests()
    │   └── _render_and_add_requests()
    │       └── _add_request()
    │           └── LLMEngine.add_request()
    │               ├── InputProcessor.process_inputs()
    │               │   ├── _process_encoder_decoder_prompt()
    │               │   └── _process_decoder_only_prompt()
    │               ├── OutputProcessor.add_request()
    │               └── EngineCoreClient.add_request()
    │                   ├── InprocClient.add_request()
    │                   │   └── EngineCore.add_request()
    │                   │       └── Scheduler.add_request()
    │                   └── SyncMPClient.add_request()
    │                       └── _send_input()
    │                           └── add_pending_message()
    │                               └── pending_messages.appendleft()
    └── _run_engine()
        ├── LLMEngine.step()
        │   ├── EngineCoreClient.get_output()
        │   │   ├── InprocClient.get_output()
        │   │   │   └── EngineCore.step_fn() (step / step_with_batch_queue)
        │   │   │       ├── Scheduler.schedule()
        │   │   │       ├── ModelExecutor.execute_model()
        │   │   │       └── Scheduler.update_from_output()
        │   │   └── SyncMPClient.get_output()
        │   │       └── outputs_queue.get()
        │   └── OutputProcessor.process_outputs()
        └── sorted(outputs, key=lambda x: int(x.request_id))
```

`InprocClient` 和 `SyncMPClient` 是两种不同的 EngineCore 通信实现。前者通过同进程函数调用直接推进 EngineCore，后者通过跨进程通信提交请求，并从输出队列中获取结果。

| 方法或组件 | 源码位置 |
|---|---|
| `LLM.generate()` | `vllm/entrypoints/llm.py` |
| `LLMEngine.add_request()` / `step()` | `vllm/v1/engine/llm_engine.py` |
| `EngineCore.step()` | `vllm/v1/engine/core.py` |
| `Scheduler.schedule()` | `vllm/v1/core/sched/scheduler.py` |

## 4. 核心组件及其职责边界

阅读源码时，除了关注函数之间的调用关系，更重要的是理解每个组件为什么存在，以及它负责解决什么问题。

### 4.1 LLM：用户接口层

源码文件：`llm.py`。

`LLM` 接收 Prompts 和采样参数，组织并提交批量推理请求，驱动 `_run_engine()` 循环，收集完成的结果并按请求顺序返回。它不直接负责模型计算，也不决定哪些请求被调度执行。

### 4.2 LLMEngine：引擎编排层

源码文件：`llm_engine.py`。

| 方法 | 职责 |
|---|---|
| `add_request()` | 处理输入、登记前端请求状态，并向 EngineCore 提交请求 |
| `step()` | 获取 EngineCore 的执行结果，处理输出并推进前端请求生命周期 |

`LLMEngine` 是编排者，协调 `InputProcessor`、`OutputProcessor` 和 `EngineCoreClient` 完成推理过程。

### 4.3 InputProcessor：输入处理层

源码文件：`input_processor.py`。

用户输入可以具有多种形式，例如 Decoder-only、Encoder-decoder 和多模态输入。`InputProcessor` 将它们转换为统一的内部请求对象 `EngineCoreRequest`，使 EngineCore 无须直接面对各种输入形态。

<figure><img src="../../../media/vllm/source-code/02-dataflow/44e350cda3a198e2dc48.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

### 4.4 OutputProcessor：输出处理与状态管理层

源码文件：`output_processor.py`。

| 方法 | 主要职责 |
|---|---|
| `add_request()` | 创建 `RequestState`，登记请求状态及内外部请求 ID 的关联关系 |
| `process_outputs()` | 更新请求状态、反分词、组织文本、判断结束状态并生成 `RequestOutput` |

**为什么提交请求之前需要调用 `OutputProcessor.add_request()`？**

模型生成通常跨越多次迭代。EngineCore 每次返回的可能只是某个请求的一部分生成结果。Frontend 必须提前建立状态对象，才能将后续 Token 关联到正确的请求，并延续此前的生成状态。`OutputProcessor` 不执行模型计算。

### 4.5 EngineCoreClient：Core 通信层

源码文件：`core_client.py`。

`EngineCoreClient` 屏蔽不同运行模式下的通信细节，主要实现包括 `InprocClient`（同进程同步调用）、`SyncMPClient`（跨进程同步获取结果）和 `AsyncMPClient`（跨进程异步获取结果）。它们的共同职责是向 EngineCore 传递请求，并将执行结果带回 Frontend。

### 4.6 EngineCore：核心引擎层

源码文件：`core.py`。

一次典型的 EngineCore 执行迭代包括三个逻辑步骤：

```python
# 简化伪代码，不是完整源码
scheduler_output = scheduler.schedule()
model_output = model_executor.execute_model(scheduler_output)
engine_outputs = scheduler.update_from_output(scheduler_output, model_output)
```

三个步骤分别对应调度决策、模型执行、状态更新。实际源码还可能包含异步执行、批次队列等控制逻辑。

### 4.7 Scheduler：调度层

源码文件：`vllm/v1/core/sched/scheduler.py`。

Scheduler 管理 `waiting`、`running` 等请求队列，根据当前资源选择可执行请求，分配 Token Budget、协调 KV Cache 资源需求，并根据执行结果更新核心请求状态。它负责调度决策，而不是实际的模型前向计算。

### 4.8 ModelExecutor / Worker / ModelRunner：模型执行层

| 组件 | 职责 |
|---|---|
| `ModelExecutor` | 组织模型执行，协调底层 Worker |
| `Worker` | 承担对应设备上的模型执行任务 |
| `ModelRunner` | 组织模型输入并执行具体模型计算 |

执行层根据调度结果完成模型前向计算及相关的 Token 生成或 Pooling 等操作，再将结果交回核心引擎。

### 4.9 核心组件职责总结

<figure><img src="../../../media/vllm/source-code/02-dataflow/fa6a11e70cebf6d2dc12.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

| 层次 | 核心组件 | 职责关键词 |
|---|---|---|
| 用户接口层 | `LLM` / `AsyncLLM` | 请求入口、结果返回 |
| 引擎编排层 | `LLMEngine` 等 | 请求组织、流程协调 |
| 输入处理层 | `InputProcessor` | 输入标准化 |
| 输出处理层 | `OutputProcessor` | 状态维护、结果转换 |
| 通信层 | `EngineCoreClient` | 请求与结果传输 |
| 核心引擎层 | `EngineCore` | 推理执行循环 |
| 调度层 | `Scheduler` | 请求选择、资源分配 |
| 模型执行层 | `ModelExecutor` / `Worker` / `ModelRunner` | 模型计算 |

## 5. EngineCoreClient：三种通信模式

理解这一层的关键，在于区分两个问题：**进程拓扑**（Frontend 与 EngineCore 是否在同一进程）以及**等待方式**（同步阻塞还是异步协程等待）。

### 5.1 三种 Client 的进程拓扑

<figure><img src="../../../media/vllm/source-code/02-dataflow/2e95c6155aa286f7ce55.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

`InprocClient` 与另外两种实现的主要区别在于是否存在跨进程通信。`SyncMPClient` 与 `AsyncMPClient` 都使用独立的 EngineCore 进程，主要区别在于 Frontend 侧的并发模型和输出等待方式。

### 5.2 InprocClient：同进程同步调用

当 LLMEngine 提交请求时，可以直接调用 `EngineCore.add_request()`；当需要获取输出时，则直接推进 EngineCore 的执行逻辑。

<figure><img src="../../../media/vllm/source-code/02-dataflow/ccc14e20f410749fb9c4.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

这一模式不需要 Frontend 与 EngineCore 之间的 IPC，调用关系直观，便于开发调试。同进程同步调用并不意味着整个系统没有并发或并行计算，底层模型执行仍可能具有独立的并行机制。

### 5.3 SyncMPClient：多进程同步模式

EngineCore 运行在独立进程中。Frontend 通过 ZMQ 等 IPC 机制发送请求，并通过后台 I/O 线程接收结果。结果放入线程安全的 `outputs_queue`，调用方使用同步的 `get()` 获取。

<figure><img src="../../../media/vllm/source-code/02-dataflow/ece5ab1aa9d7ea1fa973.svg" alt="PlantUML 图 7" loading="lazy"><figcaption>PlantUML 图 7</figcaption></figure>

`SyncMPClient.get_output()` 不直接驱动 EngineCore 的计算逻辑。当调用线程阻塞时，EngineCore 仍然可以独立执行推理任务。

#### Multi-Process 的含义

Multi-Process 指的是 **EngineCore 与 Frontend 位于不同的进程中**，而不是 Client 自身由多个进程组成。Frontend 可以使用后台线程承担输出接收、进程监控等工作，这些线程并不是为了进行模型前向计算。

<figure><img src="../../../media/vllm/source-code/02-dataflow/b342957dbe591a3d9826.svg" alt="PlantUML 图 8" loading="lazy"><figcaption>PlantUML 图 8</figcaption></figure>

### 5.4 AsyncMPClient：多进程异步模式

`AsyncMPClient` 同样使用独立的 EngineCore 进程，但 Frontend 侧使用 `asyncio` 协程和异步队列处理通信与结果。

```python
outputs = await outputs_queue.get()
```

队列为空时，当前协程可以挂起，事件循环继续处理其他可运行的任务，例如接收新 HTTP 请求、处理已有输出或发送流式响应。

<figure><img src="../../../media/vllm/source-code/02-dataflow/e9598073a42f52d24e7d.svg" alt="PlantUML 图 9" loading="lazy"><figcaption>PlantUML 图 9</figcaption></figure>

异步机制主要改善 Frontend 的 I/O 并发能力，而不是直接加速 GPU 前向计算。模型吞吐量仍取决于调度、批处理、执行能力及硬件资源等因素。

### 5.5 三种 Client 详细对比

| 维度 | InprocClient | SyncMPClient | AsyncMPClient |
|---|---|---|---|
| 进程拓扑 | EngineCore 同进程 | EngineCore 独立进程 | EngineCore 独立进程 |
| 典型场景 | 开发、调试、同进程推理 | 离线批量推理 | 在线 API、并发服务 |
| IPC | 无 | ZMQ | ZMQ |
| Frontend 并发模型 | 同步直调 | 同步调用 + 后台线程 | asyncio 协程 |
| 输出缓冲 | 直接返回 | `queue.Queue` | `asyncio.Queue` |
| 获取输出 | 函数返回 | `outputs_queue.get()` | `await outputs_queue.get()` |
| 等待行为 | 调用线程同步等待 | 队列为空时阻塞线程 | 队列为空时挂起协程 |
| Core 驱动方式 | Frontend 直接推进 | 独立进程执行循环 | 独立进程执行循环 |
| 后台 I/O | 不需要跨进程接收机制 | 后台线程 | 异步任务 |
| 状态管理 | 取决于线程使用情况 | 注意跨线程共享可变状态 | 注意跨 `await` 的一致性 |
| 优势 | 直观、调试友好 | 进程隔离、同步接口 | 高并发 I/O、流式友好 |
| 代价 | Frontend 与 Core 耦合较紧 | IPC 与线程管理开销 | 异步生命周期管理更复杂 |

后台线程或任务的具体数量属于版本相关的实现细节，不宜作为固定属性。

### 5.6 同步阻塞与异步等待的本质区别

```python
# 同步阻塞
outputs = outputs_queue.get()

# 异步等待
outputs = await outputs_queue.get()
```

<figure><img src="../../../media/vllm/source-code/02-dataflow/3bfcc01c3d090095bbf5.svg" alt="PlantUML 图 10" loading="lazy"><figcaption>PlantUML 图 10</figcaption></figure>

时间刻度仅用于说明执行关系，不代表真实耗时。同步等待会占用当前调用线程，而异步等待的协程可以暂时挂起，使事件循环继续处理其他任务。

## 6. 请求处理过程中的核心数据对象

理解组件之间的调用关系后，接下来需要关注在这些组件之间流转的究竟是什么数据。四个关键对象分别对应请求输入、前端状态、引擎输出和用户输出。

### 6.1 核心数据流转关系

<figure><img src="../../../media/vllm/source-code/02-dataflow/d7da6e627f01ca9c8313.svg" alt="PlantUML 图 11" loading="lazy"><figcaption>PlantUML 图 11</figcaption></figure>

图中包含两条相互关联的路径：核心执行路径（`EngineCoreRequest` → `EngineCore` → `EngineCoreOutputs`）与前端状态路径（`RequestState` 的创建、查询、更新和清理）。两条路径在 `OutputProcessor.process_outputs()` 汇合。

### 6.2 核心数据对象对比

| 数据对象 | 生产者 | 消费者 | 主要作用 |
|---|---|---|---|
| `EngineCoreRequest` | `InputProcessor` | `EngineCore`、`OutputProcessor` | 统一后的内部请求载体 |
| `RequestState` | `OutputProcessor.add_request()` | `OutputProcessor.process_outputs()` | 维护请求的前端生成状态 |
| `EngineCoreOutputs` | `EngineCore` | `LLMEngine`、`AsyncLLM`、`OutputProcessor` | 承载核心引擎的执行结果 |
| `RequestOutput` | `OutputProcessor.process_outputs()` | `LLM.generate()`、在线服务调用方 | 用户可见的生成结果 |

### 6.3 EngineCoreRequest：内部请求对象

`EngineCoreRequest` 是用户输入经过标准化后形成的内部请求载体，组织输入信息、请求标识及生成参数，使 EngineCore 能够基于统一的数据结构处理请求。它描述的是请求需要执行什么，而非已经生成多少内容。

### 6.4 RequestState：前端请求状态

`RequestState` 记录活跃请求在 Frontend 侧的状态，涉及请求 ID、增量反分词状态、生成 Token、文本组织、Logprobs 及统计信息等。生成通常跨越多次推理迭代，因此这些状态必须能够跨迭代保存，其主要消费者是 `OutputProcessor`。

### 6.5 EngineCoreOutputs：核心引擎执行输出

`EngineCoreOutputs` 是 EngineCore 返回给 Frontend 的内部输出集合，可能包含多个请求的新生成 Token、完成状态及相关信息。对于文本生成任务，这些数据仍需经过反分词和文本组织，才能成为用户可读的输出。

### 6.6 RequestOutput：用户可见的输出

对于文本生成任务，`RequestOutput` 可以包含请求标识、Prompt 信息、生成文本、Token IDs、Logprobs、`finish_reason` 和请求是否完成等信息。具体内容取决于请求参数和输出模式。

离线推理通常收集已完成的输出后一次性返回；在线推理则可以随着推理过程推进不断交付输出。

## 7. RequestState：前端请求状态的生命周期

### 7.1 为什么需要 RequestState？

假设某个请求最终生成 `Hello world!`，并且 EngineCore 分三次返回生成结果。为了便于理解，下面使用文本片段表示实际由 Token 等内部数据承载的输出。

<figure><img src="../../../media/vllm/source-code/02-dataflow/9900f024caa339675e8e.svg" alt="PlantUML 图 12" loading="lazy"><figcaption>PlantUML 图 12</figcaption></figure>

Frontend 必须知道每次输出属于哪个请求，以及该请求此前已经生成什么内容，才能正确维护增量反分词状态、组织累计文本并追踪生成过程。这就是 `RequestState` 存在的核心原因。

### 7.2 RequestState 的存储结构

`OutputProcessor` 内部通过 `request_states` 管理活跃请求的状态。从逻辑结构上，可以将其理解为以内部请求 ID 为索引的字典：

```python
# 示意性结构
request_states: dict[str, RequestState]
```

```text
request_states
├── request_id_0
│   └── RequestState
│       ├── detokenizer state
│       ├── generated tokens
│       ├── logprobs state
│       └── generation statistics
├── request_id_1
│   └── RequestState
└── request_id_2
    └── RequestState
```

上述内容是逻辑结构，并非实际成员字段的逐项定义。本文将状态容器称为 RequestState Store，这只是概念名称，并不意味着源码中存在独立的 `RequestStateStore` 类。

### 7.3 RequestState 的完整生命周期

<figure><img src="../../../media/vllm/source-code/02-dataflow/d05b478c053048a2b8e9.svg" alt="PlantUML 图 13" loading="lazy"><figcaption>PlantUML 图 13</figcaption></figure>

- **创建（CREATE）**：在 `LLMEngine.add_request()` 中完成输入标准化后，调用 `output_processor.add_request(...)`，建立前端状态并登记请求 ID 的关联关系。
- **查询（LOOKUP）**：收到 EngineCore 输出时，依据其中的请求 ID 查找 `RequestState`，使不同请求的结果不会混淆。
- **更新（UPDATE）**：执行增量反分词，更新生成 Token、文本状态、Logprobs 和统计信息，判断是否结束，并按输出模式生成 `RequestOutput`。未完成的请求继续保留状态。
- **删除（DELETE）**：请求完成或中止后，移除前端状态及相关关联信息。如果 Frontend 判定请求应结束但 Core 尚未结束，还需通知 Core 中止请求，避免不必要的计算。

`LOOKUP` 和 `UPDATE` 会随着推理迭代反复发生，直至请求结束。

### 7.4 Frontend 与 EngineCore 的状态边界

<figure><img src="../../../media/vllm/source-code/02-dataflow/a2c8816e919b8483092f.svg" alt="PlantUML 图 14" loading="lazy"><figcaption>PlantUML 图 14</figcaption></figure>

| 对比维度 | Frontend 请求状态 | EngineCore 请求状态 |
|---|---|---|
| 主要管理者 | `OutputProcessor` | `EngineCore` / `Scheduler` |
| 核心目标 | 正确组织并返回用户输出 | 正确调度和执行推理请求 |
| 关注内容 | 文本、反分词、Logprobs、输出状态 | Token 进度、调度队列、缓存资源 |
| 更新时机 | Frontend 消费引擎输出时 | 调度与模型执行过程中 |
| 清理时机 | 前端请求完成或中止时 | 核心请求结束并释放相关资源时 |

`RequestState` 不是 Scheduler 内部请求状态的简单副本。Frontend 关注用户输出，EngineCore 关注计算和资源调度。

## 8. EngineCore：调度与模型执行机制

### 8.1 请求如何进入 Scheduler？

完成预处理和前端状态登记后，Frontend 调用 `engine_core.add_request(request)`。这里的 `engine_core` 是 Frontend 持有的 `EngineCoreClient` 接口。

<figure><img src="../../../media/vllm/source-code/02-dataflow/fad0c568ed9afd73dc66.svg" alt="PlantUML 图 15" loading="lazy"><figcaption>PlantUML 图 15</figcaption></figure>

需要区分两个时间点：请求被 Frontend 提交，以及 EngineCore 实际接收请求并将其纳入 Scheduler 的管理范围。在跨进程场景下，两者不一定重合。进入 Scheduler 也不意味着已经开始模型计算。

### 8.2 EngineCore 的核心执行循环

<figure><img src="../../../media/vllm/source-code/02-dataflow/984fc35ae89cd56c9682.svg" alt="PlantUML 图 16" loading="lazy"><figcaption>PlantUML 图 16</figcaption></figure>

上图描述调度、执行、状态更新之间的逻辑依赖，而不是所有模式下严格串行的线程执行过程。实际实现还可能存在异步执行、批次队列及无任务时的等待机制。

### 8.3 Scheduler.schedule()：决定本轮执行什么

Scheduler 根据等待和运行中的请求、Token Budget 及 KV Cache 等资源，生成供 ModelExecutor 使用的调度结果。

<figure><img src="../../../media/vllm/source-code/02-dataflow/2320a370909495091480.svg" alt="PlantUML 图 17" loading="lazy"><figcaption>PlantUML 图 17</figcaption></figure>

Token Budget 是本轮调度可使用的 Token 计算预算，并不等同于请求数量。一个请求在一次调度中可能涉及多个待处理 Token。

### 8.4 ModelExecutor.execute_model()：执行模型计算

```python
model_output = model_executor.execute_model(scheduler_output)
```

<figure><img src="../../../media/vllm/source-code/02-dataflow/074efc78be45c4746ea9.svg" alt="PlantUML 图 18" loading="lazy"><figcaption>PlantUML 图 18</figcaption></figure>

Scheduler 提供计算计划，ModelExecutor 组织执行这个计划。调度策略与具体计算机制因此能够分离。

### 8.5 Scheduler.update_from_output()：更新请求执行状态

模型执行完成后，EngineCore 将结果交回 Scheduler，更新请求的执行进度，处理完成请求及相关资源，并组织需要反馈给 Frontend 的输出。未完成的请求将在后续迭代中继续推进。

### 8.6 Continuous Batching 与请求推进

假设初始存在 A、B、C 三个请求，之后提交 D、E 两个请求，调度过程可能如下：

<figure><img src="../../../media/vllm/source-code/02-dataflow/122d2811cbc8acf451a0.svg" alt="PlantUML 图 19" loading="lazy"><figcaption>PlantUML 图 19</figcaption></figure>

| 调度迭代 | 参与执行的请求 | 状态变化 |
|---|---|---|
| Step 1 | A、B、C | 三个请求开始推进 |
| Step 2 | A、B、C | A 完成 |
| Step 3 | B、C、D | D 加入，C 完成 |
| Step 4 | B、D、E | E 加入 |
| Step 5 | B、D、E | 剩余请求完成 |

与等待整个固定批次完成后再开始下一批的方式不同，Continuous Batching 允许调度器在迭代之间重新组织参与计算的请求集合。已经完成的请求退出，新请求在资源允许的情况下加入后续迭代。这是理解 Scheduler 为什么需要持续维护队列、Token Budget 和资源状态的重要背景。

## 9. 离线推理：从请求到响应的完整流程

### 9.1 完整调用时序

<figure><img src="../../../media/vllm/source-code/02-dataflow/9de3f69d3f93cbcc010b.svg" alt="PlantUML 图 20" loading="lazy"><figcaption>PlantUML 图 20</figcaption></figure>

### 9.2 阶段一：请求提交

```text
用户输入
    ↓
InputProcessor
    ↓
EngineCoreRequest
    ├── OutputProcessor：登记前端请求状态
    └── EngineCoreClient：提交核心请求
                                  ↓
                              Scheduler
```

Frontend 建立输出处理状态；EngineCore 接收请求后将其纳入调度范围。

### 9.3 阶段二：推理执行

```text
Scheduler.schedule()
        ↓
ModelExecutor.execute_model()
        ↓
Scheduler.update_from_output()
        ↓
EngineCoreOutputs
        ↓
OutputProcessor.process_outputs()
        ↓
RequestOutput
```

每一次迭代都可能推进一个或多个请求。只要还有未完成的请求，推理和输出处理就会继续。

### 9.4 阶段三：结果返回

`_run_engine()` 收集已经完成的请求结果，全部完成后按请求 ID 排序：

```python
return sorted(outputs, key=lambda x: int(x.request_id))
```

例如输入顺序为 A、B、C，实际完成顺序可能为 B、C、A，但最终返回顺序仍为 A、B、C。这使调用方不必关心动态调度带来的完成顺序变化。

## 10. 在线服务：AsyncLLM 与流式输出机制

离线推理通常等待全部请求完成后一次性返回结果。在线推理则需要支持多个并发请求独立等待，并将生成结果持续交付给对应客户端。

### 10.1 在线推理的整体架构

<figure><img src="../../../media/vllm/source-code/02-dataflow/bdb2c4535ae1f2dc1a55.svg" alt="PlantUML 图 21" loading="lazy"><figcaption>PlantUML 图 21</figcaption></figure>

多个 HTTP 请求可以共享同一个推理引擎，但每个请求具有独立的输出消费路径。EngineCore 统一调度和执行，Frontend 则将结果分发给对应请求。

### 10.2 两级输出缓冲机制

| 缓冲机制 | 所属层次 | 数据类型 | 主要作用 |
|---|---|---|---|
| `AsyncMPClient.outputs_queue` | Core 通信层 | `EngineCoreOutputs` | 缓冲来自 EngineCore 的内部输出 |
| `RequestOutputCollector` | 请求输出层 | `RequestOutput` | 缓冲某个请求的用户可见输出 |

<figure><img src="../../../media/vllm/source-code/02-dataflow/6244228eea683019653a.svg" alt="PlantUML 图 22" loading="lazy"><figcaption>PlantUML 图 22</figcaption></figure>

第一级面向整个 EngineCore，用于跨进程输出接收；第二级面向单个请求，用于消费用户可见的输出。`RequestOutputCollector` 是请求级缓冲器，并不一定等同于普通 `asyncio.Queue`，实现可能包含输出合并及等待通知机制。

### 10.3 AsyncLLM.output_handler：统一输出消费

```python
# 简化伪代码
while True:
    engine_outputs = await engine_core.get_output_async()
    processed_outputs = output_processor.process_outputs(engine_outputs)
    # 将用户输出交付给对应请求
    # 处理需要中止的核心请求
```

`output_handler` 作为后台任务持续获取引擎输出，协调请求状态查询、反分词、结果转换、请求级交付和中止处理。具体实现中，`OutputProcessor` 可能直接将输出交付给关联的 Collector，而非由后台任务再次逐项分发。

### 10.4 AsyncLLM.generate()：请求级异步输出

```python
# 简化伪代码
async def generate(...):
    collector = await add_request(...)
    while True:
        output = await collector.get()
        yield output
        if output.finished:
            break
```

实际实现还包含请求取消、异常处理、输出获取优化及资源清理。这里的重点是，`generate()` 可以在有新输出时通过 `yield` 交付给上层，而不必等待整个请求完成。

```python
async for output in engine.generate(...):
    # 处理当前生成结果
    ...
```

API 层可以进一步将输出转换为 SSE（Server-Sent Events）等流式响应形式。

### 10.5 在线流式推理完整时序

<figure><img src="../../../media/vllm/source-code/02-dataflow/a2803e9705aee1f6fed7.svg" alt="PlantUML 图 23" loading="lazy"><figcaption>PlantUML 图 23</figcaption></figure>

| 执行过程 | 主要职责 |
|---|---|
| EngineCore 执行循环 | 持续调度并执行模型计算 |
| Frontend 输出处理循环 | 接收 Core 输出并组织、分发结果 |
| 请求级输出消费循环 | 消费当前请求的输出并返回用户 |

Frontend 侧的两个循环主要通过异步任务协作，并不意味着每个循环都占用独立线程。

### 10.6 模型输出如何形成流式响应？

<figure><img src="../../../media/vllm/source-code/02-dataflow/8e578d0941df1f4d2add.svg" alt="PlantUML 图 24" loading="lazy"><figcaption>PlantUML 图 24</figcaption></figure>

EngineCore 不需要等待完整文本生成后才返回结果。只要产生新的可用输出，Frontend 就可以按输出模式处理并交付内容。实际中并不是每个 Token 都必然对应一个 HTTP 响应片段，反分词、缓冲、输出合并及 API 协议处理均可能影响片段的组织方式。

## 11. 离线推理与在线推理的核心区别

<figure><img src="../../../media/vllm/source-code/02-dataflow/bfca84db687fd3b45c5e.svg" alt="PlantUML 图 25" loading="lazy"><figcaption>PlantUML 图 25</figcaption></figure>

| 对比维度 | 离线推理 | 在线推理 |
|---|---|---|
| 用户入口 | `LLM.generate()` | `AsyncLLM.generate()` / HTTP API |
| Frontend 模型 | 同步调用 | asyncio 异步协程 |
| 典型 Client | `InprocClient` / `SyncMPClient` | `AsyncMPClient` |
| Frontend 推进方式 | `_run_engine()` 循环 | 后台输出处理任务 |
| Core 执行方式 | 同进程推进或独立进程循环 | 独立进程执行循环 |
| 输出消费方式 | `step()` 获取并收集结果 | 后台任务统一消费并分发 |
| 请求级输出缓冲 | 同步结果处理流程收集 | `RequestOutputCollector` |
| 交付方式 | 全部完成后返回 | 支持流式或非流式返回 |
| 典型应用 | 批量生成、模型评估、离线任务 | 聊天应用、在线推理服务 |
| 关注重点 | 批处理效率、整体吞吐量 | 并发、响应延迟、流式体验 |

两者底层的调度和模型执行机制具有共通性，差异主要集中在 Frontend 如何驱动、消费和交付结果。因此掌握离线主链路后，阅读在线源码可以重点关注异步通信、输出处理任务和请求级结果分发。

## 12. 三个关键时间点：请求、计算与响应

### 12.1 什么时候进入 Scheduler？

用户请求经过输入标准化、前端状态登记和 EngineCoreClient 提交后，只有当 EngineCore 实际接收并调用 `Scheduler.add_request()`，才真正进入调度器的管理范围。此后还需要满足调度与资源条件，才能参与计算。

### 12.2 什么时候执行模型？

在 EngineCore 的执行迭代中，`Scheduler.schedule()` 先决定执行哪些任务，再通过 `ModelExecutor.execute_model()` 组织模型计算。

`add_request()` 负责提交请求，`schedule()` 负责选择执行任务，`execute_model()` 才负责组织真正的模型计算。

### 12.3 什么时候返回给用户？

模型计算完成后，还要经过 `Scheduler.update_from_output()`、EngineCoreClient 的结果传递及 `OutputProcessor.process_outputs()` 才能生成 `RequestOutput`。离线推理等待全部请求完成后返回；在线流式推理则可以不断交付可用输出。

### 12.4 完整请求生命周期

<figure><img src="../../../media/vllm/source-code/02-dataflow/03054f132e67f902ebd7.svg" alt="PlantUML 图 26" loading="lazy"><figcaption>PlantUML 图 26</figcaption></figure>

上图以单个逻辑请求为观察对象，而实际 EngineCore 通常同时管理多个请求，并在每次迭代中选择满足条件的任务执行。

## 13. 源码阅读路径建议

建议先建立完整的请求处理主线，再深入各模块的实现细节。

| 阅读顺序 | 源码文件 | 重点关注 |
|---|---|---|
| 1 | `vllm/entrypoints/llm.py` | `generate()`、`_run_completion()`、`_run_engine()` |
| 2 | `vllm/v1/engine/llm_engine.py` | `add_request()`、`step()` |
| 3 | `vllm/v1/engine/input_processor.py` | 输入如何转换为内部请求 |
| 4 | `vllm/v1/engine/output_processor.py` | `RequestState`、输出处理与状态清理 |
| 5 | `vllm/v1/engine/core_client.py` | 三种 Client 实现与通信机制 |
| 6 | `vllm/v1/engine/core.py` | EngineCore 执行循环 |
| 7 | `vllm/v1/core/sched/scheduler.py` | 请求调度与执行结果更新 |
| 8 | Executor / Worker 相关源码 | 模型计算的具体执行路径 |
| 9 | AsyncLLM 相关源码 | 在线请求、异步输出处理、流式响应 |

<figure><img src="../../../media/vllm/source-code/02-dataflow/2f43c9a0fb11357283d6.svg" alt="PlantUML 图 27" loading="lazy"><figcaption>PlantUML 图 27</figcaption></figure>

后续深入 Continuous Batching、KV Cache 管理、Prefix Caching 或模型并行机制时，可以将这些主题放回整体架构中理解，而非孤立地阅读某个模块。

## 14. 总结

vLLM V1 的请求处理机制，本质上是一套将用户请求管理、核心调度、模型计算和输出处理相互解耦的推理架构。

<figure><img src="../../../media/vllm/source-code/02-dataflow/13f8d6d14638a883a176.svg" alt="PlantUML 图 28" loading="lazy"><figcaption>PlantUML 图 28</figcaption></figure>

| 设计思路 | 具体体现 |
|---|---|
| 前端与核心引擎分离 | Frontend 负责请求及输出管理，EngineCore 负责计算与调度 |
| 调度与执行分离 | Scheduler 决定执行任务，ModelExecutor 负责组织实际计算 |
| 通信方式抽象 | EngineCoreClient 屏蔽同进程、跨进程及同步异步通信差异 |
| 请求状态与输出管理 | RequestState 支持跨迭代状态维护，OutputProcessor 生成用户可见结果 |

理解 vLLM V1 请求处理机制的关键，不在于记住所有函数名称，而在于建立清晰的系统模型：**Frontend 负责组织请求和结果，EngineCore 负责推进推理，Scheduler 负责调度决策，ModelExecutor 负责执行计算，OutputProcessor 负责将计算结果转换为用户能够使用的输出。**

在此基础上，无论是阅读离线推理、在线流式服务，还是进一步深入动态批处理与 KV Cache 管理，都可以沿着相同的职责边界和数据流转关系展开分析。
