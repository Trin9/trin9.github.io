---
title: vLLM V1 源码解析：整体架构与阅读路线
date: 2026-12-10
description: 从推理入口、进程拓扑到 GPU 执行，建立 vLLM V1 的整体架构视图和源码阅读路线。
tags:
  - vllm
  - source-code
  - architecture
sourceId: a2446eec658539807466b6e9b14b860b9fbf8cf04796ed0f1017f98e513ca0a2
---

本文从系统架构出发，介绍 vLLM V1 的推理入口、进程之间的协作关系，以及一条从请求到 GPU 执行的源码阅读路线。建议先理解控制流，再深入调度、KV Cache 和模型执行等细节。

> 版本说明：本文以原始笔记对应的 V1 源码为基础，未绑定具体 Commit。进程拓扑、历史兼容入口和配置行为可能随版本及部署方式变化。文中的图示为逻辑示意，并非逐行源码验证。

## 1. 整体架构：先建立全局视角

从职责上看，vLLM V1 可以分成三个层次：

| 层次 | 核心组件 | 主要职责 |
|---|---|---|
| Frontend（前端） | `LLM` / API Server、`LLMEngine` / `AsyncLLM` | 接收请求、输入处理、输出处理与交付 |
| EngineCore（核心引擎） | `EngineCore`、`Scheduler`、`KVCacheManager` | 请求调度、缓存资源管理、协调执行 |
| Execution（执行层） | `ModelExecutor`、Worker、ModelRunner | 加载模型、组织 GPU 输入、执行模型前向 |

<figure><img src="../../../media/vllm/source-code/01-architecture/823ae10f5307eca72fe2.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

这个分层回答了三个基本问题：Frontend 负责如何接收和交付请求；EngineCore 负责什么时候计算、计算哪些 Token；执行层负责如何在设备上完成计算。后续阅读任何一个模块，都可以先判断它属于哪一层。

## 2. 两种推理入口（Entrypoints）

### 2.1 离线入口：LLM

`LLM` 是面向 Python 调用方的离线推理接口。调用方直接通过 `generate()` 或 `chat()` 提交请求，无须经过 HTTP 推理服务。

重点源码：`vllm/entrypoints/llm.py` 中的 `LLM.__init__()`、`generate()`、`chat()`。

离线路径由同步 `LLMEngine` 组织请求，通过 `EngineCoreClient` 提交请求、获取结果，最终返回给调用方。

### 2.2 在线入口：OpenAI-Compatible API Server

API Server 面向在线推理场景，负责处理 HTTP 请求、构造推理输入、将结果转换为 API 响应，支持流式返回。

重点关注 `api_server.py` 中的 `build_async_engine_client()` 和 `build_app()`，以及 V1 的 `AsyncLLM`。

### 2.3 两条路径在哪里汇合？

<figure><img src="../../../media/vllm/source-code/01-architecture/5626db04dd6c17a774c8.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

需要区分历史命名和 V1 实现。早期笔记常把 `AsyncLLMEngine` 描述为 `LLMEngine` 的异步包装；在本文所讨论的 V1 路径中，应分别理解 `LLMEngine` 与 `AsyncLLM` 的前端编排逻辑。它们共享的是底层 EngineCore 的调度与执行机制，而不是简单地把同步 `step()` 包装成异步函数。

## 3. V1 进程架构

本节以**进程（process）**为单位，而非线程（thread）描述系统拓扑。下面讨论的是典型在线、多进程 GPU 部署；同进程模式或不同 Executor 后端可能有不同的实际拓扑。

### 3.1 API Server Process

API Server 是用户请求进入系统的第一站，负责 HTTP 协议处理、输入预处理和结果交付。它通过 ZMQ 等进程间通信机制与 EngineCore 交互。

API Server 与 EngineCore 可形成多对多的通信拓扑，即一个 API Server 可以将请求路由到不同 Core。普通部署常使用一个 API Server；数据并行场景可根据配置扩展 API Server 数量，原笔记涉及的参数为 `--api-server-count`。

### 3.2 EngineCore Process

EngineCore 是控制推理执行的核心进程。它负责调度请求、管理 KV Cache 的逻辑资源、协调 GPU Worker 执行并处理结果。

在典型数据并行（Data Parallel，DP）拓扑中，每个 DP rank 对应一个逻辑 EngineCore。`data_parallel_size` 是 DP rank 的总数，`rank` 则是某个参与者的编号，二者不能混用。

### 3.3 GPU Worker Process

Worker 负责对应设备上的模型执行工作，包括模型权重加载、显存与缓存管理、前向计算。在常见的一设备一 Worker 部署中，一个 EngineCore 所管理的 Worker 数量可以用 `tensor_parallel_size × pipeline_parallel_size` 理解（不考虑额外并行维度或特殊后端）。

| 概念 | 含义 |
|---|---|
| `rank` | 参与分布式执行的全局编号 |
| `local_rank` | 当前节点内的本地编号，常用于定位设备 |
| ModelRunner | Worker 内负责组织模型输入、缓存和具体执行流程的对象 |
| Model | ModelRunner 持有的模型实例，例如 `torch.nn.Module` |

<figure><img src="../../../media/vllm/source-code/01-architecture/c0c1c608db0e4f7049f9.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

### 3.4 DP、TP、PP：进程数量如何理解？

数据并行（DP）强调请求在不同副本之间分配；张量并行（TP）和流水线并行（PP）则用于组织一个模型副本内部的计算。以下是帮助理解原笔记中进程数量关系的概念示例：假设 DP=2、TP=2、PP=1，且采用一设备一 Worker 的部署方式。

<figure><img src="../../../media/vllm/source-code/01-architecture/9ebafdb0930869cd7f49.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

| 项目 | 示例数量 |
|---|---:|
| DP rank / 逻辑 EngineCore | 2 |
| 每个 Core 管理的 Worker | 2 × 1 = 2 |
| 总 Worker | 2 × 2 × 1 = 4 |

图中的 API Server 数量只是示例，并不意味着它必须等于 DP size。

### 3.5 DP Coordinator Process

当开启数据并行时，某些部署需要额外的协调机制。原笔记关注两项职责：DP rank 之间的负载协调，以及 MoE 模型相关的前向执行协调。

从概念上理解，普通请求路由关注把请求分配到合适的副本；而 MoE（Mixture of Experts）在存在跨 rank 专家通信时，还可能需要参与者协调执行节奏，以满足集体通信的依赖。这与调度器如何选择单个请求是不同层次的问题。

> MoE 协调是原笔记中的待深入项。具体何时启动 Coordinator、如何传播负载状态以及是否需要额外的同步或空前向，应结合本地版本、并行配置和 Coordinator 实现进一步确认；本文不将其视为所有 DP 部署的固定行为。

## 4. 为什么在线服务使用异步机制？

离线调用可以同步等待一批请求完成；在线服务则需要同时处理多个连接，并支持流式输出、取消、超时和连接中断。异步等待让某个请求在等待输出时不必独占事件循环线程。

<figure><img src="../../../media/vllm/source-code/01-architecture/a8380e7c7cfd2204ad91.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

异步机制主要改善前端 I/O 的并发性，并不等同于 GPU 算力提升。底层模型仍然由 Scheduler 和 Executor 统一组织计算。

更完整的请求处理时序参见 <a href="https://trin9.github.io/vllm/source-code/02-dataflow/">请求处理与数据流转机制</a>。

## 5. 源码阅读路线（Roadmap）

### 5.1 阅读原则

第一遍阅读只关注主控制流，每个文件抓住两到四个核心符号；第二遍再深入性能优化、调度细节与 KV Cache。这样可以避免在尚未理解系统整体结构时陷入局部实现。

<figure><img src="../../../media/vllm/source-code/01-architecture/598fa40ccf070d47c5ea.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

### 5.2 十二个阅读站点

| 顺序 | 文件或模块 | 只看这些内容 | 阅读后应能回答 |
|---:|---|---|---|
| 1 | `arch_overview.md` | 全局进程架构、入口与角色 | API Server、Core、Worker 各做什么？ |
| 2 | CLI `main.py` | `serve` / `openai` / `bench` 子命令分发 | `vllm serve` 最终进入哪里？ |
| 3 | `entrypoints/llm.py` | `LLM.__init__`、`generate`、`chat` | 离线请求怎样进入 Engine？ |
| 4 | `api_server.py` | `build_async_engine_client`、`build_app` | HTTP 请求怎样连接 AsyncLLM？ |
| 5 | 兼容入口 `llm_engine.py` | V1 别名与导入关系 | 历史入口为何指向 V1？ |
| 6 | `v1/engine/llm_engine.py` | `from_engine_args`、`add_request`、`step` | 输入处理、提交、取结果、输出处理如何衔接？ |
| 7 | `v1/engine/async_llm.py` | `from_vllm_config`、`add_request`、`output_handler` | 在线请求如何独立等待输出？ |
| 8 | `v1/engine/core.py` | `EngineCore.__init__`、`_initialize_kv_caches`、`step` | Core 如何初始化 KV Cache 并驱动执行？ |
| 9 | `v1/core/sched/scheduler.py` | `Scheduler.__init__`、`schedule`、`update_from_output` | `max_num_seqs` 与 Token Budget 如何约束调度？ |
| 10 | `v1/core/kv_cache_manager.py` | `allocate_slots`、`free`、`get_computed_blocks` | Block 如何分配、复用与回收？ |
| 11 | `prefix_caching.md` | 哈希键、Block 生命周期、驱逐 | 为什么哈希包含 parent hash、block tokens 和 extra hash？ |
| 12 | `gpu_worker.py` / `gpu_model_runner.py` | Worker 生命周期、执行入口、批次输入 | 调度结果如何落实为 GPU 前向计算？ |

路径使用仓库相对位置或模块名，具体文档位置以本地版本为准，避免依赖原笔记中仅在本机有效的 IDE 链接。

## 6. 最小练习与验收标准

### 6.1 三个最小练习

1. 从离线 `basic.py` 示例出发，追踪 `LLM.generate()` 到 V1 Engine 的调用链。
2. 从 `api_server.py` 追踪 `AsyncLLM` 到 `EngineCoreClient`，画出请求提交和输出回传两条路径。
3. 对照 `prefix_caching.md` 与 KV Cache 管理源码，将哈希键、引用计数、空闲队列对应到实际数据结构。

### 6.2 继续下钻的三条最小闭环

| 方向 | 核心入口 | 重点问题 |
|---|---|---|
| 调度 | `Scheduler.schedule()` | 如何从 waiting/running 选择请求、计算进度差、分配 Token Budget？ |
| 执行 | `EngineCore.step()` / `execute_model()` | 如何将调度计划变为模型执行结果？ |
| 缓存 | `KVCacheManager.allocate_slots()` | 如何取得 Block ID，分配失败如何影响调度？ |

### 6.3 不看源码，能否讲清这五句话？

- `LLM.generate()` 组织并提交用户请求。
- `InputProcessor` 规范化输入，生成 `EngineCoreRequest`。
- `OutputProcessor.add_request()` 登记前端状态，不执行模型计算。
- `EngineCoreClient` 根据模式将请求传到 EngineCore。
- Core 完成 `schedule → execute_model → update_from_output`，Frontend 再将输出转换为 `RequestOutput`。

能够解释这些职责和调用边界，就具备了进一步阅读 vLLM V1 内部实现的基础。

## 7. 系列笔记

- <a href="https://trin9.github.io/vllm/source-code/02-dataflow/">请求处理与数据流转机制</a>：理解完整调用链与同步、异步通信。
- <a href="https://trin9.github.io/vllm/source-code/03-scheduler/">Scheduler 调度逻辑</a>：理解进度追赶、Token Budget、队列和抢占。
- <a href="https://trin9.github.io/vllm/source-code/04-blockmanager/">KV Cache 与 Block 管理</a>：理解资源分配、前缀复用、引用计数和 GPU 映射。
