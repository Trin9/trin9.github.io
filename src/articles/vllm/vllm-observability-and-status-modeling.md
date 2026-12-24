---
title: vLLM 推理服务的可观测性与路由状态建模
date: 2026-12-20
description: 从请求延迟、Prometheus 指标和 KV 事件出发，构建全局前缀索引与面向路由的实例状态模型。
tags:
  - vllm
  - kv-cache
sourceId: af8d1eb231533eaaf85d77dc1335f067120abff665affd9f0ccbcac3e3785966
---

## 1. 推理服务的可观测性模型

一个 4,096 token 的请求可以发往两个副本。A 已缓存前 3,072 个 token，队列里还有 8 个请求。B 暂无排队请求，但需要计算整个输入。A 能少算多少、排队要等多久、最终首个 token 何时到达，分别需要不同的证据。

路由前，网关需要结合实例负载、缓存状态和请求特征，估计这次请求发往各副本会增加多少工作量。路由后，链路追踪将当时的判断与实际执行过程关联起来。

```mermaid
flowchart LR
 A["Metrics"] --> B["运行数、等待数、KV 占用率"] --> C["比较各副本负载"]
 D["KV Events"] --> E["缓存块写入、驱逐与清空"] --> F["更新前缀索引"]
 G["Request Features"] --> H["输入长度、前缀、预计输出长度"] --> I["估计新增工作量"]
 J["Tracing"] --> K["网关、引擎与客户端记录"] --> L["核对预估，定位延迟"]
 classDef track fill:#f1ebfc,stroke:#664488,color:#664488
 class J,K,L track
```

其中，Metrics 和 KV Events 可在请求到达前持续采集。Prometheus 抓取 vLLM 暴露的指标，形成各实例的负载快照。索引服务订阅 KV 事件，维护每段前缀所在的副本。请求到达时，网关提取输入特征，查询各副本可复用的前缀长度。

Tracing 贯穿整个请求。第六节以副本 A 的一次请求为例，说明如何核对缓存预测、定位首个 token 迟迟未到的原因。

## 2. 请求延迟指标与计时边界

### 2.1 首次响应、生成速度与停顿

客户端从发出请求开始计时。假设一次请求依次收到 5 个 token，每次输出恰好包含一个 token。

```text
发出请求        第 1 个    第 2 个    第 3 个        第 4 个    第 5 个
  0 ms          800 ms    810 ms    820 ms         920 ms    930 ms
       └─ 800 ms ─┘ └─10 ms─┘ └─10 ms─┘ └──100 ms───┘ └─10 ms─┘
```

| 指标 | 统计口径 | 示例 |
|---|---|---|
| TTFT，首 token 延迟 | 发出请求到收到首个有效生成输出 | 800 ms |
| ITL，相邻 token 间隔 | 每两个相邻 token 贡献一个间隔 | 10、10、100、10 ms |
| TPOT，首 token 后的平均生成耗时 | 首末 token 时间差 ÷（输出 token 数 − 1） | 130 ÷ 4 = 32.5 ms/token |
| E2E，端到端延迟 | 发出请求到响应结束 | 若末 token 到达即结束，则为 930 ms |

TPOT 把一次 100 ms 的停顿平均到了四个间隔中。评估流式体验时，应同时看 ITL 的尾部分布。长输出会贡献更多 ITL 样本，每个请求则至多贡献一个 TPOT 样本。仅生成一个 token 时，TPOT 无定义，客户端统计可单列这类请求。

流式接口有两种常见情况会影响计时。

- **首条 SSE 消息可能只包含角色信息。** 此时首包已经到达，模型生成的内容还没出现。测量客户端 TTFT 时，应等到收到首个有效生成输出。
- **一条 SSE 消息可能包含多个 token。** 客户端能记录消息到达的间隔，却无法从中还原同一条消息内各个 token 的生成间隔。计算 TPOT 时，分母仍是实际输出 token 数减一。例如，5 个 token 分成 3 条消息到达，分母仍为 4。此时用首末消息到达时间计算的 TPOT 是客户端估计值。

### 2.2 vLLM 引擎不同阶段的时间边界

vLLM 从请求的到达时间算起，前端首次处理生成输出时记录 TTFT。客户端还会经历网关转发、网络传输和流式缓冲。定位延迟时，先确认计时点处在哪一侧。

| 引擎阶段 | 起点 | 终点 |
|---|---|---|
| 排队 | 请求进入调度队列 | 首次被调度 |
| Prefill | 首次被调度 | 引擎首次输出 |
| Decode | 引擎首次输出 | 引擎末次输出 |

分块 prefill 可能跨越多轮调度。从首次调度到首次输出之间，即使请求暂时让出计算资源，等待下一轮调度的时间也计入 prefill。因此，监控中较长的 prefill 耗时可能同时包含计算和等待。

在本文核对的 V1 实现中，服务端按引擎输出事件统计 ITL，按 `decode 耗时 / (输出 token 数 − 1)` 计算请求级 TPOT。仅输出一个 token 时，该实现会记为 0，比较客户端和服务端数据时需统一口径。



## 3. Prometheus 指标、采集与查询

### 3.1 按副本采集指标

vLLM 的 HTTP 服务通过 `/metrics` 暴露指标。Prometheus 应分别抓取各副本，保留能定位实例的标签。若只抓取一个会随机转发的 Service 地址，前后两次采样可能来自不同副本，计数器的增量也就失去了意义。

```yaml
scrape_configs:
  - job_name: vllm
    scrape_interval: 5s
    metrics_path: /metrics
    static_configs:
      - targets: ["replica-a:8000", "replica-b:8000"]
```

示例用 `instance` 标识抓取目标。一个端点暴露多个引擎时，还需保留 `engine` 等标签。以下列出常见 V1 指标，省略 `vllm:` 前缀。具体名称和标签以部署版本的 [指标端点](https://docs.vllm.ai/en/stable/usage/metrics/) 为准。

| 类型 | 指标 | 含义 |
|---|---|---|
| Gauge | `num_requests_running`、`num_requests_waiting` | 运行中、等待中的请求数 |
| Gauge | `kv_cache_usage_perc` | KV 块池占用比例，取值 0 到 1 |
| Counter | `num_preemptions_total` | 累计抢占次数 |
| Counter | `prefix_cache_hits_total`、`prefix_cache_queries_total` | 本地前缀缓存命中和查询的 token 数 |
| Counter | `generation_tokens_total` | 累计生成 token 数 |
| Histogram | `time_to_first_token_seconds`、`e2e_request_latency_seconds` | 首次输出和请求完成延迟分布 |
| Histogram | `inter_token_latency_seconds`、`request_time_per_output_token_seconds` | 引擎输出间隔和请求级 TPOT 分布 |
| Histogram | `request_queue_time_seconds`、`request_prefill_time_seconds`、`request_decode_time_seconds` | 排队、prefill 和 decode 耗时分布 |

### 3.2 从 PromQL 读取负载与服务质量

Gauge 直接读最近一次采样值。Counter 用 `rate` 计算窗口内的平均增长速率。Histogram 先按桶汇总增量，再估算分位数。

```promql
# 各实例的等待请求数
vllm:num_requests_waiting{job="vllm"}

# 各实例的输出吞吐量，单位为 token/s
sum by (instance, model_name, engine) (
  rate(vllm:generation_tokens_total{job="vllm"}[5m])
)

# 各实例的前缀命中率，按 token 加权
sum by (instance, model_name, engine) (
  rate(vllm:prefix_cache_hits_total{job="vllm"}[5m])
) /
sum by (instance, model_name, engine) (
  rate(vllm:prefix_cache_queries_total{job="vllm"}[5m])
)

# 各实例的 TTFT P95，单位为秒
histogram_quantile(0.95,
  sum by (instance, model_name, engine, le) (
    rate(vllm:time_to_first_token_seconds_bucket{job="vllm"}[5m])
  )
)
```

命中率分母为零表示窗口内没有查询。计算模型池的 P95 时，在桶聚合阶段去掉实例与引擎标签，保留模型、池标识和桶上界 `le`。直接平均各副本的 P95 会丢失样本分布。

### 3.3 历史命中率与单次请求的可复用前缀

上面的 PromQL 选取五分钟作为统计窗口。假设副本 A 在这段时间内查询了 10 万个 token，命中了 9 万个，命中率就是 90%。这 9 万个 token 可能大多来自反复使用同一份系统提示词的请求。新请求若换了一份系统提示词，从第一块开始就可能无法复用。

**命中率只保留命中量和查询量的比例，无法还原命中了哪些前缀，也无法判断这些前缀现在还留在哪个副本上。** 即使采集毫无延迟，缩短窗口也无法补回这些信息。

以开头的请求为例，若前 3,072 个 token 对应的 KV 只保存在 A 的本地缓存，发往 A 预计只需新算 1,024 个 token。发往 B 时，假设副本间不共享或传输 KV，B 就得重新计算全部 4,096 个 token。路由器需要一张能按前缀查找副本的索引，索引的更新依据正是下一节介绍的缓存事件。

## 4. KV Cache 事件的生命周期与可靠性

### 4.1 从缓存写入到驱逐

在普通全注意力模型中，一个块的 KV 依赖此前的上下文。两份输入即使第二块的 token 完全相同，只要第一块不同，第二块的 KV 也可能不同。vLLM 用父块哈希、当前块的 token 和附加信息标识这段前缀。[自动前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching/) 介绍了具体机制。



请求结束后，引用计数归零的块可以回到空闲队列。只要内容仍保留，后续请求就可能复用它。这解释了为什么 KV 占用率下降后，前缀仍可能命中。**索引应依据缓存事件更新，不能在请求结束时直接删除对应前缀。**

| 事件 | 含义 | 索引操作 |
|---|---|---|
| `BlockStored` | 发布一个或多个已缓存块 | 登记这些块在来源副本上的位置 |
| `BlockRemoved` | 指定块被移除 | 撤销来源位置的记录，保留其他副本 |
| `AllBlocksCleared` | 来源缓存整体清空 | 清空该来源对应的索引 |

### 4.2 消息协议与断流恢复

启用 [KV 事件发布](https://docs.vllm.ai/en/latest/api/vllm/distributed/kv_events/) 后，ZeroMQ 发布器按批发送消息。每条消息包括三帧。

```text
[主题]  [8 字节大端序号]  [MessagePack 编码的 KVEventBatch]
```

订阅端按发布源分别跟踪序号。收到 41 后直接收到 44，意味着第 42、43 批可能丢失。其中只要漏掉一条删除事件，路由器就可能持续高估命中量。

配置了重放端点时，可以暂存后续消息，从 42 开始补齐缺口，按序去重后再恢复更新。重放缓冲区容量有限。若历史已被覆盖，或引擎重启后序号重新开始，应将受影响的缓存状态标为未知，等待可靠同步或从已知空缓存重新跟踪。新订阅者即便收到连续序号，也可能缺少订阅前的历史。



## 5. 全局 KV Cache 索引的结构与实现

### 5.1 事件写入与请求查询

假设副本 A 先后缓存了两个块 X、Y，每块 16 个 token。`BlockStored` 事件中已经包含块哈希 h₁、h₂，以及对应的 token 序列。其中 h₁ 标识 X，h₂ 标识整个前缀 X → Y。

新请求到达时，路由器能拿到 X、Y 的 token，却通常拿不到 h₁、h₂。两种索引的区别在于如何用这些 token 找到副本 A。

```mermaid
flowchart TB
 subgraph A["以引擎哈希为键"]
 E["事件携带 h₁、h₂"] --> H["哈希表"]
 R["新请求 X → Y → …"] --> C["计算 h₁、h₂"] --> H
 H --> O["A 匹配 32 个 token"]
 end
 subgraph B["以 token 前缀为路径"]
 T["事件携带 X、Y"] --> P["根 → X → Y"]
 S["新请求 X → Y → …"] --> P
 P --> Q["A 匹配 32 个 token"]
 end
```

**方案一，以引擎哈希为键。** 写入时直接登记每个哈希所在的副本。查询时，路由器通过兼容的计算函数或共享组件，从新请求的前缀得到相同的哈希，再逐块查表。事件已经给出了写入所需的键，复现哈希的需求来自查询端。

**方案二，以 token 前缀为路径。** 写入时，用事件中的 token 建立从根到 X、再到 Y 的路径。查询时，沿着新请求的 token 逐块向下匹配。引擎哈希仍有用途，收到删除事件时，可以凭它定位要更新的节点。

前缀树可以自行分配节点编号，也可以用自定义哈希加速查找。**自定义键仍需遵守引擎的缓存复用条件。** 例如，两个租户使用不同的缓存盐，即使输入 token 完全相同，也必须分开索引。升级 vLLM 时，需要核对 LoRA、多模态输入等影响复用的字段。缺少必要信息的匹配应标为未知。

### 5.2 前缀树与反向映射

以单缓存组、固定块大小为例，每个树节点代表从根到该节点的完整前缀。节点保存持有该块的副本集合。另建一张反向表，供删除事件按引擎哈希定位节点。

```text
前缀树（每块 16 个 token）

根
└── 块 X   {A, B}       前 16 个 token
    ├── 块 Y   {A}      前 32 个 token 为 X + Y
    └── 块 Z   {B}      前 32 个 token 为 X + Z

反向表
(A, h₁) → X
(A, h₂) → X/Y
```

收到一批 `BlockStored` 时，先用 `parent_block_hash` 找到起始父节点，再按 `block_size` 切分 `token_ids`，将各块与 `block_hashes` 逐一配对。每插入一块，就把它作为下一块的父节点。父节点暂时缺失时，保留待处理记录，避免把中间块错误地挂在根上。

对于以 X、Y 开头且还有后续输入的请求，第一步候选为 A、B，第二步只剩 A。由此估计 A 可复用 32 个 token，B 可复用 16 个。若此时收到 A 对 h₂ 的删除事件，通过反向表找到 X/Y，移除 A 的记录。下一次查询时，两台副本都只匹配 16 个 token。

**每个副本只累计从开头连续命中的完整块。** 某一块缺失后，即使更深的节点仍保留该副本，也不能越过缺口。索引给出的是路由时的估计，最终复用量由引擎执行时确认。



## 6. 路由前的状态建模与路由后的请求追踪

### 6.1 请求、实例与匹配结果

路由器需要区分三类信息。输入长度属于请求，队列长度属于实例，可复用长度则取决于两者的组合。

| 对象 | 建议保留的字段 | 来源 |
|---|---|---|
| 请求 | 模型及版本、缓存隔离范围、输入 token 序列与长度、输出上限、预计输出长度 | 请求参数、模板、分词器与历史统计 |
| 实例 | 实例标识、引擎代次、可用性、运行数、等待数、KV 占用率、采样时间 | 服务发现、健康检查、指标采样 |
| 请求与实例的匹配结果 | 连续命中长度、预计新增 prefill 量、索引同步状态 | 前缀查询与事件消费进度 |

输入长度在分词后就能确定，输出长度通常只能根据任务类型和历史分布估计。输出上限约束了生成长度，直接用上限估算 decode 工作量容易高估短回答的成本。

多副本部署中，状态采集和请求投递必须指向同一个可选目标。如果网关只能选择 Pod，Pod 内部再随机分配到多个独立引擎，就无法保证请求落到持有目标前缀的引擎。

### 6.2 缓存收益与排队压力

对于仅使用本地前缀缓存的普通全注意力模型，可用输入长度减去预计可复用长度，近似表示新请求带来的 prefill 工作量。回到开头的例子。

| 候选副本 | 等待请求数 | 预计可复用 token | 预计新增 prefill token |
|---|---:|---:|---:|
| A | 8 | 3,072 | 1,024 |
| B | 0 | 0 | 4,096 |

A 预计少算 3,072 个 token。要判断哪个副本更早返回首个 token，还缺少一个量，即 A 比 B 多等多久。队列中的 8 个请求可能各自只剩几十个 token，也可能都在等待长输入的首次计算。仅凭等待数无法区分这两种情况。

若能获得各请求尚未处理的输入量，可按实例汇总待计算的 prefill token。只有标准指标时，应保留等待数、运行数和采样时间，并明确标记哪些工作量来自估计。运行数包含处于不同阶段的请求，也不能直接充当每轮 decode 的批大小。

### 6.3 用 Request Trace 验证路由决策

假设网关选择了 A，客户端却等了 800 ms 才收到首个 token。排查时，先核对实际复用了多少 token，再看时间花在了哪个阶段。两步都需要保留这次请求的记录。

一次分布式追踪（Trace）由多个操作记录（Span）组成。网关将当前追踪上下文通过 HTTP 的 `traceparent` 请求头传给下游，支持该协议的服务就能把各自的操作关联到同一个 Trace ID。客户端没有接入追踪时，也可以保留请求 ID，与网关记录对应。

| 记录位置 | 这次请求的示例记录 | 用途 |
|---|---|---|
| 网关 | 选择 A，等待数 8，预计命中 3,072 个 token | 还原决策时看到的状态 |
| 引擎或响应中的用量信息 | 实际命中 3,072 个 token | 核对前缀匹配结果 |
| 引擎 | 排队 600 ms，prefill 140 ms | 区分首次调度前后的耗时 |
| 客户端 | TTFT 800 ms | 确认用户感受到的延迟 |

```mermaid
flowchart LR
 A["客户端发出请求"] --> B["排队 600 ms"] --> C["Prefill 140 ms"] --> D["首个有效输出"]
 A -. "客户端 TTFT 800 ms，另有 60 ms 待拆分" .-> D
```

这次请求的实际命中量与预测一致，单是排队就占了客户端 TTFT 的 75%。余下的 60 ms 还可能包含网关处理、分词、传输和流式缓冲。要继续拆分，需要补充相应阶段的计时。若实际命中量远低于预测值，则应优先检查缓存驱逐、事件缺失，以及请求最终落到的引擎。

这条 Trace 可以解释请求在 A 上的表现。B 没有执行这次请求，单凭这条记录无法断定改发 B 会更快。

**接入要点。** vLLM 可通过 `--otlp-traces-endpoint` 指定追踪数据的接收端。网关需自行记录候选副本、采样时间、预计命中量和最终选择。实际命中量可从支持该字段的响应或引擎埋点获取，缺失时保留为未知。请求 ID 和 Trace ID 适合放在追踪记录或日志中，避免作为 Prometheus 标签产生大量时间序列。

## 参考资料

- [vLLM 的指标设计](https://docs.vllm.ai/en/latest/design/metrics/) 与 [生产环境指标清单](https://docs.vllm.ai/en/stable/usage/metrics/) · 请求计时边界、指标类型与名称
- [Prometheus 查询函数](https://prometheus.io/docs/prometheus/latest/querying/functions/) · `rate` 和 `histogram_quantile` 的计算规则
- [vLLM 自动前缀缓存](https://docs.vllm.ai/en/latest/design/prefix_caching/) · 块哈希、缓存复用与驱逐
- [vLLM KV 事件接口](https://docs.vllm.ai/en/latest/api/vllm/distributed/kv_events/) · 事件字段、消息发布与重放
- [OpenTelemetry 上下文传播](https://opentelemetry.io/docs/concepts/context-propagation/) · 跨服务关联 Trace 与 Span
- [vLLM 的 OpenTelemetry 接入示例](https://docs.vllm.ai/en/stable/examples/observability/opentelemetry/) · 配置追踪接收端、启动服务并发送请求
