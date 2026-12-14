---
title: 基于 Kubernetes Operator 的 vLLM 推理服务设计与自动扩缩容实践
date: 2026-12-14
description: 在 AKS 与 T4 上部署两种规模的 Qwen 模型，从请求并发、首 Token 延迟和副本启动时间出发，验证推理服务的伸缩策略与容量边界。
tags:
  - kubernetes
  - operator
  - vllm
  - prometheus
  - keda
  - llm-serving
sourceId: a12ca3bf8a402e15e6fa17957a5f54a1f18534a23c957942b4a015731bfb8f38
---

在一次 100 并发压测中，单张 NVIDIA T4 的 GPU 利用率达到 100%，vLLM 正在处理约 99～100 个请求，等待队列却一直为零。连续 26 个采样点都没有触发扩容，服务始终只有一个副本。

原因出在伸缩信号的选择上。当时使用 waiting 请求数作为依据，而 vLLM 采用连续批处理：已经进入执行阶段的请求不再计入等待队列。即使引擎越来越繁忙、单条响应流的生成速度下降，waiting 也可能保持为零。

将指标改为 running 请求数后，同一档负载下约 15～25 秒就观察到 HPA 把期望副本数从 1 调到 2。然而，期望副本增加并不等于可用容量立即增加。新 Pod 仍要经历调度、镜像准备、模型加载、引擎初始化、就绪探针与网关发现。

本文以 AKS 与 T4 上的项目实验为主线，分三个层次回答问题：**如何声明并管理推理服务，如何根据真实负载估算容量，以及新增容量什么时候能改善用户体验。**

> 阅读范围：正文保留原有工程与实验数据。配置中的 `serving.example.com`、标签域名、服务地址为教学替代值；原工程与本地记录的映射见文末。容量阈值与延迟结果均依赖对应模型、硬件、压测参数及环境，不能直接泛化为其他部署的固定推荐值。

## 一、整体架构：请求链、部署链与弹性控制链

客户端向网关提交模型名、输入内容和生成参数。网关查找该模型的可用后端，选择一个实例建立连接，再把 vLLM 生成的内容逐段返回给客户端。对于一条已经开始的流式响应，生成进度和 KV Cache 都保留在原来的实例上。即使这时增加了一个副本，原有连接仍将沿原路径完成。

这决定了推理服务的两个设计要求。网关需要及时获得**可以接收新请求的实例地址**，伸缩控制器则要在现有实例还能提供可接受的响应速度时，尽早开始准备下一份容量。

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/5119226bc4a60625cc9e.svg" alt="推理服务 Operator 维护 Deployment 与 Service，网关选择就绪实例，Prometheus 和 KEDA 向 HPA 提供负载信号" loading="lazy"><figcaption>推理服务 Operator 维护 Deployment 与 Service，网关选择就绪实例，Prometheus 和 KEDA 向 HPA 提供负载信号</figcaption></figure>

*图 1　中间是请求经过的网关和 vLLM。沿右下方向左读，可以看到实例指标如何影响左上方的副本声明。图中虚线表示资源发现或配置关系，ServiceMonitor 由 Prometheus Operator 转换成采集配置。*

这里将模型部署描述为一份 InferenceService。推理服务 Operator 负责把它转换为 Deployment 和 Service。网关读取 Service 上的模型标签及其 Endpoints 中的就绪地址，按模型维护可选后端集合。Prometheus 则分别抓取各实例的指标，KEDA 将查询结果提供给 HPA，HPA 最终修改 InferenceService 的期望副本数。

如果只增加副本，模型和运行参数应保持一致。如果更换模型，服务身份仍需稳定，启动参数、资源规格和伸缩阈值却可能都要变化。因此，InferenceService 需要分别描述服务身份、模型规格和副本数量。

### 三条链路的职责边界

| 链路 | 主要参与组件 | 要解决的问题 | 完成的证据 |
| --- | --- | --- | --- |
| 请求链（数据面） | Client → Gateway → vLLM | 将请求路由到可用实例并转发流式结果 | 客户端成功接收响应 |
| 部署链（控制面） | CR → Operator → Deployment → ReplicaSet → Pod | 将模型声明转化为可用实例 | Pod Ready、就绪地址已被网关发现 |
| 弹性控制链（反馈） | Prometheus → KEDA → HPA → CR | 观测负载并调整期望容量 | `/scale` 的目标值更新，最终新增实例可用 |

这三条链路相互协作，却不是一条同步调用栈。一次 API 写入成功，并不能证明新实例已经能够处理请求；一次指标查询成功，也不能保证它覆盖了所有实例。理解这些异步边界，是后面排查扩容延迟的基础。

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/df23dce1f7741f5275af.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

*新副本主要分担后续请求，已有流式连接不会仅因副本增加而自动迁移 KV Cache。网关具体选择取决于路由策略。*

## 二、Operator 设计：将模型声明转化为可用实例

### 1. 从模型声明生成 Pod 模板

下面是一份简化的单卡服务声明。示例统一使用 `serving.example.com` 作为 API 组，省略环境专用的镜像仓库和节点池配置。这里的 InferenceService 是自定义 API，字段由配套的 CRD 定义。

```yaml
apiVersion: serving.example.com/v1
kind: InferenceService
metadata:
  name: qwen-service
  namespace: default
spec:
  modelName: Qwen/Qwen2.5-0.5B-Instruct
  engine: vllm
  resourceProfile: gpu-t4-small
  replicas: 1
```

这份 CR 刻意把服务身份、模型规格、运行资源和容量分开。`qwen-service` 是对外稳定的服务身份；`modelName` 指向要加载的权重；`engine` 决定镜像与默认启动参数；`resourceProfile` 则由平台展开成统一的资源配置。`replicas` 只描述希望运行多少个实例，不改变单个实例的模型规格。

Operator 将模型名传给引擎，并追加 `extraArgs` 中的参数，从而支持特定模型的前缀缓存、量化方式等配置。这样，用户无需重复书写完整的 Deployment、Service 和探针模板。

| 规格 | 每个 Pod 的 CPU | 主机内存 | GPU | 本次使用场景 |
| --- | ---: | ---: | ---: | --- |
| `gpu-t4-small` | 2 核 | 12 GiB | 1 | Qwen2.5-0.5B-Instruct |
| `gpu-t4-7b` | 2 核 | 16 GiB | 1 | Qwen2.5-7B-Instruct-AWQ |

表中的内存指容器使用的主机内存。GPU 通过 `nvidia.com/gpu: 1` 申请，具体卡型还要结合节点池和调度约束确定。给容器多分配 4 GiB 主机内存并不会增加显存，7B 模型能否运行仍取决于权重、KV Cache 和运行时占用能否装入一张卡。

控制器把 `nodeSelector`、`tolerations` 和 `affinity` 传给 Pod 模板。若节点池给 GPU 节点设置了污点，Pod 需要相应容忍才能被调度。容忍只允许 Pod 进入该节点池，真正约束卡型和资源数量的仍是节点选择条件与资源请求。

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/a61315e3eaa9f9053023.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

*Operator 复用 Kubernetes 内置的副本管理，不需要自己编写 GPU Pod 调度器。*

### 2. 服务身份与模型版本

模型名看起来很适合用来选择 Pod，但 Deployment 的 `spec.selector` 创建后不可修改。假设选择器包含 `model=qwen-0.5b`，将模型切换到 7B 时，控制器连同选择器一起更新就会被 API Server 拒绝。如果只改 Pod 标签，新模板又无法满足原选择器。

实现中，Deployment 和 Service 都按稳定的服务身份选择实例。模型标签另外写到 Service 元数据和 Pod 模板，便于网关发现和监控查询。下面是 Service 的关键部分，模型标签值经过简化。

```yaml
metadata:
  name: qwen-service
  labels:
    serving.example.com/inferenceservice: qwen-service
    llm-model: qwen-05b
spec:
  selector:
    app: qwen-service
    serving.example.com/inferenceservice: qwen-service
  ports:
    - name: http
      port: 8000
      targetPort: 8000
```

选择器解决了新版本归属哪个服务的问题。新旧实例能否同时运行，还取决于 GPU 余量。这里一个副本独占一张 GPU，若集群里只有一张卡，先创建新版本、等新实例就绪后再删除旧版本，就可能一直等不到空闲 GPU。当前实现对模板更新使用 `Recreate`，先释放旧实例，再启动新实例。代价是模型替换期间可能没有可用后端。对有连续服务要求的模型，需要预留新旧版本并存的容量，并在切换流量前验证新版本。

单纯修改 `replicas` 不会改变 Pod 模板。一次从 1 到 2 的扩容会保留原实例，新增副本负责接收后续请求。模型更新和水平扩容由此具有不同的可用性特征。

从单卡模型替换与水平扩容的角度看，二者的差别如下。

| 变更 | Deployment 变化 | 对既有实例的影响 | 容量要求 |
| --- | --- | --- | --- |
| `replicas: 1 → 2` | 仅调整期望副本数 | 保留原有 Pod | 多出一张可调度 GPU |
| 模型或引擎参数变化 | 修改 Pod template | 按更新策略替换旧实例 | Recreate 可以先释放旧 GPU；滚动更新需考虑并存资源 |
| Service 端口等配置变化 | 修改 Service（受 API 约束） | 不必然替换 Pod | 验证网关与端口映射 |

即便服务选择器保持稳定，更换模型时也要考虑网关发布模型标签的时机。只有完成对应版本的后端就绪验证，才能把该模型视为已经发布。

### 3. 一次协调如何判断服务状态

控制器监听 InferenceService 以及它拥有的 Deployment 和 Service。每次协调先读取最新声明，构造期望对象，创建缺失资源，或更新副本数、容器和调度配置等受管字段。随后读取 Deployment 和 Pod 状态，把可用性与失败原因写回 CR。实现还安排了 30 秒后的定期复查。

容器进程启动时，模型可能仍在下载。控制器为 vLLM 配置 HTTP 就绪探针，让 kubelet 在服务能够响应健康检查后再把它列为就绪后端。

```yaml
readinessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 60
  periodSeconds: 10
  failureThreshold: 3
```

`initialDelaySeconds` 只是首次探测前的等待时间。若引擎初始化用了两分钟，前几次探测会失败，Pod 继续运行并等待后续检查。探针通过后，后端地址还需要传播到网关。确认模型可以正常生成内容，则要再通过网关发起一次真实推理。

假设期望副本数已经变成 2，第一个实例仍可用。第二个实例处在不同阶段时，控制器报告的条件如下。

| 第二个实例的状态 | Available | Ready | 其他条件 |
| --- | --- | --- | --- |
| 已调度，正在加载模型 | True | False | `Progressing=True` |
| 因 GPU 不足无法调度 | True | False | `Degraded=True`，原因为 `Unschedulable` |
| 已通过探针，两个副本就绪 | True | True | `Progressing=False`，`Degraded=False` |

`Available` 表示仍有实例可以提供服务，`Ready` 在这里检查就绪数量是否达到期望。两者能同时表达“请求仍可成功”和“扩容尚未完成”。如果控制器连 Pod 列表都读取失败，它会用 Unknown 表达观测失败。对于模型更新，还需要核对 Deployment 是否已经观测到新版本，单看就绪数量不足以证明运行的是新权重。

删除 InferenceService 时，Deployment 和 Service 依靠所有者引用参与级联回收。当前实现给外部资源清理预留了 Finalizer，实际清理逻辑为空。独立提交的 ServiceMonitor 和 ScaledObject 由各自的部署清单管理，移除服务时也要一并撤下，避免留下仍在查找旧目标的监控和伸缩规则。

### 就绪信号需要覆盖哪些阶段？

`Pod Running` 仅说明容器已启动或进入运行阶段，并不保证模型已能接收请求。对于大模型服务，更有意义的观测顺序是：

| 阶段 | 可观察信息 | 此时是否可以视为新增容量 |
| --- | --- | --- |
| 已创建，待调度 | Pod Pending、调度事件 | 否 |
| 容器已启动 | 容器状态与引擎日志 | 否，仍可能在下载或初始化 |
| Pod Ready | Readiness Probe 通过 | 具备进入就绪端点集合的条件 |
| 网关发现后端 | 就绪端点、网关后端列表 | 新请求可以被路由到实例 |
| 真实推理验证 | 请求成功率、首块延迟与生成结果 | 确认新增实例确实可以服务 |

就绪探针是从工作负载状态走向流量接入的关键桥梁。对本项目而言，还要结合网关的发现结果，才能准确判断新增后端何时开始承担请求。

## 三、弹性控制面：统一副本数的写入路径

### 1. HPA 应当修改哪一层

先假设 InferenceService 声明一个副本，而 HPA 直接管理生成的 Deployment。负载上升时，HPA 把 Deployment 的副本数改成 2。这次写入触发了 Operator 对子资源的监听。它重新读取 InferenceService，看见的期望值仍然是 1，于是又把 Deployment 改回 1。

对于这个控制器，恢复声明值本来就是正确行为。要让两个控制器协作，可以让 HPA 通过 InferenceService 的 `/scale` 修改上游声明。下游 Deployment 的副本数仍由推理服务 Operator 维护。

| 时刻 | InferenceService 期望 | Deployment 期望 | Deployment 就绪 |
| --- | ---: | ---: | ---: |
| 负载上升前 | 1 | 1 | 1 |
| HPA 写入 Scale | 2 | 1 | 1 |
| Operator 完成协调 | 2 | 2 | 1 |
| 第二个实例通过就绪检查 | 2 | 2 | 2 |

这也约束了发布流程。若后续发布又把初始清单里的 `replicas: 1` 写回 CR，一样可能覆盖伸缩决策。自动伸缩启用后，部署工具也应避免持续把初始值当作需要恢复的目标。

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/cbd635314e2919324b82.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

*正确设计并不意味着不存在其他字段竞争；GitOps 等发布工具也应避免反复覆盖自动伸缩管理的期望副本数。*

### 2. 能修改 Scale，HPA 却一直显示 unknown

第一次接入时，通过 `/scale` 已经能读取和修改副本数，Prometheus 也能查到等待请求数。但 HPA 的 `TARGETS` 一直显示 `<unknown>/1`。查看 HPA 事件，出现了以下信息。

```text
ScalingActive=False
selector is required
```

当时使用的是 Prometheus 提供的服务级指标，很容易把注意力集中在查询表达式上。实际失败发生得更早。HPA 在逐个处理指标之前，会先解析目标 Scale 中的 Pod 选择器。CRD 只映射了两个副本数字段，返回的选择器为空，控制器因此没有进入外部指标的计算分支。

修复需要同时补齐字段定义、Scale 映射和运行时的状态回填。CRD 中对应版本的配置如下。

```yaml
subresources:
  status: {}
  scale:
    specReplicasPath: .spec.replicas
    statusReplicasPath: .status.replicas
    labelSelectorPath: .status.selector
```

在状态类型中增加字符串字段 `selector` 并更新生成的 Schema 后，控制器从已创建的 Deployment 中读取实际选择器。更新状态时，控制器还会读取 Deployment 的就绪副本数。

```go
inferSvc.Status.Replicas = deployment.Status.ReadyReplicas
inferSvc.Status.Selector = metav1.FormatLabelSelector(deployment.Spec.Selector)
```

特别需要注意第一行。这个实现把**就绪副本数**写进了 CR 的 `status.replicas`。当第二个 Pod 已创建但尚未就绪时，Deployment 的 `status.replicas` 可能已经是 2，CR 经 Scale 报告的仍是 1。HPA 的 External AverageValue 路径会用 Scale 观测副本数计算当前均值并判断容差，因此这个字段的含义也会影响伸缩过程。

将总副本与就绪副本分别写入 `status.replicas`、`status.readyReplicas`，可以与 Deployment 的字段语义对齐。读现有部署时，仍需按上面两行代码解释数据。

更新 CRD 和控制器后，先查看以下接口，再用返回的选择器列出 Pod，核对范围是否精确覆盖该服务。

```bash
kubectl get --raw /apis/serving.example.com/v1/namespaces/default/inferenceservices/qwen-service/scale
kubectl -n default get pods -l 'app=qwen-service,serving.example.com/inferenceservice=qwen-service'
kubectl -n default describe hpa
```

修复后，Scale 返回了完整选择器，HPA 的 `ScalingActive` 转为 `True`，原因为 `ValidMetricFound`。提高并发使等待队列增长，再停止压测，可以观察到期望副本数经历 1 → 2 → 1。这个结果验证了从指标到副本数的传递过程。至于用户开始感到响应变慢时，队列是否已经出现积压，还需要单独测量。

这次故障可以归纳为一个接口契约问题：`/scale` 对 HPA 不只是一个数字读写接口，还需要提供合法的观测副本数和 Pod 选择器。排查时应同时验证三个字段，而不是只执行一次 `kubectl scale` 就认为接口完整。

```yaml
# 教学示例：修复后的 Scale 视图（单副本时）
apiVersion: autoscaling/v1
kind: Scale
spec:
  replicas: 1
status:
  replicas: 1
  selector: app=qwen-service,serving.example.com/inferenceservice=qwen-service
```

以上为说明字段语义的简化示例，并非实验原始响应。工程目前用 ReadyReplicas 填充 `status.replicas`，后续若要调整为总副本语义，需要与 CR 的就绪状态字段一起设计，而不是只修改 CRD 路径。

## 四、指标设计：从引擎内部负载到用户体验

### 1. 保留两种观察粒度

下面的 ServiceMonitor 和应用部署在同一个命名空间。Prometheus 的选择范围已覆盖这份监控规则。规则通过服务身份找到 Service，再从 `http` 端口发现各实例，每 15 秒采集一次。

```yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: qwen-service-vllm
  namespace: default
spec:
  selector:
    matchLabels:
      serving.example.com/inferenceservice: qwen-service
  endpoints:
    - port: http
      path: /metrics
      interval: 15s
```

扩容前后，先按 Pod 查看运行中的请求数，再将同一服务的数值汇总。

```promql
sum by (pod) (
  vllm:num_requests_running{namespace="default",service="qwen-service"}
)
```

```promql
sum(vllm:num_requests_running{namespace="default",service="qwen-service"})
```

第一条查询用于检查实例之间的负载分布，第二条提供给伸缩控制器。假设两个副本合计运行 80 个请求，分布可能是 40 和 40，也可能是 78 和 2。两种分布得到的伸缩建议相同，后者却更值得先检查网关的路由策略。若新请求仍然集中在同一个热门前缀对应的实例上，增加副本未必能改善那个实例的延迟。

### 2. waiting 何时才会增长

vLLM 采用连续批处理（Continuous Batching）。生成过程中，已完成的请求会退出，调度器可以把新到达的请求加入后续迭代。`vllm:num_requests_running` 记录正在执行的请求，`vllm:num_requests_waiting` 记录仍在等待调度的请求。

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/0fe2f6fdf4bc479bf950.svg" alt="四个执行位置从只用一个到全部占用，等待队列都可以为空" loading="lazy"><figcaption>四个执行位置从只用一个到全部占用，等待队列都可以为空</figcaption></figure>

*图 2　用四个执行位置说明两项指标的区别。实际调度还受到每轮 Token 预算、KV Cache 空间和请求形状等条件约束。*

在这次 0.5B 配置中，`max_num_seqs` 为 256。单个请求只生成一条序列，提示较短，扫描到 256 并发时，采样到的等待数仍为零。另一次将并发推到 300 时，等待数曾达到 44。这个现象解释了最初用队列触发的实验为什么能够成功，也解释了开头 100 并发时为什么没有任何动作。

实际用户关心的通常是从发送请求到收到第一个 Token 等了多久，以及开始生成后文本出现得是否流畅。前者用 TTFT（Time to First Token）描述，后者可用 TPOT（Time per Output Token）观察。对于一条生成了 `n > 1` 个输出 Token 的流，若首尾 Token 到达时刻分别为 `t₁` 和 `tₙ`，平均生成间隔约为 `(tₙ − t₁) / (n − 1)`。

服务端指标更接近引擎内部的调度与计算。客户端记录的首个有效内容块还会受到网关转发、网络和流式缓冲的影响。下面的容量实验会区分首块延迟与整条响应完成时间，尤其要避免把一条长响应的总耗时解读为首 Token 延迟。[vLLM 指标定义](https://docs.vllm.ai/en/stable/usage/metrics/)

### 3. 用什么指标触发扩容，用什么指标验证效果？

对推理服务而言，负载指标与用户体验指标不一定要使用同一个。running、waiting 等适合观察当前工作量，TTFT、TPOT 和错误率则适合验证服务质量。

| 指标 | 描述的现象 | 在容量设计中的用途 | 局限 |
| --- | --- | --- | --- |
| running 请求数 | 已进入引擎执行的请求 | 本项目主要扩缩容信号 | 相同请求数下，输入输出长度可能不同 |
| waiting 请求数 | 等待调度的请求 | 发现排队压力 | 大批请求已运行但性能下降时可能仍为 0 |
| GPU 利用率 | 设备忙碌程度 | 辅助识别资源饱和 | 多档负载可能都达到 100% |
| Token/s | 聚合生成吞吐 | 评估容量收益 | 吞吐高不等于每条流都快 |
| TTFT / 客户端首块延迟 | 生成或观察到首个内容的等待 | 校验交互延迟目标 | 客户端首块时间与引擎 TTFT 不完全等价 |
| TPOT / 生成间隔 | 首 Token 后的输出速度 | 观察流式响应体验 | 需要结合输出长度和测量边界 |
| 错误率与超时 | 请求未正常完成 | 衡量服务质量 | 需要和成功请求的延迟一起分析 |

可以用运行中请求数作为可分摊的工作量信号，同时以延迟和错误率验证目标是否真的合理。阈值的选取应该来自实际容量曲线，而不是仅依据某个指标达到 100%。

## 五、容量标定：如何从压测数据得到伸缩阈值

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/ab29d14a3b92fe398251.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

*这是依据原实验归纳的工程方法，不是 vLLM 或 KEDA 内置算法。阈值必须结合后续突发实验复核。*

### 1. 0.5B 模型的并发扫描

先固定一个副本，排除伸缩过程对测量的影响。实验在 AKS 上使用一张 T4、vLLM 0.28.0 和 Qwen2.5-0.5B-Instruct。流式请求的 `max_tokens` 设为 512，每档持续 30 秒。运行中请求数和生成吞吐取自压测中段的引擎采样，P50、P95 取自客户端完整请求耗时。

| 客户端并发 | 采样时 running | 生成吞吐（Token/s） | 总耗时 P50 | 总耗时 P95 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 1,171 | 3.5 s | 6.2 s |
| 32 | 31 | 2,538 | 5.5 s | 6.2 s |
| 64 | 64 | 3,943 | 8.1 s | 9.1 s |
| 128 | 128 | 2,955 | 12.2 s | 13.6 s |
| 256 | 256 | 4,336 | 20.0 s | 20.0 s |

从 32 到 64 并发，吞吐仍有明显增长。继续到 128，并发翻倍，采样吞吐反而下降，总耗时中位数已经超过 12 秒。到 256 时，吞吐比 64 并发只高约 10%，请求耗时却接近客户端的 20 秒超时边界。最后一档的尾部时延受测量工具限制，不能据此断定慢请求都能在 20 秒内完成。

假设这类请求希望把总耗时中位数控制在 10 秒左右，64 是这次扫描中满足要求的最高一档。准确边界可能落在 64 和 128 之间。考虑到启动副本需要时间，先取 64 的 75%，把每副本运行中请求数目标设为 **48**。预留四分之一是一次工程取值，负载增长越快、实例准备越慢，这份余量就越可能不足。

### 2. 7B AWQ 模型需要重新测量

把同一个 48 用到 Qwen2.5-7B-Instruct-AWQ 上，意味着单个副本要到接近 48 个运行中请求时才开始考虑扩容。为判断这个目标是否合适，保持单张 T4 和 512 个输出 Token 的上限，重新测量客户端首块时间和聚合吞吐。

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/caf17315c8cf3122cf77.svg" alt="7B AWQ 模型从 8 到 64 并发的首 Token 延迟与估算吞吐" loading="lazy"><figcaption>7B AWQ 模型从 8 到 64 并发的首 Token 延迟与估算吞吐</figcaption></figure>

*图 3　低并发两档经过端口转发，高并发两档改由集群内压测任务发起。吞吐按成功请求数 × 512 ÷ 时长估算，提前结束的请求会使估计偏高。*

在 8 并发时，GPU 利用率已经达到 100%。从 16 增加到 64 并发，估算吞吐从约 443 增至 748 Token/s，首块时间中位数却从 0.38 秒增长到 1.33 秒，约为原来的 3.5 倍。单看 GPU 利用率，很难区分这几档负载。只看总吞吐，又容易忽略单条流正在变慢。

高并发时端口转发曾出现连接重置，因此后两档改用集群内任务。只比较发压路径相同的 32 和 64 两档，首块时间中位数也从 0.69 秒升到 1.33 秒。基于这组观测，选择 16 并发作为较保守的参考点，沿用相同的余量，得到每副本目标 **12**。

这两组结果分别以完整请求耗时和首块延迟作为主要约束，模型规模和精度也不同。48 与 12 适合用作各自配置的起始参数。若线上请求换成长上下文、输出长度明显增加，或前缀缓存命中率改变，都应按新的流量分布重测。

把两种模型的标定过程放在一起，可以看出阈值 48 与 12 的来历。

| 模型 | 参考负载 | 主要判断依据 | 参考负载保留比例 | 单副本目标 |
| --- | ---: | --- | ---: | ---: |
| Qwen2.5-0.5B-Instruct | 64 并发 | 本次扫描中完整请求耗时 P50 约 8.1 s | 75% | 48 |
| Qwen2.5-7B-Instruct-AWQ | 16 并发 | 首块延迟变化与吞吐增长的折中 | 75% | 12 |

75% 表示采用参考负载的四分之三，不是 HPA 的默认容差，也不是 GPU 利用率目标。两组实验的响应测量口径不同，因此不宜据此直接横向比较模型的延迟能力。

### 3. 把容量目标写进 ScaledObject

下面给出 0.5B 服务的伸缩配置。实验用两个副本为上限，保留一个常驻实例。示例将监控地址和 API 组替换为通用名称，并显式写出平均值目标和空结果处理方式。

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: qwen-service-vllm-queue
  namespace: default
spec:
  scaleTargetRef:
    apiVersion: serving.example.com/v1
    kind: InferenceService
    name: qwen-service
  minReplicaCount: 1
  maxReplicaCount: 2
  triggers:
    - type: prometheus
      metricType: AverageValue
      metadata:
        serverAddress: http://prometheus.monitoring.svc:9090
        query: sum(vllm:num_requests_running{namespace="default",service="qwen-service"})
        threshold: "48"
        ignoreNullValues: "false"
```

100 个运行中请求对应 `ceil(100 / 48) = 3` 个副本，受上限约束，最终写入 2。两个副本都就绪后，若总量仍为 100，平均每个副本承担 50 个请求。48 是容量计算的目标值，既不会拒绝第 49 个请求，也不保证瞬时并发永远低于 48。

部署 7B 模型时，另建一份指向 `qwen7b-service` 的 ScaledObject，同时修改查询中的服务名和阈值。双模型共存时，这两个字段必须一起检查。若查询只按命名空间求和，0.5B 服务的流量也会触发 7B 的扩容。

这里的 `AverageValue` 与 `sum` 必须成对理解：Prometheus 返回服务总量，HPA 按单副本目标计算容量。如果先在查询里除以 Pod 数，再让 HPA 按平均值目标计算，就会重复归一化。名称 `qwen-service-vllm-queue` 沿用原示例；实际触发条件已经是 running 指标，工程中可按实际清单统一命名，避免把名称误解为 waiting 语义。

容量上限同样需要按业务解释。如果每副本目标为 48、最多只有 2 个副本，那么理想均衡状态下的目标总量约为 96；它不是拒绝请求的硬限制。持续超过该容量时，仍须依靠网关限流、排队、更多 GPU 或其他容量管理措施。

## 六、伸缩闭环验证：为什么 HPA 已扩容，用户仍然在等待

### 1. 用同一档负载复测触发条件

对 0.5B 服务维持 100 个并发请求，分别观察等待数和运行数两种触发配置。两轮中 GPU 利用率都达到 100%，等待数都维持在零附近。

| 触发依据 | 负载期观测 | 副本决策 |
| --- | --- | --- |
| 每副本等待请求目标为 1 | 26 个采样点中，running 约 99～100，waiting 为 0 | 期望值始终为 1 |
| 每副本运行中请求目标为 48 | running 约 100，waiting 仍为 0 | 负载升高约 15～25 秒后，期望值从 1 变为 2 |

这个对照说明，原先的遗漏发生在指标选择阶段。把抓取周期从 15 秒缩短到 5 秒，只会更频繁地观测到同一个零值。

### 2. 期望副本变为 2 之后的 150 秒

另一次实验用 64 并发持续请求 7B 服务，集群里已经有第二张可用的 T4。运行中的请求数在 57 到 64 之间，明显高于单副本目标 12。对照 InferenceService 和 Deployment，两个状态变化之间相隔了两分半钟。

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/43b8da304938bc70af96.svg" alt="15 点 09 分 22 秒期望副本变为两个，15 点 11 分 52 秒就绪副本才达到两个" loading="lazy"><figcaption>15 点 09 分 22 秒期望副本变为两个，15 点 11 分 52 秒就绪副本才达到两个</figcaption></figure>

*图 4　7B AWQ 实验中，从 CR 的期望副本数变化到 Deployment 报告第二个就绪副本相隔 150 秒。起点已经在伸缩决策之后。*

为了定位时间花在哪里，另一次在镜像已缓存的节点上对两个模型做了启动分段计时。

| 计时区间 | 0.5B | 7B AWQ |
| --- | ---: | ---: |
| 容器启动至权重下载完成 | 8.9 s | 33.2 s |
| 模型权重加载 | 12.6 s | 38.9 s |
| 引擎初始化，含编译、KV Cache 准备与预热 | 34.7 s | 52.5 s |
| Pod 创建至就绪，含其余启动步骤与探针等待 | 114 s | 153 s |

最后一行是端到端观测，前三行只覆盖其中几个阶段。7B 权重约为 5.19 GiB，镜像已经在本地时，权重下载和加载仍占了相当长的时间。即使把 HPA 再调快几秒，新增实例也赶不上一轮只有一分钟的请求突发。

如果节点上连镜像都没有，时间分布又会改变。0.5B 的另一组对照中，新节点直接拉取约 8.6 GB 的镜像，从调度成功到 Ready 用了 4 分 28 秒。提前通过 DaemonSet 拉取镜像后，再创建业务 Pod，同一段时间降至 1 分 56 秒，缩短约 57%。预拉把约两分半钟的下载提前了。若节点也要临时创建，仍须把节点供给和预拉本身计入用户等待的总时间。

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/c3329e55a6ef51f1ed7e.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

*分段图说明测量边界，不能把不同实验的阶段时长直接相加为某一次完整时间线。*

### 3. 当 Pod 等不到 GPU

在只有一张 T4 的节点池里把期望值调成 2，第二个 Pod 会停在 Pending，调度事件出现 `Insufficient nvidia.com/gpu`。此时 HPA 和 Operator 都已经完成了各自的写入，继续降低伸缩阈值只会产生更多待调度的 Pod。

```bash
kubectl -n default get inferenceservices,deployments,pods -o wide
kubectl -n default get events --field-selector reason=FailedScheduling
kubectl -n default get endpoints qwen-service -o yaml
```

在具备自动扩容能力的 GPU 节点池中，另一次 96 并发复测先观察到 HPA 期望值从 1 变为 2，接着出现 `TriggeredScaleUp`，节点数从 1 增加到 2，第二个 vLLM Pod 最终就绪。此前也遇到过新节点加入后无法正常创建 Pod 网络的情况。节点显示 Ready 后，还要确认 Pod 能拿到地址、Prometheus 能跨节点抓取、网关能访问新增后端。

如果启用了节点自动扩缩容，工作负载扩容与节点扩容就会串成两条相互关联的控制循环。HPA 不直接购买或创建 GPU 节点，而是产生需要更多 Pod 的期望；节点伸缩器再评估这些待调度 Pod 是否能通过扩展允许的节点组来满足。

<figure><img src="../../media/kubernetes/vllm-operator-autoscaling/dcb5064dbf459f04d2b5.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

*这是资源不足时的逻辑路径；真实实验中的节点供给、GPU 可分配资源注册、网络准备和 Pod 初始化均需要分别观测。*

### 4. 指标中断与缩到零

一次暂停 Prometheus 的演练中，HPA 显示 `<unknown>/48`，`ScalingActive=False`，原因是 `FailedGetExternalMetric`。当时服务维持一个副本，恢复 Prometheus 后约两分半钟重新拿到有效数值。另一次实际压测遇到 Prometheus 启动时重放 WAL 超过内存限制，结果同样是负载已经上升，伸缩所需的指标却不可用。

业务请求不经过 Prometheus，监控中断时已有实例仍可以响应。因此除了观察接口错误率，还需要观察指标新鲜度、抓取目标数和 HPA 的取值状态。若仅部分副本失去采集，剩余序列的 `sum` 仍能给出一个看起来正常的数字，`ignoreNullValues` 也识别不了这类漏算。

本方案保持至少一个副本还有一个原因。缩到零后，所有 vLLM 进程都已退出，下一次到达网关的请求无法改变引擎内的 running 指标。若需要从零唤醒，可以让常驻网关或外部队列记录尚未分配的需求，同时设计请求等待、超时与重试。此时必须解决首批请求能否承受冷启动时间的问题。

## 七、容量收益验证：稳态吞吐与突发体验是两个问题

### 1. 固定副本数，测量稳态收益

要判断第二张 GPU 带来了多少容量，可以先避开冷启动时间，分别固定 1 到 4 个就绪副本。下面使用 0.5B 模型，每个副本独占一张 T4，网关随机选择后端，客户端保持 192 并发，`max_tokens=128`，每档压测 120 秒。

| 副本数 | 完成请求速率（RPS） | 新增一张卡带来的 RPS | 首块延迟 P95 | 总耗时 P95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 66.8 | — | 131 ms | 3.894 s |
| 2 | 114.1 | +47.3 | 105 ms | 2.848 s |
| 3 | 146.1 | +32.0 | 96 ms | 1.907 s |
| 4 | 约 166 | 约 +20 | 92 ms | 1.734 s |

四档均未记录请求错误。第二张卡把完成速率提高约 71%，第四张卡在三张的基础上只提高约 14%。若用 `RPS(r) / (r × RPS(1))` 衡量相同总并发下的单卡相对效率，双副本约为 85%，四副本约为 62%。

这里固定的是客户端并发。每个请求完成后，客户端才能发起下一个请求。随着副本增多，每张卡分到的并发减少，批处理效率、网关和客户端开销都会影响结果。这张表可以用来评估该负载下增加一张卡的收益，尚不足以推断四张卡能达到的最大吞吐。

用单副本吞吐作为参照，可以进一步得到相同总并发条件下的相对收益：

| 副本数 | 相对单副本吞吐倍数 | 相对线性效率（约） |
| ---: | ---: | ---: |
| 1 | 1.00× | 100% |
| 2 | 1.71× | 85% |
| 3 | 2.19× | 73% |
| 4 | 2.49× | 62% |

这些是由上一张实测表计算出的派生值，不是新的压测结果。固定总并发意味着各副本分到的负载发生变化，所以这里的效率不能直接解释为 GPU 本身的效率，也不能用于推断固定单卡并发下的最大集群吞吐。

### 2. 固定突发流量，测量常驻容量

线上更关心的是突发开始后的第一分钟。再以 0.5B 做一组 192 并发、持续 180 秒的实验，这次将 `max_tokens` 调为 64，并把首分钟首块延迟 P95 低于 100 毫秒作为目标。

| 起始配置 | 首分钟首块延迟 P95 | 首分钟错误数 | 全程 RPS |
| --- | ---: | ---: | ---: |
| 固定 1 个副本 | 150.3 ms | 178 | 103.5 |
| 最小 1 个，允许自动扩容 | 139.9 ms | 216 | 124.3 |
| 最小 2 个 | 99.5 ms | 0 | 181.3 |
| 最小 4 个 | 107.6 ms | 0 | 247.8 |

从一个常驻副本起步时，第二个副本约在第 130 秒才就绪，之后首块延迟 P95 降到约 90 毫秒。若只观察后半段，弹性策略似乎已经满足要求。但在第一分钟内，新增容量还没能接收请求，客户端已经遭遇了 216 次错误。

两个常驻副本在这一轮以 99.5 毫秒刚好达到目标。四个副本取得最高吞吐，但首分钟仍出现尾延迟尖峰。这组数据支持把两个常驻副本作为该流量条件下的起始方案。99.5 毫秒距离目标只有 0.5 毫秒，要据此承诺稳定达标，还需要重复突发实验，观察不同请求长度和连接复用条件下的波动。

回到开头的 100 并发。运行中请求数让系统看到了等待队列尚未体现的压力，Scale 接口让 HPA 的决定得以沿着 Operator 传递到 Deployment。真正决定第一分钟体验的，却是流量到来时已经有多少实例能接收请求。规划容量时，可以先用单副本曲线确定每张卡能承受的工作量，再用突发持续时间和新增副本的准备时间，决定其中多少容量需要提前就绪。

## 八、工程落地：把容量目标、可用性与排查证据统一起来

### 1. 先明确三种时间尺度

| 时间尺度 | 需要测量什么 | 对设计的影响 |
| --- | --- | --- |
| 单次请求 | TTFT、TPOT、完整响应耗时、错误率 | 决定用户体验约束 |
| 扩容决策 | 指标采样到目标副本变化的时间 | 判断伸缩信号和策略是否及时 |
| 容量准备 | 目标副本变化到新实例可用的时间 | 决定需要提前准备多少热容量 |

当突发负载的持续时间短于新增容量的准备时间时，单纯把 HPA 的同步或采样周期调得更快，并不能解决第一批请求的延迟问题。这类负载往往更依赖常驻容量和请求保护机制。对持续更久的负载，自动扩容则有机会在后半段缓解压力。

### 2. 依据本次实验形成可复用的设计流程

先固定单副本，使用代表性的输入输出长度和并发测量容量曲线；然后选择满足体验目标的参考负载，保留工程余量，配置 `AverageValue` 目标。再测量镜像、模型、引擎与探针的启动过程，使用真实突发流量判断最低副本数是否足够。最后通过固定副本实验、持续负载和故障注入分别验证吞吐收益、伸缩正确性和信号异常行为。

这一流程中，48、12 和至少两个常驻副本都是原实验环境下的结果或候选决策，而不是可以直接套用的通用配置。更换模型、GPU、请求分布或路由方式后，应重新验证。

### 3. 从用户请求一直查到第一个异常环节

| 环节 | 观察什么 | 典型异常 | 原稿中的对应证据 |
| --- | --- | --- | --- |
| 负载信号 | running / waiting、每 Pod 分布、TTFT | waiting 为 0 但延迟变差 | 100 并发对照 |
| 监控采集 | Targets、原始 PromQL、样本完整性 | `<unknown>` 或总量漏算 | Prometheus 中断、WAL 内存问题 |
| 容量决策 | HPA 当前指标、目标、Conditions | selector 缺失、达到 maxReplicaCount | E5 修复与阈值实验 |
| 声明传递 | CR `/scale`、Deployment.spec.replicas | 写入链断开或控制器互相覆盖 | HPA 目标选择设计 |
| 资源准备 | Pod Events、GPU 节点、容器日志 | Pending、镜像或模型准备慢 | 节点伸缩与冷启动计时 |
| 实际服务 | Ready、Endpoints、网关分配及客户端延迟 | 新副本已就绪但未分到新请求 | 固定副本与突发对照 |

```bash
# 示例：先对照伸缩状态与工作负载，再看待调度事件和后端地址
kubectl -n default get scaledobject,hpa
kubectl -n default describe hpa
kubectl get --raw /apis/serving.example.com/v1/namespaces/default/inferenceservices/qwen-service/scale
kubectl -n default get inferenceservice,deploy,pods -o wide
kubectl -n default get events --field-selector reason=FailedScheduling
kubectl -n default get endpoints qwen-service -o yaml
```

### 4. 结论

这组实践的关键不是让 HPA 能够把 `replicas` 从 1 改成 2，而是把推理负载、容量决策、工作负载状态和实际体验连接起来：**正确的指标能触发决策，明确的字段归属能落实决策，足够的 GPU 与就绪时间才能把决策变成真实容量。**

对于大模型推理，稳态吞吐决定长期资源效率，启动延迟与常驻容量决定突发流量能否及时得到服务。两方面必须独立测量，再共同决定伸缩策略。

## 参考资料

- 服务与实例　[Deployment 更新策略](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) · [容器探针](https://kubernetes.io/docs/concepts/configuration/liveness-readiness-startup-probes/) · [GPU 调度](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)
- 扩缩容　[HPA 算法](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) · [CRD 子资源](https://kubernetes.io/docs/tasks/extend-kubernetes/custom-resources/custom-resource-definitions/) · [KEDA Prometheus Scaler](https://keda.sh/docs/2.18/scalers/prometheus/)
- 监控　[Prometheus Operator API](https://prometheus-operator.dev/docs/api-reference/api/) · [vLLM 运行指标](https://docs.vllm.ai/en/stable/usage/metrics/)
