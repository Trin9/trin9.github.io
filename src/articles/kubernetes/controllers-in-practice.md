---
title: Kubernetes 控制器机制与实战：从 Reconcile 到 vLLM 自动扩缩容
date: 2026-12-10
description: 从 Deployment 补 Pod 讲起，沿 client-go 和 Operator 走到 HPA、KEDA 与
  Prometheus，最后用 vLLM 实测串起整条链路。
tags:
  - kubernetes
  - controller
  - client-go
  - operator
  - autoscaling
  - prometheus
  - observability
sourceId: c5be61317c4007ebb71f8440cb654d004bc6ec7db80150b6c6eb58f15c04e7d5
---

删除一个受 Deployment 管理的 Pod，Kubernetes 会自动补建一个新的 Pod；业务负载增加时，HPA 则可能将期望副本数从 3 调整到 5。虽然结果都是增加 Pod，但背后的决策并不相同：前者是在**维持既定的期望状态**，后者是在**根据负载重新计算期望状态**。

理解这一区别，是理解 Kubernetes Controller、Operator 和自动扩缩容机制的起点。本文先从控制循环及 API 约定讲起，逐步深入 client-go、Operator 的实现，再将 Prometheus、KEDA、HPA 与 vLLM 推理服务串联起来，最后通过实际项目的实验记录说明如何定位问题。

> **阅读说明**：本文合并整理了《Kubernetes 控制器笔记》和《Kubernetes Controller 实战笔记》。实验数据、项目实现细节和参考链接均沿用原稿，未重新运行实验或逐一访问外部仓库。涉及版本、集群配置及项目行为的描述，应与实际部署环境核对。所有图示为逻辑示意，PlantUML 代码块可在支持该格式的 Markdown 编辑器中渲染；本次未执行逐图渲染验证。

## 0. 全景架构：从声明式 API 到自动扩缩容

假设有一个推理服务 `qwen-service`，现在只有 1 个副本。Prometheus 刚采到一个新值，显示服务正在处理的请求增加了。

| 环节 | 谁在工作 | 给下一步的结果 |
| --- | --- | --- |
| 看见负载 | vLLM 暴露 `/metrics`，Prometheus 定期抓取 | 一段可以用 PromQL 查询的时序数据 |
| 算该要几个副本 | KEDA 把查询结果接到外部指标 API，HPA 计算 | 把目标的 `/scale` 写成 2 |
| 把数字变成工作负载 | 此例的目标是 `InferenceService`，业务 Operator 同步其副本数到 Deployment | `Deployment.spec.replicas: 2` |
| 补齐并启动 Pod | Deployment 调整 ReplicaSet，ReplicaSet 创建 Pod，Scheduler 和 kubelet 接力 | 新 Pod 调度、加载模型，通过就绪探针后开始接流量 |

还有一条平时不太显眼的配置链：Prometheus Operator 根据 `ServiceMonitor` 生成采集配置，KEDA Operator 根据 `ScaledObject` 生成 HPA。配置建好之后，每一轮采样和扩缩容还会继续运行。后面几章分别拆开这两种过程。

<figure><img src="../../media/kubernetes/controllers-in-practice/ce959517939d57271aea.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

图中可区分三个层次：监控系统提供观测值，自动伸缩控制器决定需要多少副本，工作负载控制器与节点组件将副本数落实为实际可用的服务容量。后面的章节将按这个顺序展开。

## 1. Controller 原理与 Kubernetes API 约定

> **本章要点。** 控制器反复读取对象的声明和现状，并在发现差距时做一点修正。各控制器仅协调自身负责的状态与资源。

### 1.1 控制循环：从 `kubectl apply` 到 3 个 Ready Pod

提交一份指定 `replicas: 3` 的 Deployment 后，API Server 先保存对象。`kubectl apply` 成功的那一刻，3 个 Pod 可能一个都还没启动。接下来发生的是几件独立的事：

1. **Deployment Controller** 按 Deployment 的 Pod 模板管理 ReplicaSet。新建时会建立对应的 ReplicaSet，改镜像时则可能让新旧两个 ReplicaSet 在一段时间内并存，逐步换过去。
2. **ReplicaSet Controller** 发现自己管理的 Pod 数量不够，向 API Server 创建缺少的 Pod；后来其中一个被删了，它再次算出缺 1 个，于是补 1 个。
3. **Scheduler** 为新 Pod 选节点，**kubelet** 在相应节点启动容器。应用还得通过就绪探针。对 vLLM 而言，启动容器、模型加载完成和可以接请求是三个时刻。

这个反复观察和修正的过程叫**控制循环**。写控制器时，针对一个对象处理一轮的逻辑通常叫 **Reconcile（协调）**。一次协调可能只做完「提交创建请求」。创建结果、调度和就绪会在后续被分别观察到。一轮结束时看见 `spec.replicas: 3`、`readyReplicas: 2`，先去看第三个 Pod 走到了哪一步。

<figure><img src="../../media/kubernetes/controllers-in-practice/eb0f5302ce041300cc91.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

关键在于：API Server 持久化的是声明和观测状态，而不是等待整个工作负载启动以后才返回。不同控制循环以 API 对象为协作媒介，逐步使实际状态向期望状态收敛。

### 1.2 API 对象的标准字段：`spec`、`status` 与版本

| 字段 | 读这个字段时在问什么 | 例子 |
| --- | --- | --- |
| `spec` | 想要什么？ | 希望有 3 个副本，使用指定的镜像 |
| `status` | 控制器上次观察到了什么？ | 2 个副本 Ready |
| `status.conditions` | 各项能力分别是什么状态，原因是什么？ | 一部分 Pod 能接流量，整体还在更新 |
| `metadata.generation` | 当前是第几代期望配置？ | 修改 Deployment 的 Pod 模板后代数增加。哪些更新会递增取决于资源 |
| `observedGeneration` | 本次状态是看着哪一代配置算出来的？ | 当前第 7 代，条件仍写第 6 代，说明这条条件还没反映新配置 |
| `metadata.resourceVersion` | 这是 API 给这个对象的哪个版本？ | Watch 据此续接，用旧版本更新可能遇到 `409 Conflict` |

一个推理服务想要 3 个副本，已经有 1 个能接流量时，项目里的 `Available=True` 和 `Ready=False` 可以同时成立。Pod 崩溃时还可能同时出现项目定义的 `Degraded=True`。`Available` 回答「至少有可用容量吗」，`Ready` 回答「期望副本是否都已就绪」。读别的资源时，要按那个资源对条件的定义解释 `True`、`False` 和 `Unknown`。`resourceVersion` 是 API 提供的不透明值，直接传回 API 即可。

### 1.3 Reconcile 的设计原则：幂等与状态驱动

设想控制器创建 Deployment 的请求已经成功，返回响应前却断了网。下一轮它会再接到这个 `namespace/name`。如果每次一进函数就「创建一个新 Deployment」，超时一次就可能多出一份。用同一个稳定名称先读再比较，就能识别哪部分已办完、哪部分还缺。遇到并发创建返回 `AlreadyExists`，下轮重新读取即可。这就是**幂等**在控制器里的用法。

事件有时会聚在一起到达。比如 Pod 先变为 NotReady、很快又恢复，Reconcile 真正开始时，它可能已经 Ready 了。**事件负责提醒，当前读到的对象负责告诉你接下来做什么。** 对外部系统也一样。建云资源、提交备份这类副作用，需要能按稳定标识查询结果，或用外部 API 支持的幂等键重试。

<figure><img src="../../media/kubernetes/controllers-in-practice/149c8fe90b937c60689f.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

## 2. client-go 实现：从 List/Watch 到 Reconcile

> **本章要点。** 一路负责把 Kubernetes 对象同步到进程内缓存，另一路将待处理对象的键交给 worker。缓存和工作队列都在控制器进程里。

### 2.1 API 客户端与本地缓存

直接写 Go 程序访问 Kubernetes 时，先要有 API 地址、身份凭据和权限。开发机通常用 kubeconfig，集群里的 Operator 通常用 Pod 的 ServiceAccount。`client-go` 提供客户端和构建控制器用的基础组件。已知 Go 类型的资源可以使用 typed client，例如 `clientset.AppsV1().Deployments(ns)`，自定义资源也可以生成对应的 typed client。若资源类型需要在运行时确定，则可以使用 dynamic client，按 GVR 获取 `unstructured.Unstructured`。

| 概念 | 含义 | Deployment 示例 |
| --- | --- | --- |
| GVK | Group、Version、Kind，标识对象类型 | `apps/v1, Kind=Deployment` |
| GVR | Group、Version、Resource，标识 API 资源路径 | `apps/v1/deployments` |

如果有 10 个 worker 都要关心 Deployment，没必要各自轮询整个命名空间。常见做法是让 **Reflector** 用 List 建起初始视图，再 Watch 后续变化。**SharedInformer** 把对象更新到本地带索引的缓存（Indexer），并通知注册过的 handler。**Lister** 提供从这份缓存查对象的接口。依赖缓存的 worker 通常先等 `WaitForCacheSync` 成功，再开始工作。

<figure><img src="../../media/kubernetes/controllers-in-practice/d5bd1492d9651b025b02.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

### 2.2 Informer 与 Workqueue：两种队列的职责

| 位置 | 放的是什么 | 接下来发生什么 |
| --- | --- | --- |
| Informer 内部（经典实现常见 `DeltaFIFO`） | 一批对象变化，比如某个 Deployment 被更新 | 更新索引缓存，再分发通知 |
| 控制器的 Workqueue | 待协调对象的键，比如 `default/qwen-service` | worker 取出键，读对象，算一轮，按结果决定是否再排队 |

举个例子。`qwen-service` 对应的 Deployment 变了 5 次，handler 可以把这 5 个通知都映射成同一个 InferenceService 键。工作队列会合并尚待处理的重复键。在处理过程中它若再次被标记为待处理，完成这一轮后还能再处理。不同键可以交给不同 worker。在官方 `sample-controller` 里，可以沿着 `enqueueFoo`、`handleObject`、`processNextWorkItem` 和 `syncHandler` 跟一遍。处理失败用 `AddRateLimited` 限速重试，成功用 `Forget` 清掉失败次数，`Done` 则标记这一轮处理完成。

<figure><img src="../../media/kubernetes/controllers-in-practice/f5cbd5f26577be18f4ec.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

### 2.3 Watch 恢复、Resync 与缓存一致性

- **Watch 断线。** Reflector 会尝试续接。服务端如果已经没有所需的历史版本，例如返回 `410 Gone`，客户端需要重建视图。部分版本也支持用带初始事件的 Watch 建立视图。
- **Informer Resync。** 它可以重新向 handler 通知缓存里已有对象，给处理逻辑一个重新检查的机会。这一步本身只用已有缓存。更新缓存依靠 List/Watch 这条链。
- **`RequeueAfter`。** 控制器可以为某个对象约定下一次回查时间，例如每 30 秒看一次外部模型任务是否完成。一个对象自己的定时任务，用它比较直接。
- **刚写入又读到旧值。** controller-runtime 的 Manager 默认 Client 通常从缓存读、向 API Server 写，两步之间 Watch 还可能没追上。可以让下一轮继续观察，确实需要绕过缓存时用 `mgr.GetAPIReader()`。遇到并发更新冲突，重新读最新对象并计算改动。直接操作 Informer 缓存对象时，先用 `DeepCopy` 再修改。

<figure><img src="../../media/kubernetes/controllers-in-practice/7c17830573817a7636f7.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

## 3. Operator 实现：将领域知识转化为声明式 API

> **本章要点。** CRD 让集群接受一种新资源，CR 写用户的意图，Operator 随后持续处理部署、更新、状态和清理。

### 3.1 CRD、CR 与 Operator 的关系

| 名称 | 在推理服务里是什么 | 当场能看到什么 |
| --- | --- | --- |
| CRD（CustomResourceDefinition） | 注册 `serving.trin.io/v1` 的 `InferenceService`，定义字段及校验规则 | API Server 开始识别这一种资源 |
| CR（Custom Resource） | 名叫 `qwen-service` 的 InferenceService，写模型、资源规格、希望的副本数 | `kubectl get inferenceservice` 能看到实例 |
| Operator | 把模型和 GPU 规格转换成实际资源的程序 | 看到对应的 Deployment、Service，以及 CR 的状态回报 |

只有 CRD 时，API Server 已经能接受合法的 CR。等 Operator 运行并拿到正确权限后，声明才会逐步变成真实工作负载。数据库 Operator 也用这套做法，只是领域规则换成建库、备份、恢复、主从切换等。遇到多组件安装、跨资源约束或应用特有的升级顺序，Operator 的价值就在于把这些步骤反复执行到目标状态。

<figure><img src="../../media/kubernetes/controllers-in-practice/0938bab6bcc1088f4f76.svg" alt="PlantUML 图 7" loading="lazy"><figcaption>PlantUML 图 7</figcaption></figure>

### 3.2 client-go、controller-runtime 与 Kubebuilder

| 名字 | 负责的事 | 看代码从哪入手 |
| --- | --- | --- |
| `client-go` | 访问 API，提供 cache、Informer、Workqueue 等组件 | Kubernetes `sample-controller` 直接使用这些组件 |
| `controller-runtime` | 把 Manager、缓存、Client、Watch、队列和 Reconciler 拼起来 | `SetupWithManager`、`Reconcile(ctx, req)` |
| Kubebuilder | 生成项目骨架，借助 `controller-gen` 生成 CRD、RBAC 和 Go 辅助代码 | `api/`、`internal/controller/`、`config/` |

`For(&InferenceService{})` 告诉框架，主资源变化时安排一轮协调。`Owns(&Deployment{})` 和 `Owns(&Service{})` 把受控子资源的变化映射回 owner，子资源变化也能唤起主资源的 Reconcile。另一个团队维护的 ConfigMap 也可能影响服务，可用 `Watches` 加映射函数找出受影响的 CR。集群里还要给 Operator 的 ServiceAccount 配好 RBAC，包括它要观察的资源、要写的子资源，以及 `inferenceservices/status` 等子资源权限。

项目中的 Watch 注册逻辑可以抽象为下面的 Go 代码（示意，并非完整源码）：

```go
return ctrl.NewControllerManagedBy(mgr).
    For(&servingv1.InferenceService{}).
    Owns(&appsv1.Deployment{}).
    Owns(&corev1.Service{}).
    Complete(r)
```

Manager 负责组织这些组件并启动控制器。部署多个 Manager 副本时，可通过 leader election 让同组控制器由一个 leader 执行；这并不免除 Reconcile 对重试和 leader 切换的处理要求。

### 3.3 Reconcile 的实现与资源生命周期

1. **读主对象。** 通过请求里的命名空间和名字查 CR。若已不存在，这轮可以结束。若对象有 `deletionTimestamp`，进入删除分支。
2. **补齐受控资源。** 按 CR 造出期望的 Deployment 和 Service，用稳定名称查找现有对象，仅修正自己负责的字段。给受控子资源设置 `ownerReferences`。在 aieng 项目里，CR 中更新模型配置或副本数，最终会在这里反映到 Deployment。
3. **回填观测。** 读 Deployment 和 Pod 的状态，更新 CR 的 `/status`。比如期望 2 个副本而只有一个 Ready，就回填观察到的副本数，留下条件和原因。仅在状态有变化时写，可以减少自身状态更新引起的重复协调。
4. **结束或约下次。** controller-runtime 中，成功且不需主动回查时返回空结果。暂时失败返回 `error`，触发限速重试。需要定时看进展时返回 `RequeueAfter`。项目中确实有 30 秒回查，用来补充对子资源变更的观察。

<figure><img src="../../media/kubernetes/controllers-in-practice/766c60a32fae30706218.svg" alt="PlantUML 图 8" loading="lazy"><figcaption>PlantUML 图 8</figcaption></figure>

**OwnerReference 和 Finalizer 解决两个不同的删除问题。** OwnerReference 告诉垃圾收集器「这个 Deployment 属于哪个 CR」，便于级联清理。Finalizer 让带删除时间戳的 CR 先留在 API 里，给控制器时间清理外部依赖，比如释放云资源。清理成功后才移除自己的 finalizer，期间重试也要安全。资源停在 `Terminating` 时，可以从 `deletionTimestamp`、`finalizers` 和负责控制器的日志查起。

如果只是要在对象提交时填默认值或校验字段，CRD Schema 和 admission webhook 就能解决相应问题。上面这种几分钟后仍要观察、继续修正的工作，落在 Reconcile 里。

## 4. 指标采集：Prometheus 与 Prometheus Operator

> **本章要点。** Prometheus Operator 把监控声明变成可运行的配置。Prometheus 进程自己做服务发现、拉取指标、存储样本并计算规则。

### 4.1 组件职责与监控资源

| 名字 | 负责什么 |
| --- | --- |
| Prometheus | 定期发 HTTP 请求拉取指标，保存时间序列，支持 PromQL 查询，评估采集实例选中的规则 |
| Prometheus Operator | 观察监控 CR，维护 Prometheus、Alertmanager 对应的工作负载及配置 |
| `kube-prometheus-stack` | 一套 Helm Chart，把 Operator、Prometheus、配套规则与仪表盘，以及按配置启用的 Grafana、Alertmanager、exporter 等装起来 |
| Alertmanager / Grafana | 前者处理告警的分组、抑制和路由，后者查询数据源并展示图表 |

看到 `kind: Prometheus`，读的是 Kubernetes 里的一个 CR。它声明要运行怎样的 Prometheus，以及选哪些采集配置。Operator 通常维护相应的 StatefulSet 和生成的配置。普通 Prometheus 可以直接读 `prometheus.yml` 和 `scrape_configs`。装了 `kube-prometheus-stack` 后，常见工作流是通过 Chart values 配置 Prometheus CR，再用监控资源声明要采哪些服务。

项目的 Copilot 记录里有个实际踩坑。想修改抓取间隔时，基础 `prometheus` Chart 的入口是 `server.global.scrape_interval`，作为子 Chart 时外面可能还有依赖名或别名这一层。`kube-prometheus-stack` 则在 `prometheus.prometheusSpec` 下配置 Prometheus CR。原稿记录的当前项目以它作为 `helm/monitoring-stack/Chart.yaml` 的依赖，因此父 Chart 的配置路径为 `kube-prometheus-stack.prometheus.prometheusSpec`。项目还显式关闭了 ServiceMonitor 的 Helm release 标签回退，并将 Monitor 及命名空间选择器设为 `{}`。拿不准安装了哪套时，先核对 Chart 依赖、Helm 渲染结果以及运行中实际生效的配置。

Helm 负责安装与升级，Operator 则在安装后持续协调监控资源。

| 监控 CR | 声明的内容 |
| --- | --- |
| `Prometheus` | 实例设置和要采用的 Monitor、规则选择器 |
| `ServiceMonitor` | 经由 Service 发现采集端点，配置端口名、路径、间隔等 |
| `PodMonitor` | 直接挑选 Pod 作为采集对象，适合没有 Service 的场景 |
| `PrometheusRule` | 记录规则和告警规则 |
| `Alertmanager` / `AlertmanagerConfig` | Alertmanager 实例，以及受选择的告警路由和接收配置 |

### 4.2 ServiceMonitor 的三层选择器与端点发现

<figure><img src="../../media/kubernetes/controllers-in-practice/f80bda88e8883ecd44ba.svg" alt="PlantUML 图 9" loading="lazy"><figcaption>PlantUML 图 9</figcaption></figure>

顺着图看，每层比较的标签属于不同对象：

1. **Prometheus CR 挑 Monitor。** `serviceMonitorSelector` 匹配 Monitor 自己的 `metadata.labels`，`serviceMonitorNamespaceSelector` 决定去哪几个命名空间找。用 Helm 安装时，看渲染后正在运行的 CR。Chart 的默认逻辑可能按 release 标签筛选。
2. **Monitor 挑 Service。** `ServiceMonitor.spec.selector` 匹配 **Service 的 `metadata.labels`**。跨命名空间时再看 Monitor 的 `namespaceSelector`。项目用 `serving.trin.io/inferenceservice: qwen-service` 把 Monitor 和推理 Service 对上。
3. **Service 找到端点。** 常见情况下由 `Service.spec.selector` 匹配 Pod 标签，并生成对应的端点信息。`endpoints[].port: http` 指的是 **Service port 名**，再由 Service 的 `targetPort` 对到 Pod 端口。配置被加载后，由 Prometheus 去抓解析出来的端点，即使请求地址最后显示的是 Pod IP，也符合这条链路。

例如，以下是与原稿场景对应的最小 ServiceMonitor 示意（假设匹配的 Service 已存在，且 Prometheus CR 的选择器允许选中该 Monitor）：

```yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: qwen-service
  namespace: default
spec:
  selector:
    matchLabels:
      serving.trin.io/inferenceservice: qwen-service
  endpoints:
    - port: http
      path: /metrics
```

这里没有假设具体抓取间隔，实际周期取决于实例或端点配置。若 Monitor 与 Service 不同命名空间，还需要相应的 `namespaceSelector`。

创建了 Monitor，Prometheus 的 Targets 页面却**没有对应条目**时，先查 Monitor 是否被选中、Service port 名和端点发现。Targets **有条目但显示 DOWN** 时，直接读错误信息，检查访问路径、端口、网络或认证。Target 已 UP 但 PromQL 查不到值，还要看指标是否实际暴露、查询的标签是否存在、当前时间窗里有没有样本。

## 5. HPA 原理：从指标值计算期望副本数

> **本章要点。** HPA 对象保存目标和策略，控制平面的 HPA Controller 定期算出期望副本数。它把数字写到目标的 `/scale`，工作负载控制器接着处理 Pod。

### 5.1 指标 API 与 HPA 配置

`HorizontalPodAutoscaler` 是 Kubernetes 内置 API 资源，支持多指标和扩缩容行为配置时常用 `autoscaling/v2`。它的 `scaleTargetRef` 指向一个可伸缩资源。HPA Controller 通常在 `kube-controller-manager` 中周期运行，官方默认同步周期为 15 秒，集群可调整。

| 指标接口 | 适合提供什么 | 常见提供者 |
| --- | --- | --- |
| `metrics.k8s.io` | Pod 或容器的 CPU、内存用量 | Metrics Server |
| `custom.metrics.k8s.io` | 与 Kubernetes 对象关联的业务指标，例如每个 Pod 的请求速率 | Prometheus Adapter 等 |
| `external.metrics.k8s.io` | 队列长度或服务级聚合值等外部指标 | KEDA Metrics API Server 或其他适配器 |

CPU 的 `Utilization` 用资源 request 当分母。假设目标是平均 CPU 利用率 50%，两个 Pod 都请求了 `500m` CPU，各自实际用了 `400m`，利用率就是 80%。若所需容器缺少 CPU request，这类利用率可能无法计算。这里的 80% 是相对 request，也就是 0.5 核，和节点整机用了多少 CPU 是两个读数。

如果给一个普通的 `Deployment/api` 配这种策略，HPA 对象可以写成下面这样。`scaleTargetRef` 决定写哪里，`metrics` 决定看什么，`minReplicas` 和 `maxReplicas` 给出结果的上下限。

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: api
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: api
  minReplicas: 1
  maxReplicas: 5
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 50
```

### 5.2 副本计算公式与伸缩约束

用基本公式代入刚才的例子：

$$
\text{建议副本数} =
\left\lceil\text{当前副本数}\times
\frac{\text{当前指标值}}{\text{目标指标值}}\right\rceil
=
\left\lceil 2\times\frac{80}{50}\right\rceil = 4
$$

这个式子给的是建议值。比值接近 1 时，有容忍区间吸收小波动。部分 Pod 的指标缺失或尚未 Ready 时，计算也可能变得更保守。若同时看 CPU 和队列，HPA 会分别计算并取最大的建议。若某项指标报错，其余指标只建议缩容，HPA 会跳过那次缩容。最后还有三道约束：

| 配置 | 管什么 | 例子 |
| --- | --- | --- |
| `minReplicas` / `maxReplicas` | 总副本数范围 | 最多 3，即使公式算出 4 也只能扩到 3 |
| `behavior.scaleDown.stabilizationWindowSeconds` | 缩容时回看最近的建议 | 刚从 4 变成建议 2，窗口内仍有 4 的建议，可以先维持 4 |
| `behavior.scaleUp` / `scaleDown` 下的 `policies` | 一段时间内允许增加或减少多少 | 每分钟最多缩 1 个 Pod |

默认缩容稳定窗口通常是 300 秒，能被集群或 HPA 配置覆盖。缩容时会参考窗口内最高的历史建议，实际等待时间取决于这些建议何时离开窗口。

<figure><img src="../../media/kubernetes/controllers-in-practice/756d3aa075c95cbaceca.svg" alt="PlantUML 图 10" loading="lazy"><figcaption>PlantUML 图 10</figcaption></figure>

> 图中是决策逻辑的概括，并非 HPA 源码中各项计算的严格执行顺序；容忍区间与缺失指标处理实际会参与各指标的推荐值计算。

### 5.3 `/scale` 子资源：统一的副本数接口

同样的 HPA 可以作用于 Deployment、StatefulSet，也可以作用于支持伸缩的自定义资源，前提是目标提供统一的 `/scale` 子资源。这个 REST 接口使用 `autoscaling/v1, Kind=Scale` 作为统一视图，包含期望副本数、观测副本数及 Pod 选择器。写入时，API Server 将目标副本数映射回原资源的对应字段；对于 Deployment，就是 `Deployment.spec.replicas`。

aieng 项目的 InferenceService 把映射放在 CRD 的 `spec.versions[]` 对应版本里：

```yaml
subresources:
  status: {}
  scale:
    specReplicasPath: .spec.replicas
    statusReplicasPath: .status.replicas
    labelSelectorPath: .status.selector
```

- `specReplicasPath` 指向期望副本数，HPA 写入的就是这一侧。
- `statusReplicasPath` 指向控制器上报的观测值。这个项目明确使用 Deployment 的 `readyReplicas` 回填，所以新 Pod Pending 时，CR 仍可能显示只有 1 个观测副本。
- `labelSelectorPath` 指向一个序列化后的字符串，例如 `serving.trin.io/inferenceservice=qwen-service`。它告诉 HPA 哪一组 Pod 属于目标。CRD 声明映射后，Operator 还需要把实际 selector 写进 CR 状态。

这里可以把 `kubectl scale` 想成「人手动写一次同一个接口」，把 HPA 想成「按指标持续写这个接口」。后面由谁实际增加 Pod，取决于目标背后的控制器。

<figure><img src="../../media/kubernetes/controllers-in-practice/6993480a442bcdf8aba8.svg" alt="PlantUML 图 11" loading="lazy"><figcaption>PlantUML 图 11</figcaption></figure>

需要特别区分两类选择器：`status.selector` 描述哪些 **Pod 属于该伸缩目标**，Pod 模板中的 `nodeSelector` 则描述 **Pod 可以调度到哪些节点**（例如 `agentpool=t4`）。此外，实际读写 `/scale` 的控制器身份需要相应的 `inferenceservices/scale` RBAC 权限。

## 6. KEDA 原理：事件驱动伸缩与 HPA 协作

> **本章要点。** 一般的 `ScaledObject` 由 KEDA 生成并维护 HPA。KEDA 负责从事件源取数，以及允许缩到零时的激活和休眠。活跃期间的副本计算由 HPA 完成。

### 6.1 组件职责与两个伸缩阶段

假设有个 Worker，读队列处理图片任务。没有任务时可以缩到 0。这个时候没有 Worker Pod，队列本身仍然存在，从队列读 backlog（积压量）就能知道有没有新活。

| 阶段 | 谁做决定 | 依据 |
| --- | --- | --- |
| `0 ↔ 1` | KEDA Operator | 定期检查 scaler 是否活跃。允许缩到零时，在无活动并过了冷却期后回到零 |
| `1 ↔ N` | Kubernetes HPA Controller | 读取 KEDA 通过外部指标 API 提供的值，根据生成的 HPA 里的指标目标、上下限和行为策略算副本 |

对于 Prometheus 等外部 scaler，KEDA Metrics API 将查询结果提供给 HPA；CPU 和内存 scaler 则仍使用 Kubernetes 的 Resource Metrics 路径。

使用 Prometheus scaler 时，`activationThreshold` 主要决定零副本时是否激活（指标严格大于该值时视为活跃）。`threshold` 用来定义工作中每个副本承担多少，取决于 `metricType`。例如外部队列的总积压量为 45 条，目标类型为 `AverageValue`、每副本目标 20 条，简化建议副本就是 $\lceil45/20\rceil=3$。横向伸缩的节奏由生成的 HPA 决定；从零唤醒和缩回零则主要由 KEDA 的 `pollingInterval` 和 `cooldownPeriod`。启用指标缓存时，`pollingInterval` 也关系到供 HPA 读取的缓存更新。`ScaledJob` 则适用于事件驱动地创建 Kubernetes Job，每批任务做完即可退出。

<figure><img src="../../media/kubernetes/controllers-in-practice/a31390a2277ce31bff16.svg" alt="PlantUML 图 12" loading="lazy"><figcaption>PlantUML 图 12</figcaption></figure>

### 6.2 Prometheus Scaler：以 vLLM 为例

下面把项目配置缩成一个可读的例子，明确写出 `AverageValue`。沿用项目实验里的 Prometheus Service 名和阈值，复用时应替换地址、标签和容量目标。

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: qwen-service-running
  namespace: default
spec:
  scaleTargetRef:
    apiVersion: serving.trin.io/v1
    kind: InferenceService
    name: qwen-service
  minReplicaCount: 1
  maxReplicaCount: 2
  advanced:
    horizontalPodAutoscalerConfig:
      behavior:
        scaleDown:
          stabilizationWindowSeconds: 300
  triggers:
    - type: prometheus
      metricType: AverageValue
      metadata:
        serverAddress: http://monitoring-stack-kube-prom-prometheus.monitoring.svc:9090
        query: sum(vllm:num_requests_running{namespace="default",service="qwen-service"})
        threshold: "48"
        ignoreNullValues: "false"
```

这条查询把同一服务所有匹配 Pod 的 running 请求数加起来。假设 1 个副本时采到 62，按每副本目标 48，简化建议是 $\lceil62/48\rceil=2$。HPA 仍会应用自己的容忍区间与策略。Prometheus scaler 的查询要返回一个值。`0` 表示匹配的时间序列计算得到零，空结果则需要检查标签、抓取状态或时间序列是否存在。示例设置 `ignoreNullValues: "false"` 来显式暴露查询为空的异常，便于从 HPA 和 KEDA 状态发现问题。

这个例子让推理服务至少保留 1 个副本，从 2 回到 1 由 HPA 管；示例显式设置了 300 秒缩容稳定窗口，便于观察策略。若把最低副本数改为 0，首先要确认**零副本时谁还能看见需求**。全部推理 Pod 都停掉后，它们自己的 `/metrics` 就没有新的请求数据了。仍在运行的入口网关、拦截器或消息队列才有机会观测新请求，随后触发唤醒。

也可参考 KEDA HTTP Add-on 的冷启动机制。保留热副本需要承担空闲 GPU 成本，但可以避免首批请求等待镜像拉取和模型加载。原生 HPA 也有带条件的零副本能力：需要集群支持并启用 `HPAScaleToZero`，同时至少配置一个 Object 或 External 指标。具体支持情况以部署版本为准。

还要区分**工作负载伸缩**和**节点伸缩**：HPA/KEDA 增加的是期望 Pod 数；GPU 容量不足时，需要另外配置的节点伸缩器或人工增加节点容量。

## 7. 项目实战：vLLM 推理服务自动扩缩容

> **本章要点。** aieng 项目让 HPA 写 InferenceService，再由业务 Operator 写 Deployment。定位故障时，依次检查指标、期望副本和 Ready 副本，定位第一个未达到预期的环节。

### 7.1 设计选择：为什么 HPA 应以 InferenceService 为目标？

项目中，Deployment 的副本数来自 `InferenceService.spec.replicas`。假如 CR 写 1，HPA 却直接把 Deployment 改成 2，业务 Operator 下轮看见差异就会改回 1。HPA 再算一次又会改成 2，两个循环都在按自己的规则工作。

项目把写入顺序改成这样：

<figure><img src="../../media/kubernetes/controllers-in-practice/43becdc64073b6e4f336.svg" alt="PlantUML 图 13" loading="lazy"><figcaption>PlantUML 图 13</figcaption></figure>

在这条链路里，`HPA → CR.spec.replicas → Deployment.spec.replicas` 各有各的写入位置。由 KEDA 生成 HPA 时，同一个目标通常只留这一套横向伸缩策略。倘若 GitOps 也每隔一段时间把 CR 的副本数写回固定值，还会发生同样的冲突，可以查现场的同步规则和目标对象的 `managedFields`。

### 7.2 E5 故障：`/scale` 存在却报 `selector is required`

这是 2026 年 9 月 16 日 E5 实验的真实故障。HPA 显示 `ScalingActive=False`，指标目标长期是 `<unknown>/1`。项目已经给 CRD 配了两个副本字段，所以单独去读 `/scale`，能看到数字，容易以为接口已经齐全。

实际缺了两处连线：

1. CRD 增加 `labelSelectorPath: .status.selector`，并在 Schema 中声明对应的字符串字段。
2. Operator 从 Deployment 的 `spec.selector` 计算字符串，写入 `InferenceService.status.selector`。只改 CRD 时，已运行的 Operator 还不会自动填这个值。

更新 CRD 和 Operator 后，实验记录里出现了 `ScalingActive=True (ValidMetricFound)`。在主动压出 waiting 指标的一轮里，约 20 秒看到了 CR 和 Deployment 的期望副本变为 2。记录同时出现过 `Insufficient nvidia.com/gpu`。这说明扩容决策已经传到工作负载，但新增 Pod 仍可能在等 GPU。**调大期望副本数、Pod 成功调度、Pod 就绪，要分别计时。**

<figure><img src="../../media/kubernetes/controllers-in-practice/95ef3890da0ba2a64a8a.svg" alt="PlantUML 图 14" loading="lazy"><figcaption>PlantUML 图 14</figcaption></figure>

### 7.3 指标选型：waiting、running 与 TTFT 阈值标定

`vllm:num_requests_waiting` 数的是还在等引擎处理的请求，`vllm:num_requests_running` 数的是正在处理的请求。连续批处理可以让许多请求同时进入引擎，即使排队数为零，已有请求也可能因为计算资源紧张而变慢。什么时候开始排队，还取决于模型、请求长度和引擎配置。

| 项目中的实验 | 当时看到了什么 | 这次实验确认了什么 |
| --- | --- | --- |
| Phase 3 网关联调 | 网关暴露模拟的 waiting 指标，`gate-service` 从 1 扩到 5，再回到 1 | 采集、外部指标到网关扩缩的基本链路能工作 |
| Phase 5 CPU-only 预检 | Kind 中验证网关 `/metrics`、Prometheus target 和 Grafana 面板 | 采集链路的预检通过，不等同于 GPU 伸缩验证 |
| Phase 5 E5 实验 | 真实 vLLM，在刻意加大的负载下压出 waiting，完成 1→2→1 | 自定义资源的 `/scale` 可以接入 HPA，业务 Operator 能承接副本变化 |
| Phase 5 收尾复测 | 0.5B 在该轮测试负载下 waiting 一直为 0，改用 running、目标设为 48 后，记录报告 1→2 用时 15–25 秒 | 更早观测到这组负载下的推理压力 |
| Phase 6 7B AWQ | 单 T4 上，并发 8、16、32、64 对应的首 Token 延迟 p50 约为 0.24、0.38、0.69、1.33 秒，项目采用每副本 12 个 running 请求作为目标 | 阈值需要随模型、硬件和请求形状重新标定 |

这里的首 Token 延迟是 TTFT（Time to First Token）。如果要实际选阈值，可以固定模型、GPU、请求长度和 vLLM 参数，逐档提高并发，同时记录 TTFT、吞吐、running 与 waiting。关注延迟开始明显上升而吞吐增益放缓的位置，再结合服务目标留余量。48 和 12 是这两组实验的参数。

Phase 6 的实验记录可单独整理为下表，便于理解为何项目采用 12 而不是简单沿用 48。

| 并发数 | TTFT p50（秒，约） |
| ---: | ---: |
| 8 | 0.24 |
| 16 | 0.38 |
| 32 | 0.69 |
| 64 | 1.33 |

<figure><img src="../../media/kubernetes/controllers-in-practice/d33767db8ac28c69d55f.svg" alt="PlantUML 图 15" loading="lazy"><figcaption>PlantUML 图 15</figcaption></figure>

注意：表中是原稿给出的实验观测，并非本文重新压测的结果。阈值 12 是该实验的项目选择，不能仅凭这四个 p50 值推导出适用于所有服务的最优阈值。

还有个容易混到一起的细节。早期网关笔记把 `5 → 1` 的等待归因于 `cooldownPeriod`。实际是在活跃区间缩容，应看 HPA 的稳定窗口和速率策略。KEDA 的 `cooldownPeriod` 负责缩回零。两者都可能恰好配置成约 5 分钟，光看时间分不出来。

### 7.4 故障定位：沿指标、决策、执行逐层检查

| 先问 | 看什么 | 看见异常后往哪查 |
| --- | --- | --- |
| Prometheus 能看到压力吗？ | Targets 和 ScaledObject 里的原始 PromQL | Target UP 但结果为空时，核对实际样本的 `namespace`、`service` 等标签 |
| HPA 拿到信号了吗？ | `kubectl -n default describe hpa`，注意 `ScalingActive`、`ScalingLimited`、当前值和目标值 | `FailedGetExternalMetric` 时检查 KEDA、外部指标 API 和 Prometheus 查询 |
| 建议写进 CR 了吗？ | 对比 HPA 的期望副本、`/scale` 和 `InferenceService.spec.replicas` | 检查目标引用、`status.selector`、权限及同字段是否有其他写入者 |
| CR 的要求变成 Deployment 了吗？ | Deployment 的 `spec.replicas` 和业务 Operator 日志 | CR 想要 2、Deployment 仍是 1 时查 Reconcile、RBAC 或冲突 |
| 新 Pod 为什么没接到流量？ | Pod Events、就绪探针和 Service 端点 | Pending 时查 GPU、节点容量和调度约束，Running 未 Ready 时查模型加载和探针 |

<figure><img src="../../media/kubernetes/controllers-in-practice/6c1bc2a9f5d170e784af.svg" alt="PlantUML 图 16" loading="lazy"><figcaption>PlantUML 图 16</figcaption></figure>

该图用于已有扩容需求、但扩容未达到预期的场景；没有扩容建议不一定是故障，也可能是尚未超过阈值、处于容忍区间或已达到副本上限。

项目做过一次指标断供演练。监控和业务 Operator 停止期间，记录里的 HPA 出现 `FailedGetExternalMetric`，ScaledObject 出现 `TriggerError`，副本维持在当时的 1。看到这种现象时，要先恢复指标链，再确认 HPA 是否重新得到了有效值。

项目中的几条只读命令，假设推理服务在 `default`。KEDA 和 Prometheus 的安装命名空间按现场配置查。

```sh
kubectl -n default get scaledobject,hpa
kubectl -n default describe hpa
kubectl get apiservice v1beta1.external.metrics.k8s.io
kubectl get --raw '/apis/serving.trin.io/v1/namespaces/default/inferenceservices/qwen-service/scale'
kubectl -n default get inferenceservice qwen-service -o yaml
kubectl -n default get deploy,pod -l serving.trin.io/inferenceservice=qwen-service
```

## 8. 技术选型：按控制目标选择机制

| 手里的问题 | 对应的做法 |
| --- | --- |
| 一份固定模板要常驻 3 个副本，镜像更新时滚动替换 | Deployment 自带的控制器 |
| 一个已有 Deployment 随 CPU 或内存增加副本 | HPA + Metrics Server，配置好资源 requests |
| 已有业务指标 API，只需横向伸缩 | HPA + 对应指标适配层 |
| 依据队列积压、PromQL 或时间计划扩缩，可能需要从 0 唤醒 | KEDA + ScaledObject，确保空闲时需求信号仍可读 |
| 有新事件时就创建有限生命周期的批任务 | KEDA + ScaledJob |
| 用户只填模型和 GPU 规格，由平台处理资源生成、更新和状态回报 | 业务 CRD + Operator |
| 用 Kubernetes 对象维护 Prometheus 实例、采集目标和告警规则 | Prometheus Operator，或用 kube-prometheus-stack 安装常用配套 |

从整体上看，Controller 是通用的状态收敛机制，Operator 是对领域生命周期的封装，Prometheus 提供观测数据，KEDA 将外部事件接入伸缩链路，HPA 计算期望副本，最终由工作负载控制器和节点组件落实执行。它们并不是互相替代的工具，而是在不同层次协作的控制循环。

## 9. 源码阅读路线

| 顺序 | 模块或文件 | 重点关注 |
| --- | --- | --- |
| 1 | Kubernetes Controllers 与 API Concepts | 控制循环、spec/status、resourceVersion |
| 2 | `sample-controller/controller.go` | `enqueueFoo`、`handleObject`、`processNextWorkItem`、`syncHandler` |
| 3 | client-go `tools/cache` / `util/workqueue` | List/Watch、缓存同步、key 合并与限速重试 |
| 4 | `operator/api/v1/inferenceservice_types.go` | CR 字段与 Scale 声明 |
| 5 | `operator/internal/controller/inferenceservice_controller.go` | `SetupWithManager`、Reconcile、子资源与状态回填 |
| 6 | `operator/config/crd/bases/serving.trin.io_inferenceservices.yaml` | `/status`、`/scale` 字段映射 |
| 7 | `helm/monitoring-stack/Chart.yaml` 与 `values.yaml` | Chart 类型、Monitor 选择器与采集配置 |
| 8 | `test/vllm-servicemonitor.yaml` 与 `test/keda-scaledobject.yaml` | 采集目标、PromQL、阈值与伸缩对象 |

建议先用一个 Deployment 验证副本收敛，再沿 sample-controller 理解一次对象更新如何变为业务协调任务，最后在推理集群中将 PromQL、HPA、CR、Deployment 和 Pod 状态逐级对应起来。这样可以把每个机制放回它解决的实际问题，而不是孤立地记忆组件名称。

## 10. 参考资料与源码入口

### 官方资料

- **一、Controller 与 API。** [Kubernetes Controllers](https://kubernetes.io/docs/concepts/architecture/controller/) · [Deployment](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) · [API Concepts：Watch 和 resourceVersion](https://kubernetes.io/docs/reference/using-api/api-concepts/)
- **二、client-go。** [官方 sample-controller 的 controller.go](https://github.com/kubernetes/sample-controller/blob/master/controller.go) · [client-go cache](https://pkg.go.dev/k8s.io/client-go/tools/cache) · [workqueue](https://pkg.go.dev/k8s.io/client-go/util/workqueue)
- **三、Operator。** [Kubernetes Operator Pattern](https://kubernetes.io/docs/concepts/extend-kubernetes/operator/) · [Kubebuilder CronJob 控制器示例](https://book.kubebuilder.io/cronjob-tutorial/controller-implementation) · [controller-runtime Client](https://pkg.go.dev/sigs.k8s.io/controller-runtime/pkg/client) · [Reconciler 接口](https://pkg.go.dev/sigs.k8s.io/controller-runtime/pkg/reconcile) · [Finalizers](https://kubernetes.io/docs/concepts/overview/working-with-objects/finalizers/) · [Owners and Dependents](https://kubernetes.io/docs/concepts/overview/working-with-objects/owners-dependents/)
- **五、HPA 和 Scale。** [HPA 算法与策略](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) · [CRD 的 Scale 子资源](https://kubernetes.io/docs/tasks/extend-kubernetes/custom-resources/custom-resource-definitions/#scale-subresource)
- **六、KEDA。** [缩放阶段](https://keda.sh/docs/2.21/concepts/scaling-deployments/) · [ScaledObject 规格](https://keda.sh/docs/2.21/reference/scaledobject-spec/) · [Prometheus Scaler](https://keda.sh/docs/2.21/scalers/prometheus/)
- **四、监控。** [Prometheus Operator CRD 设计](https://prometheus-operator.dev/docs/getting-started/design/) · [ServiceMonitor 排查](https://prometheus-operator.dev/docs/platform/troubleshooting/) · [kube-prometheus-stack values](https://github.com/prometheus-community/helm-charts/blob/main/charts/kube-prometheus-stack/values.yaml) · [基础 Prometheus Chart values](https://github.com/prometheus-community/helm-charts/blob/main/charts/prometheus/values.yaml) · [vLLM Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/)

### 项目源码与实验

- **业务 Operator 与监控配置。** 原稿所列项目的 `SetupWithManager`、副本写入、状态回填以及监控选择器参考入口。 [InferenceService API](https://github.com/Trin9/llm-serving-control-plane/blob/main/operator/api/v1/inferenceservice_types.go) · [Controller 源码](https://github.com/Trin9/llm-serving-control-plane/blob/main/operator/internal/controller/inferenceservice_controller.go) · [ServiceMonitor](https://github.com/Trin9/llm-serving-control-plane/blob/main/test/vllm-servicemonitor.yaml) · [ScaledObject](https://github.com/Trin9/llm-serving-control-plane/blob/main/test/keda-scaledobject.yaml)
- **实验背景、数值与局限。** 以下文件来自 `llm-operator-doc` 和 `llm-serving-control-plane` 仓库，访问取决于 GitHub 权限。 [Phase 3 网关模拟指标](https://github.com/Trin9/llm-operator-doc/blob/main/process/phase3-production/keda_autoscaling_practice.md) · [Phase 5 扩缩容设计](https://github.com/Trin9/llm-operator-doc/blob/main/process/phase5-problems/phase5-task5-vllm-autoscaling.md) · [E5 实验与 selector 修复](https://github.com/Trin9/llm-operator-doc/blob/main/process/phase5-problems/process/azure_exp/phase5-validation-record-2026-09-16-e5.md) · [Phase 5 收尾报告](https://github.com/Trin9/llm-operator-doc/blob/main/process/phase5-problems/process/azure_exp/closeout-report.md) · [Phase 6 7B 阈值标定](https://github.com/Trin9/llm-serving-control-plane/blob/main/experiments/azure/phase6/keda-scaledobject-qwen7b.yaml)

### 原学习笔记补充链接

- [Kubernetes API Conventions](https://github.com/kubernetes/community/blob/master/contributors/devel/sig-architecture/api-conventions.md)
- [client-go 项目](https://github.com/kubernetes/client-go)
- [官方 sample-controller](https://github.com/kubernetes/sample-controller)
- [client-go 缓存接口](https://pkg.go.dev/k8s.io/client-go/tools/cache#SharedInformer)
- [sample-controller 的组件图](https://github.com/kubernetes/sample-controller/blob/master/docs/controller-client-go.md)
- [Kubernetes Custom Resources](https://kubernetes.io/docs/concepts/extend-kubernetes/api-extension/custom-resources/)
- [项目 Conditions 设计](https://github.com/Trin9/llm-operator-doc/blob/main/process/phase5-problems/phase5-task4-operator-lifecycle.md)
- [项目 Operator 设计](https://github.com/Trin9/llm-operator-doc/blob/main/subject/operator/operator-design.md)
- [Prometheus Adapter](https://github.com/kubernetes-sigs/prometheus-adapter)
- [项目 CRD](https://github.com/Trin9/llm-serving-control-plane/blob/main/operator/config/crd/bases/serving.trin.io_inferenceservices.yaml)
- [项目 /scale 分析](https://github.com/Trin9/llm-operator-doc/blob/main/summary/keda_based_scaler.md)
- [KEDA 概念与架构](https://keda.sh/docs/2.21/concepts/)
- [KEDA Scaling Jobs](https://keda.sh/docs/2.21/concepts/scaling-jobs/)
- [KEDA Activation 与 Scaling](https://keda.sh/docs/2.21/concepts/scaling-deployments/#activating-and-scaling-thresholds)
- [KEDA HTTP Add-on 的冷启动流程](https://keda.sh/http-add-on/1.0/concepts/scaling/)
- [Kubernetes Node Autoscaling](https://kubernetes.io/docs/concepts/cluster-administration/node-autoscaling/)
- [Kubernetes HPA 从零伸缩](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/#scaling-to-and-from-zero)
- [kube-prometheus-stack Chart](https://github.com/prometheus-community/helm-charts/tree/main/charts/kube-prometheus-stack)
- [普通 prometheus Chart](https://github.com/prometheus-community/helm-charts/tree/main/charts/prometheus)
- [项目 Chart.yaml](https://github.com/Trin9/llm-serving-control-plane/blob/main/helm/monitoring-stack/Chart.yaml)
- [项目 values.yaml](https://github.com/Trin9/llm-serving-control-plane/blob/main/helm/monitoring-stack/values.yaml)
- [Prometheus Operator 的 ServiceMonitor 设计](https://prometheus-operator.dev/docs/getting-started/design/#servicemonitor)
- [KPS 预检记录](https://github.com/Trin9/llm-operator-doc/blob/main/process/phase5-problems/process/monitor/kps-preflight-record-2026-09-06.md)
- [KEDA cooldownPeriod](https://keda.sh/docs/2.21/reference/scaledobject-spec/#cooldownperiod)
- [KEDA 故障排查](https://keda.sh/docs/2.21/troubleshooting/)
- [LLM Operator 文档](https://github.com/Trin9/llm-operator-doc)
- [LLM Serving Control Plane](https://github.com/Trin9/llm-serving-control-plane)
- [项目监控笔记](https://github.com/Trin9/llm-operator-doc/blob/main/subject/monitor-stack/monitor-stack.md)
