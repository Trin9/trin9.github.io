---
title: Kubernetes 控制器机制与实战
date: 2026-12-10
description: 从删除一个 Pod 到扩出第二个 vLLM 副本，沿控制循环读懂缓存、指标、伸缩决策和就绪状态。
tags:
  - kubernetes
  - controller
  - client-go
  - operator
  - autoscaling
  - prometheus
  - observability
sourceId: 2221d16b8fa962e107fbf5881623704cb4aca3c757a2b4cf51546038b9244b69
---

删掉 Deployment 管理的一个 Pod，即使没有流量，Kubernetes 也会补一个。反过来，三个 Pod 都健康，用户请求仍可能越排越多。第一种情况要补齐已经声明的副本数，第二种情况要先决定应该声明多少副本。两个控制循环可以先后处理同一个服务。

假设一个用 vLLM 运行模型的推理服务当前有一个就绪副本，Prometheus 测得服务内有 62 个正在处理的请求。若每副本目标为 48 个请求，水平自动伸缩器（HorizontalPodAutoscaler，HPA）可以建议扩到两个。HPA 将 2 写入项目的自定义资源 `InferenceService`，业务 Operator 把这个数字传给 Deployment，Kubernetes 再创建第二个 Pod。等它拿到 GPU、加载模型并通过就绪探针，服务才有第二个可用于接收流量的副本。

<figure><img src="../../media/kubernetes/controller-practice-notes/ce959517939d57271aea.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

先沿实线看一轮扩容。Prometheus 抓取 vLLM 指标，KEDA 将查询结果提供给 HPA，HPA 写入期望副本数，工作负载控制器落实这个数字。再沿虚线看声明如何生成采集与伸缩配置，以及实际就绪状态如何回报。

## 删掉一个 Pod，谁来补？

`kubectl apply` 成功时，API Server 已经接受了 Deployment 的声明。假设声明要求三个副本，各组件接下来依次看到自己负责的对象。

| 组件 | 读取什么 | 做什么 |
| --- | --- | --- |
| Deployment Controller | Deployment 的 Pod 模板与期望副本数 | 创建或调整 ReplicaSet。滚动更新时可能同时调整新旧两组 |
| ReplicaSet Controller | ReplicaSet 的期望副本数与它管理的活跃 Pod | 发现少一个时，请求创建一个 Pod |
| Scheduler | 尚未绑定节点的 Pod | 为它选择满足资源和约束的节点 |
| kubelet | 分配给本节点的 Pod | 启动容器、执行已配置的探针、回报 Pod 状态 |

<figure><img src="../../media/kubernetes/controller-practice-notes/eb0f5302ce041300cc91.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

从上往下读。API Server 回应对象已保存后，各组件分别观察自己的对象。图底的删除仍沿同一条链处理。ReplicaSet 的期望值保持为 3，活跃 Pod 少了一个，于是创建新的 Pod。

如果第三个 Pod 已经创建，只是一直未就绪，ReplicaSet 可能已经满足数量要求，应用却仍只有两个就绪副本。排查时分别看期望数、已创建的 Pod 和就绪数。

一次**协调**（Reconcile）就是围绕一个对象读取期望和可见的实际状态，计算差异，然后采取必要动作。动作完成后，控制器通过后续事件或定时回查再次观察。对象上的这些字段分别记录了什么？

| 字段 | 怎么读 |
| --- | --- |
| `spec` / `status` | `spec` 记录期望，`status` 记录组件最近上报的观察。一次更新后，新期望和旧状态可能同时可见 |
| `status.conditions` | 每个条件分别报告 `True`、`False` 或 `Unknown`，附原因和说明。项目可以已对外提供容量（`Available=True`），同时还在等新副本（`Ready=False`） |
| `metadata.generation` / `observedGeneration` | 前者标记当前期望的代数，递增规则随资源类型而异。后者在资源或条件提供时，说明该状态对应哪一代期望 |
| `metadata.resourceVersion` | API Server 提供的不透明版本标识。客户端用它继续观察 Watch 流，也可在更新时检测并发冲突。遇到 `409 Conflict`，重新读取并计算变更 |

## 一次对象变化怎样变成一次 Reconcile？

设 `qwen-service` 的 Deployment 在短时间里连续更新五次。业务控制器把通知映射为同一个 `default/qwen-service`，在轮到这个键时查阅当前能看到的对象。Pod 可能在排队期间经历了先失去就绪、后来又恢复的过程。协调依据的是读取到的当前状态，所以五次通知可以合并。

<figure><img src="../../media/kubernetes/controller-practice-notes/d5bd1492d9651b025b02.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

从左边跟一份 Deployment 对象。Reflector 同步变化，Informer 先更新索引缓存，再通知 handler。右边的 handler 转换出待协调主对象的键。worker 取到键后，经 Lister 读取缓存，必要时通过 API Client 写回。

Reflector 通常以 List 建立视图，并通过 Watch 接收后续变化。经典实现中的 `DeltaFIFO` 暂存对象变化，等 Informer 消费后更新 Indexer。控制器自己的 **Workqueue** 存的是待处理的键，例如 `namespace/name`。若子资源变化，handler 可以找到它所属的主对象，把主对象的键入队。

<figure><img src="../../media/kubernetes/controller-practice-notes/f5cbd5f26577be18f4ec.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

看 worker 取出键之后的两条路径。成功用 Forget 清除失败计数，可重试错误用 AddRateLimited 延迟重试，两边都调用 Done 结束当前处理。同一个键在处理期间再收到普通入队请求，会在本轮结束后再次排队。

| 现场情况 | 控制器如何继续 |
| --- | --- |
| 冷启动时缓存还是空的 | 依赖缓存的 worker 先等 `WaitForCacheSync`，避免把初始空视图当作没有对象 |
| Watch 断线或期望版本已过期 | 尝试从已知版本续接。若服务器已丢掉所需历史（如 `410 Gone`），重新建立视图。支持初始事件的 Watch 也可用于同步初始视图 |
| 想定期重新评估一个对象 | Informer resync 可以基于已有缓存重新通知。若只有某个外部任务要稍后检查，可从 Reconcile 返回 `RequeueAfter` |
| 写入刚成功，查询仍返回旧值 | controller-runtime 的 Manager Client 对许多资源默认缓存读、API 直写。等 Watch 追上，或在确实需要绕过本地缓存时用 `mgr.GetAPIReader()` |
| 创建请求已经成功，客户端却没收到响应 | 按稳定名称读回，核对所有者和期望字段，再补差异。外部资源也需要稳定标识或外部 API 支持的幂等键 |

<figure><img src="../../media/kubernetes/controller-practice-notes/7c17830573817a7636f7.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

顺着第一次 Update 和紧接着的 Get 看。写入已被 API Server 接受，第二次读却走本地缓存，旧值仍可能可见。直接使用 client-go 的 Lister 时，先 DeepCopy 缓存对象再修改。

按稳定名称读回和重试体现了**幂等性**。同一份期望处理两次，只留下同一份应有的结果。读底层 API 时还会遇到 GVK 和 GVR。例如 Deployment 对象的 GVK 是 `apps/v1, Kind=Deployment`，动态客户端访问的 GVR 是 `apps/v1/deployments`。前者标识 API 对象类型，后者定位资源端点。[Kubernetes API Concepts](https://kubernetes.io/docs/reference/using-api/api-concepts/) · [client-go 缓存接口](https://pkg.go.dev/k8s.io/client-go/tools/cache) · [Workqueue](https://pkg.go.dev/k8s.io/client-go/util/workqueue)

## 用 Operator 管理一个推理服务

用户希望声明模型、GPU 规格和副本数。项目把如何生成 Deployment、暴露服务、回报就绪状态写进一个 **Operator**，也就是负责应用领域生命周期的控制器。

<figure><img src="../../media/kubernetes/controller-practice-notes/0938bab6bcc1088f4f76.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

先看上半部。CRD 定义 InferenceService 的字段并将类型注册到 API Server，CR 则是 qwen-service 这份具体声明。下半部是 Operator 的工作，读取这份声明、协调 Deployment 和 Service，再写回状态。

Kubebuilder 提供 Go 工程骨架，`controller-gen` 从类型和标记生成 CRD、RBAC 等定义。controller-runtime 在 client-go 之上提供 Manager、缓存、客户端和 Reconciler。这个项目的入口是 `SetupWithManager`。它通过 `For` 监听 `InferenceService`，通过 `Owns` 把受控 Deployment 和 Service 的变化映射回所属的 `InferenceService`。

<figure><img src="../../media/kubernetes/controller-practice-notes/766c60a32fae30706218.svg" alt="PlantUML 图 7" loading="lazy"><figcaption>PlantUML 图 7</figcaption></figure>

进入图后先判断对象是否存在、是否正在删除。正常分支按固定名称协调 Deployment 和 Service，观察子资源后更新 /status。项目还安排了 30 秒回查。删除分支说明了 finalizer 的扩展位置，当前实现预留了外部清理的步骤。

受控 Deployment、Service 的 `ownerReferences` 使 Kubernetes 垃圾收集器可以级联删除它们。若 Operator 还创建了云资源，可以提前登记 finalizer。收到 `deletionTimestamp` 后先清理云资源，确认成功再移除 finalizer。对象停在 `Terminating` 时，可以查是哪一个 finalizer 尚未移除，以及相应的控制器在重试什么。[Operator 模式](https://kubernetes.io/docs/concepts/extend-kubernetes/operator/) · [Kubebuilder 实现示例](https://book.kubebuilder.io/cronjob-tutorial/controller-implementation) · [Finalizers](https://kubernetes.io/docs/concepts/overview/working-with-objects/finalizers/)

## Prometheus 怎样取得 vLLM 指标？

vLLM 在 `/metrics` 暴露当前运行中和等待处理的请求数。Prometheus 定期抓取并保存为时序，KEDA 使用 PromQL（Prometheus 的查询语言）读取这些样本。使用 Prometheus Operator 时，`ServiceMonitor` 是采集声明，Prometheus Operator 将其加入采集配置，Prometheus 进程执行配置。

<figure><img src="../../media/kubernetes/controller-practice-notes/f80bda88e8883ecd44ba.svg" alt="PlantUML 图 8" loading="lazy"><figcaption>PlantUML 图 8</figcaption></figure>

左边按声明关系读，右边按实际抓取读。先确认哪台 Prometheus 选中这个 Monitor，再确认 Monitor 选中哪一个 Service，最后核对发现的地址和端口。右侧真正对 Pod 发出 GET /metrics 的是 Prometheus。

| 选择发生在哪里 | 被选择的对象 | 本例如何检查 |
| --- | --- | --- |
| Prometheus CR 的 `serviceMonitorSelector` 和 `serviceMonitorNamespaceSelector` | ServiceMonitor 的标签和命名空间 | 读集群里实际的 Prometheus CR，确认是否还有 Helm release 标签限制 |
| ServiceMonitor 的 `spec.selector` 和 `namespaceSelector` | Service 的 `metadata.labels` 和命名空间 | 本例匹配 `serving.trin.io/inferenceservice=qwen-service`。未配置跨命名空间选择时，可以先查同命名空间 |
| Service 的 `spec.selector` 和 Monitor 的 `endpoints[].port` | 分别匹配 Pod 标签和 Service 的命名端口 | 项目的 Monitor 选端口名 `http`，抓取 `/metrics`，端点间隔为 15 秒。核对 Service 的 `targetPort` 和 Targets 上发现的地址 |

Targets 有端点且 `UP` 后，直接在 Prometheus 执行扩缩容实际使用的查询。下面的 `service` 是采集后的时序标签，可以在 Prometheus 查看原始时序来核实。这个标签来自采集目标的元数据。

```promql
sum(vllm:num_requests_running{service="qwen-service"})
```

这里的 `sum` 将匹配时序的值加总，得到全服务正在处理的请求数。返回 0 表示观测值为零，返回空结果表示当前没有匹配的样本。空结果时先检查 Targets、指标名和标签。KEDA 的 Prometheus scaler 可用 `ignoreNullValues: "false"` 把空结果报告为取数错误。[Prometheus Operator 设计](https://prometheus-operator.dev/docs/getting-started/design/) · [ServiceMonitor 排查](https://prometheus-operator.dev/docs/platform/troubleshooting/) · [vLLM 指标](https://docs.vllm.ai/en/stable/usage/metrics/)

## KEDA 取数，HPA 算副本数

`ScaledObject` 描述目标、数据来源和阈值。KEDA Operator 根据它维护一个 HPA，KEDA Metrics API Server 通过 `external.metrics.k8s.io` 提供 scaler 取到的指标。控制平面的 HPA Controller 周期性读取指标，计算期望副本数，并写入目标的 `/scale`。它也可以使用 Metrics Server 提供的资源指标，或通过适配器读取和 Kubernetes 对象关联的自定义指标。

以下配置用了项目的目标和查询，并显式指定外部指标按每副本平均值计算。使用时将 `serverAddress` 换成集群内可访问的 Prometheus 地址，且同一命名空间内应有名为 `qwen-service` 的 `InferenceService`。

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: qwen-service-vllm-queue
spec:
  scaleTargetRef:
    apiVersion: serving.trin.io/v1
    kind: InferenceService
    name: qwen-service
  minReplicaCount: 1
  maxReplicaCount: 2
  triggers:
    - type: prometheus
      metricType: AverageValue
      metadata:
        serverAddress: http://prometheus.monitoring.svc:9090
        query: sum(vllm:num_requests_running{service="qwen-service"})
        threshold: "48"
        ignoreNullValues: "false"
```

### 62 个运行中请求，为什么建议两个副本？

对按副本平均的目标，基本比例可以写成「当前副本数 × 当前每副本平均值 ÷ 目标每副本平均值」，再向上取整。此例查询得到的是服务总量 $Q$，正的当前副本数为 $n$，每副本目标为 $T$。把当前每副本平均值 $Q/n$ 代入，忽略容忍区间和策略限制时：

$$
\text{建议副本数}
=\left\lceil n \times \frac{Q/n}{T}\right\rceil
=\left\lceil \frac{62}{48}\right\rceil
=2
$$

如果用 CPU，则要先看指标单位。例如两个 Pod 都申请 `500m`（半个 CPU 核），各使用 `400m`，当前利用率为 80%。平均利用率目标是 50%，指标齐全时基本建议为向上取整的 $2 	imes 80/50 = 4$。

公式给出单项建议。容忍区间会吸收小幅波动，CPU 缺采样或 Pod 刚启动时，HPA 会做更保守的计算。多项指标取有效建议中的最大值。如果部分取数失败而其余只支持缩容，本轮跳过缩容。最终写入还受最小和最大副本数、伸缩速率、稳定窗口约束。默认缩容稳定窗口通常为 300 秒，窗口内仍有较高建议时，HPA 会推迟降到较低值。[HPA 算法与行为策略](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)

### 从零副本唤醒，需要谁看见请求？

<figure><img src="../../media/kubernetes/controller-practice-notes/a31390a2277ce31bff16.svg" alt="PlantUML 图 9" loading="lazy"><figcaption>PlantUML 图 9</figcaption></figure>

图左侧展示从 0 唤醒和冷却后缩回 0，右侧展示 1 到 N 之间的变化。本例把最低副本数设为 1，因而 2 缩到 1 的节奏由 HPA 的行为策略控制。

如果允许缩到零，KEDA 会用 scaler 的活动信号决定何时唤醒或缩回零，`cooldownPeriod` 用于缩回零。以独立队列为例，即使所有 worker 停止，队列仍能记录新积压。vLLM 的 running 指标由推理 Pod 自己暴露，最后一个实例停止后，新请求无法进入这个指标。项目的缩零试验中，网关将零端点的模型摘出路由，新请求得到 404，120 秒内也没有唤醒。需要零副本唤醒时，常驻网关、能拦截请求的组件或独立队列可以提供仍然可见的需求信号。[KEDA 伸缩阶段](https://keda.sh/docs/2.21/concepts/scaling-deployments/) · [Prometheus scaler](https://keda.sh/docs/2.21/scalers/prometheus/)

## HPA 为什么写 InferenceService？

业务 Operator 会持续把 `InferenceService.spec.replicas` 同步给 Deployment。假如 CR 要一个副本，HPA 直接把子 Deployment 写成两个，下一轮业务协调便可能改回一个。项目让 HPA 写 `InferenceService` 的 `/scale`，业务 Operator 继续把 CR 中的声明同步到 Deployment。若 GitOps 也管理同一字段，可以检查它是否持续写回固定副本数。

<figure><img src="../../media/kubernetes/controller-practice-notes/43becdc64073b6e4f336.svg" alt="PlantUML 图 10" loading="lazy"><figcaption>PlantUML 图 10</figcaption></figure>

沿中间实线从 HPA 跟到 Pod。HPA 和业务 Operator 各自写自己负责对象的期望副本数。右边的虚线从 Deployment 的 readyReplicas 回到 CR 状态，新增 Pod 等 GPU 时，期望数可以是 2，就绪数还是 1。

`/scale` 是标准接口，HPA 和 `kubectl scale` 都能借它读取和修改副本数。CRD 在相应的 `spec.versions[]` 项里配置自定义资源字段的映射。

```yaml
subresources:
  status: {}
  scale:
    specReplicasPath: .spec.replicas
    statusReplicasPath: .status.replicas
    labelSelectorPath: .status.selector
```

<figure><img src="../../media/kubernetes/controller-practice-notes/6993480a442bcdf8aba8.svg" alt="PlantUML 图 11" loading="lazy"><figcaption>PlantUML 图 11</figcaption></figure>

横着比较 Scale 与 CR 上的三个字段。写 Scale.spec.replicas 会修改 CR 的期望值，另两个字段从 CR 状态读取。此项目把 Ready 副本数写入 status.replicas，用序列化的 Deployment Pod 选择器填 status.selector。

`status.selector` 的实际值是一个字符串，例如 `serving.trin.io/inferenceservice=qwen-service`。因此 CRD 既需要在 schema 里声明字符串字段和映射，运行中的 Operator 也需要填值。[CRD 的 Scale 子资源](https://kubernetes.io/docs/tasks/extend-kubernetes/custom-resources/custom-resource-definitions/#scale-subresource)

## 一次真实故障：能读到 /scale，HPA 却报错

2026 年 9 月的 E5 实验里，`kubectl describe hpa` 显示 `ScalingActive=False`，指标是 `<unknown>/1`，事件为 `selector is required`。当时读 `/scale` 已能看到副本字段。Kubernetes 的 HPA 在计算指标建议前会先校验 `Scale.status.selector`，这次读到的是空值。

<figure><img src="../../media/kubernetes/controller-practice-notes/95ef3890da0ba2a64a8a.svg" alt="PlantUML 图 12" loading="lazy"><figcaption>PlantUML 图 12</figcaption></figure>

上半部停在空 selector。下半部先由 Operator 回填 selector，HPA 下一轮读取后才进入指标计算并写入新的期望值。图最后一步是 Deployment 期望副本更新，可用容量还要看 Pod 事件与就绪状态。

修复同时改了 CRD 映射和 Operator 的状态回填。随后 HPA 显示 `ScalingActive=True (ValidMetricFound)`。一次人为压出 waiting 请求的测试中，约 20 秒内 CR 和 Deployment 的期望值都变成了 2。记录还出现过 `Insufficient nvidia.com/gpu`，所以这 20 秒记录的是扩容决策传到工作负载的时间。要判断新增容量何时可用，还要记录 Pod 调度、通过就绪探针和进入服务端点的时刻。[E5 实验记录](https://github.com/Trin9/llm-operator-doc/blob/main/process/phase5-problems/process/azure_exp/phase5-validation-record-2026-09-16-e5.md)

## waiting 和 running 怎样选？

`vllm:num_requests_waiting` 数的是等引擎处理的请求，`vllm:num_requests_running` 数的是执行批次中的请求。vLLM 可以在一轮迭代里批处理多个请求。队列长度仍为零时，执行批次里的请求已经可能在竞争计算资源。单 T4 上的 0.5B 收尾实验就遇到了这种情况。改用 running、每副本目标设为 48 后，记录报告约 15–25 秒内从 1 扩到 2。

对 7B AWQ 模型，项目在单 T4 上逐档提高并发，同时记录首 Token 延迟（TTFT，用户发出请求到收到第一个 Token 的时间）和输出吞吐。

| 客户端并发 | TTFT 中位数（秒） | 输出吞吐（Token/秒，约） |
| ---: | ---: | ---: |
| 8 | 0.24 | 300 |
| 16 | 0.38 | 443 |
| 32 | 0.69 | 605 |
| 64 | 1.33 | 748 |

<figure><img src="../../media/kubernetes/controller-practice-notes/d33767db8ac28c69d55f.svg" alt="PlantUML 图 13" loading="lazy"><figcaption>PlantUML 图 13</figcaption></figure>

从图顶固定模型、GPU 和请求条件，向下观察三类信号。表中 16 到 64 并发的吞吐继续增长，首 Token 延迟也从约 0.38 秒变成 1.33 秒。项目按约 16 并发的时延拐点预留余量，最终配置每副本 12 个 running 请求。

客户端并发是施加的负载，running 是引擎实际观测到的请求数。移用这套方法时，应同时记录两者，再按延迟目标定阈值。上表能说明这组压测里吞吐和 TTFT 怎样随并发变化。要量化自动伸缩本身对体验的影响，还要在相同负载下对照固定副本和开启伸缩时的延迟分位数，并记录新副本真正就绪的时间。[0.5B 收尾报告](https://github.com/Trin9/llm-operator-doc/blob/main/process/phase5-problems/process/azure_exp/closeout-report.md) · [7B 压测记录](https://github.com/Trin9/llm-operator-doc/blob/main/process/phase6/phase6-execution-record.md) · [7B ScaledObject](https://github.com/Trin9/llm-serving-control-plane/blob/main/experiments/azure/phase6/keda-scaledobject-qwen7b.yaml)

## 扩不起来时，先找第一个异常读数

以下命令以文章中的 `default/qwen-service` 为例。先在 Prometheus 执行 ScaledObject 中的原始查询，再按行向下查。命令只读取状态。

| 想确认什么 | 怎么看 | 读数异常时看哪里 |
| --- | --- | --- |
| 有效的负载样本是否存在 | Prometheus Targets 的 `UP` 和查询结果 | 没有样本时先查 Monitor、Service 端口和时序标签。有样本再查指标接口 |
| HPA 是否收到指标并作出决策 | `kubectl -n default get hpa`，再对相应的 HPA 用 `kubectl -n default describe hpa <NAME>` | `<unknown>` 看条件和事件。指标有效但副本不变时，查目标值、范围、稳定窗口或速率策略 |
| 决策有没有写到 CR | `kubectl get --raw /apis/serving.trin.io/v1/namespaces/default/inferenceservices/qwen-service/scale` | 看 `spec.replicas` 与 `status.selector`。副本数反复跳动时，检查目标和同一字段的写入者 |
| Deployment 是否跟到新期望 | `kubectl -n default get deployment qwen-service -o yaml` | CR 已更新而 Deployment 仍旧时，查业务 Operator 的事件、日志和 RBAC |
| Pod 是否真的增加容量 | `kubectl -n default get pods -l serving.trin.io/inferenceservice=qwen-service`，再查新 Pod 的 `describe` | 未调度时看 GPU 与节点约束。已调度未就绪时看镜像、模型加载和探针 |
| Service 是否已接入就绪端点 | `kubectl -n default get endpointslice -l kubernetes.io/service-name=qwen-service -o yaml` | 对照端点的 `conditions.ready`、Service 选择器和实际请求路径 |

如果手边只有普通测试集群，可以先对既有的多副本 Deployment 做一次验证：盯住它对应的 ReplicaSet 和 Pod，在测试命名空间删掉一个受管 Pod。记录新 Pod 出现与 Ready 的时刻。两次观察之间，就是控制器完成对象补齐后，执行、启动和探针所用的时间。

## 源码阅读路线

先找一次资源更新怎样变成一次入队，再看 worker 如何读取当前状态并写入差异。业务 Operator 接续同样的过程，之后再追踪请求数如何成为期望副本数。HPA 路线以 Kubernetes v1.34.0 为例。

| 顺序 | 从哪里读 | 用什么问题检验理解 |
| --- | --- | --- |
| 1. 跟完一次入队和协调 | 官方示例 `controller.go`。从 `handleObject` 看子 Deployment 怎样找到所属的 Foo，跟到 `enqueueFoo`、`processNextWorkItem` 和 `syncHandler`。[sample-controller](https://github.com/kubernetes/sample-controller/blob/master/controller.go) | 同一个 Deployment 连续更新五次，为什么 Foo 只需重算当前差异？ |
| 2. 查对象缓存和键队列 | 看 `Reflector.ListAndWatch` 建立视图，再看 SharedInformer 的缓存更新和通知。到 Workqueue 跟 `Add`、`Get`、`Done` 如何处理同一个键。[reflector.go](https://github.com/kubernetes/client-go/blob/v0.34.0/tools/cache/reflector.go) · [shared_informer.go](https://github.com/kubernetes/client-go/blob/v0.34.0/tools/cache/shared_informer.go) · [queue.go](https://github.com/kubernetes/client-go/blob/v0.34.0/util/workqueue/queue.go) | 写入 API 并成功返回后，什么时候能从缓存看到新版本？一个正在处理的键再次被标记后会怎样？ |
| 3. 跟业务 Operator 的一次写入 | 从 `SetupWithManager` 看触发点，跟 `Reconcile` 到 `reconcileDeployment` 和 `updateStatus`，查 `buildDeployment` 从哪里取得期望副本。[业务控制器](https://github.com/Trin9/llm-serving-control-plane/blob/main/operator/internal/controller/inferenceservice_controller.go) | 为什么 Deployment 已要两个副本，而 CR 的观测值仍可能是 1？ |
| 4. 查监控与伸缩声明 | 按 `endpoints[].port` 核对 Service 的端口名，再按 `triggers[].metadata.query` 检查 PromQL，最后看 `scaleTargetRef`。[ServiceMonitor](https://github.com/Trin9/llm-serving-control-plane/blob/main/test/vllm-servicemonitor.yaml) · [ScaledObject](https://github.com/Trin9/llm-serving-control-plane/blob/main/test/keda-scaledobject.yaml) | 采样的 62 来自哪些目标，最终写入哪个对象？ |
| 5. 看 HPA 如何算、如何写 | 从 `horizontal.go` 的 `reconcileAutoscaler` 跟到 `computeReplicasForMetrics`。先看 `validateAndParseSelector`，再到 `replica_calculator.go` 看 `GetExternalPerPodMetricReplicas`，最后回到 `reconcileAutoscaler` 找 Scale Update。[horizontal.go](https://raw.githubusercontent.com/kubernetes/kubernetes/v1.34.0/pkg/controller/podautoscaler/horizontal.go) · [replica_calculator.go](https://raw.githubusercontent.com/kubernetes/kubernetes/v1.34.0/pkg/controller/podautoscaler/replica_calculator.go) | 为什么 `AverageValue` 用总量除以每副本目标？为什么选择器为空时会提前报错？ |
| 6. 核对接收写入的 API 契约 | 对照 Go 类型的 scale 标记、生成的 CRD 与 `updateStatus` 实际回填。[Go API 类型](https://github.com/Trin9/llm-serving-control-plane/blob/main/operator/api/v1/inferenceservice_types.go) · [生成的 CRD](https://github.com/Trin9/llm-serving-control-plane/blob/main/operator/config/crd/bases/serving.trin.io_inferenceservices.yaml) | HPA 写入的 2、Operator 上报的 1 和 Pod 选择器，分别来自哪个字段？ |

读完可以回到开头的 62 个请求，逐项说清楚负载数从哪里来、谁写了 2、第二个 Pod 为什么还未接流量。调试和读源码用的是同一条链。
