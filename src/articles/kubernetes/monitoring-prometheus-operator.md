---
title: Kubernetes 监控体系与 Prometheus Operator 工作原理
date: 2026-12-14
description: 从两个 vLLM 副本的指标出发，追踪 ServiceMonitor 如何变成采集任务，Prometheus 如何发现实例并计算服务级指标。
tags:
  - kubernetes
  - prometheus
  - prometheus-operator
  - monitoring
  - promql
sourceId: 9af57744f318ebcee8ab7fc1cab8d7e25de2433593fc1065d41d99b4f6929da0
---

一个 vLLM 推理服务有两个副本，分别正在处理 18 个和 6 个请求。如果通过 Kubernetes Service 的虚拟 IP 访问一次 `/metrics`，拿到的可能是 18，也可能是 6；连续访问两次，也不保证能分别访问两个副本。

对业务请求来说，Service 能把流量转发给可用后端就足够了。但对监控来说，**必须分别知道有哪些实例、每个样本来自哪个实例，以及实例集合是否完整**。只有将两个副本分别采集，才能得到服务总负载 24，同时发现负载分布并不均匀。

这正是 Kubernetes 监控需要解决的问题：Pod 的地址会变，副本会增减，监控规则却不应随着每次扩缩容手工修改。本文沿着一条 vLLM 指标的完整路径，依次理解 Prometheus 数据模型、Kubernetes 服务发现、Operator 配置生成、ServiceMonitor 的选择关系，以及 PromQL 的查询和故障排查。

> 阅读主线：应用暴露数据 → Prometheus 发现并抓取实例 → 保存带标签的时间序列 → PromQL 聚合 → 仪表盘、告警或伸缩控制器使用结果。示例中的地址、标签和名称用于说明原理，实际部署须与集群配置一致。

## 0. 整体架构：配置管理与运行时采集

vLLM 在每个实例上提供 HTTP 接口，Prometheus 定期访问这些接口，将响应中的数值加上采样时间和实例信息，写入时间序列数据库。Grafana 向 Prometheus 发起查询，便能画出每个副本随时间变化的负载曲线。

<figure><img src="../../media/kubernetes/monitoring-prometheus-operator/f416821fabc8f3e8ebd7.svg" alt="Prometheus Operator 生成配置，Prometheus 监听集群对象、抓取实例并为查询和告警提供数据" loading="lazy"><figcaption>Prometheus Operator 生成配置，Prometheus 监听集群对象、抓取实例并为查询和告警提供数据</figcaption></figure>

*图 1　上方是配置的生成过程，中间是 Prometheus 运行时的发现与采集过程。下方的规则由 Prometheus 求值，触发的告警交给 Alertmanager。*

这里有两类变化。新增一个副本时，原有采集规则依然适用，只需发现新的地址。应用改用另一个端口，或要求把采集间隔从一分钟缩短到 15 秒时，采集规则本身也得跟着改。

Prometheus 内置的 Kubernetes 服务发现机制负责跟踪地址变化。Prometheus Operator 进一步把采集规则定义为 Kubernetes 资源，让应用维护者可以随服务一起提交和更新规则。要看清两者怎样配合，可以先从单个实例返回的数据读起。

### 组件职责：谁生成配置，谁真正采集？

| 组件 | 核心职责 | 不负责什么 |
| --- | --- | --- |
| 应用 / Exporter | 暴露可采集的指标 | 不负责保存整个服务的历史曲线 |
| Prometheus Operator | 根据监控 CR 协调实例和配置 | 不逐个抓取应用的 `/metrics` |
| Prometheus | 服务发现、抓取、存储、查询与规则求值 | 不直接修改业务副本数 |
| Alertmanager | 对收到的告警分组、抑制和通知路由 | 不负责采集应用指标 |
| Grafana | 查询数据源并展示结果 | 不替代 Prometheus 的采集任务 |
| KEDA 等消费者 | 使用指标结果作为控制输入 | 不替代应用的指标埋点 |

理解这张表的关键，是区分**配置链**与**数据链**。配置链回答“应该采什么”，数据链回答“实际采到了什么”。扩容时一般只改变发现出的端点集合，不必重新创建一份 ServiceMonitor。后续排查也应先确定故障发生在哪条链上。

## 一、Prometheus 数据模型：从 HTTP 响应到时间序列

### 1. 实例暴露了什么

下面是一份经过简化的响应。应用维护了一个当前正在处理的请求数，还累计记录了从进程启动以来生成的 Token 数量。

```text
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="Qwen/Qwen2.5-0.5B-Instruct"} 18
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="Qwen/Qwen2.5-0.5B-Instruct"} 126400
```

应用可以直接通过客户端库暴露指标，也可以由一个独立进程读取被监控系统的状态，再转换成 Prometheus 能识别的格式。这类进程通常称为 Exporter。例如，node_exporter 读取主机的 CPU、内存和文件系统信息。对于已经提供上述接口的 vLLM，Prometheus 可以直接抓取。

Prometheus 采用 Pull 模式，按配置主动向目标发起 HTTP 请求。一个抓取目标（Target）可以理解为地址、协议、路径和标签的组合。一次成功的抓取会解析响应中的样本，并将其写入本地时间序列存储（TSDB）。

假设采集周期为 15 秒，两个目标连续三次返回的运行中请求数如下。

| 抓取目标 | 10:00:00 | 10:00:15 | 10:00:30 |
| --- | ---: | ---: | ---: |
| `10.0.1.7:8000` | 18 | 15 | 10 |
| `10.0.2.9:8000` | 6 | 8 | 11 |

横着读，每一行都是同一条时间序列上的三个样本。竖着读，可以在某个求值时刻把各实例的值相加。实际抓取通常错开进行，一次即时查询会按查询时刻选取各序列最近的有效样本，因此求和结果是对当时负载的近似观测。

### 2. 标签决定哪些样本属于同一条序列

两个实例可以返回完全相同的指标名和模型名。Prometheus 在采集时还会附加目标标签。下表列出一种常见的结果，省略了两个实例共有的模型名等标签。

| 指标名 | namespace | service | pod | instance | 值 |
| --- | --- | --- | --- | --- | ---: |
| `vllm:num_requests_running` | default | qwen-service | qwen-a | 10.0.1.7:8000 | 18 |
| `vllm:num_requests_running` | default | qwen-service | qwen-b | 10.0.2.9:8000 | 6 |

**指标名与完整标签集共同标识一条时间序列。** Pod 被替换后，即使服务名和模型名相同，只要 `pod` 或 `instance` 的值变了，后续样本就进入新的序列。用服务名聚合，仍能得到跨越这次替换的服务级曲线。

同样的机制也解释了为什么请求 ID 不适合作为指标标签。假设每个请求都有唯一 ID，计数器将为每次请求创建一条新序列，绝大多数序列只有一次有意义的变化。按模型、状态码等有限维度统计请求量，再用日志或追踪系统查单个请求，更适合这两种查询。

<figure><img src="../../media/kubernetes/monitoring-prometheus-operator/a2b236cadc60f6fb6652.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

*指标名相同并不代表是同一条序列；聚合时才有意识地丢弃 Pod 等维度。*

### 3. 数值的含义决定查询方法

`num_requests_running` 会随请求进入和结束而升降，属于 Gauge。在查询时刻直接读数，就能知道当前负载。`generation_tokens_total` 是 Counter，正常运行时持续累加，进程重启后可能归零。运行了一个月的实例即使已经空闲，累计值仍可能远高于刚上线的繁忙实例。

| 类型 | 记录的内容 | 适合回答的问题 |
| --- | --- | --- |
| Gauge | 某个时刻的量 | 现在有多少请求正在执行 |
| Counter | 累计发生的数量 | 最近两分钟平均每秒生成多少 Token |
| Histogram | 观测值的分布，经典格式包含累计桶、总和与次数 | 过去五分钟内，95% 的请求在多久内得到首个 Token |
| Summary | 观测总和、次数，还可由客户端计算指定分位数 | 单个实例在给定窗口内的延迟分位数 |

最后两种类型都可以描述延迟。若一个副本处理 1 万个请求，另一个只处理 10 个，仅凭两个副本各自的 P95，无法还原合并后的 P95。经典直方图保留了各个上界以内的观测次数，桶边界一致时可以先合并计数，再估算整个服务的分位数。[Prometheus 指标类型](https://prometheus.io/docs/concepts/metric_types/)

### 4. 将指标类型和查询方式对应起来

| 业务问题 | 指标类型 | 查询思路 | 输出单位 |
| --- | --- | --- | --- |
| 此刻引擎里有多少请求？ | Gauge | 直接查询，按服务求和 | 请求数 |
| 最近一段时间生成得有多快？ | Counter | 对每条序列 `rate` 后再求和 | Token/s |
| 过去五分钟有多少请求得到响应？ | Counter 或直方图 `_count` | `increase` 估算窗口增量 | 请求数 |
| 服务的首 Token 延迟 P95 是多少？ | Histogram | 合并同边界的桶增长率，再计算分位数 | 秒 |

查询前先确认指标单位和类型，比记忆 PromQL 写法更重要。`running` 是某一时刻的存量，不是请求到达速率；累计 Token 数也不是当前吞吐。两者虽然都以数字出现，却不能用同一种方式解释。

## 二、动态服务发现：从 Kubernetes 对象到抓取目标

### 1. 从固定地址到动态发现

只考虑上面两个实例，最直接的 Prometheus 配置可以写成这样。

```yaml
scrape_configs:
  - job_name: qwen
    scrape_interval: 15s
    metrics_path: /metrics
    static_configs:
      - targets: ["10.0.1.7:8000", "10.0.2.9:8000"]
```

一个 Job 把使用相同采集配置的一组目标放在一起。这里的两个地址由人写入。假设第一个 Pod 被替换，新 Pod 的地址变为 `10.0.1.12`，Prometheus 还会继续请求旧地址。

Kubernetes 本身已经维护了服务的后端集合。对于带选择器的 Service，EndpointSlice 控制器会根据 Pod 标签确定匹配的后端，将地址、端口和就绪条件写入一个或多个 EndpointSlice。Prometheus 可以复用这份发现信息，不必自己维护静态地址。通过 `kubernetes.io/service-name` 标签，可以查询属于指定 Service 的所有切片。

```bash
kubectl -n default get endpointslice -l kubernetes.io/service-name=qwen-service -o yaml
```

Prometheus 的 Kubernetes 服务发现（Kubernetes SD）可以直接监听这些对象。新增、替换或删除 Pod 时，切片随之更新，Prometheus 根据更新后的发现结果调整抓取目标。整个过程中，Job 的定义可以保持稳定。

<figure><img src="../../media/kubernetes/monitoring-prometheus-operator/702283ee4d92fa580e8a.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

*这是运行时发现路径，不要求 Operator 每新增一个 Pod 就重新生成配置。*

### 2. 从候选地址到采集目标

发现阶段能得到大量信息，例如切片属于哪个 Service、端口叫什么名字、地址指向哪个 Pod。Prometheus 暂时用以 `__meta_kubernetes_` 开头的标签承载这些元数据。下面是一个候选地址在处理前的部分信息。

```text
__address__                                 10.0.1.7:8000
__meta_kubernetes_namespace                 default
__meta_kubernetes_service_name              qwen-service
__meta_kubernetes_service_label_metrics     vllm
__meta_kubernetes_endpointslice_port_name   http
__meta_kubernetes_pod_name                  qwen-a
```

同一个命名空间中可能还有数据库和网关，同一个 Service 也可能暴露多个端口。Prometheus 在开始采集前，依次执行重标记规则（Relabeling），决定保留哪些目标、把哪些元数据带到最终序列中。

下面的原生配置只保留带有 `metrics=vllm` 标签的 Service 的 `http` 端口，并把服务名保存为可查询的 `service` 标签。

```yaml
scrape_configs:
  - job_name: vllm
    scrape_interval: 15s
    kubernetes_sd_configs:
      - role: endpointslice
        namespaces:
          names: [default]
    relabel_configs:
      - source_labels: [__meta_kubernetes_service_label_metrics]
        action: keep
        regex: vllm
      - source_labels: [__meta_kubernetes_endpointslice_port_name]
        action: keep
        regex: http
      - source_labels: [__meta_kubernetes_service_name]
        target_label: service
```

前两条规则依次过滤目标，第三条复制标签。目标重标记完成后，内部的 `__meta_*` 标签会被移除。需要在 PromQL 中使用的命名空间和 Pod 名也可以按相同方式复制。下一节的 Operator 会为常用标签生成相应规则。

另一个位置相近的配置项是 `metric_relabel_configs`。它在响应返回后、样本写入前生效。例如，丢弃某组高基数样本可以减轻存储负担，但本轮 HTTP 请求已经发生。希望完全跳过某个端口，应在目标发现阶段过滤。[Prometheus 配置与服务发现](https://prometheus.io/docs/prometheus/latest/configuration/configuration/)

<figure><img src="../../media/kubernetes/monitoring-prometheus-operator/87b17e77d062b998ec0d.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

*前者控制要不要访问目标；后者控制抓取之后哪些业务样本进入存储。*

## 三、Prometheus Operator：将监控声明转换为运行配置

### 1. 一份配置由谁维护

动态发现解决了地址更新问题。随着服务增多，各团队仍然要向同一份配置追加 Job。推理服务要求每 15 秒抓取一次，网关还需要指定 TLS 参数，另一个批处理服务直接暴露 Pod 端口。任何一次修改都要合并到 Prometheus 最终加载的配置里。

Prometheus Operator 给这些声明提供了独立的 Kubernetes API。安装相应 CRD 和控制器后，应用可以提交自己的采集规则，监控系统的维护者则决定每个 Prometheus 实例接收哪些规则。

| 自定义资源 | 描述的内容 |
| --- | --- |
| `Prometheus` | 实例的副本、存储、版本，以及采集和规则对象的选择范围 |
| `ServiceMonitor` | 通过 Service 发现后端，指定端口、路径、间隔等 |
| `PodMonitor` | 直接按 Pod 标签发现实例，适用于无需 Service 的采集端点 |
| `PrometheusRule` | 定期计算并保存结果的记录规则，以及根据表达式触发的告警规则 |
| `Alertmanager` | 接收告警并组织通知的 Alertmanager 实例 |

例如，可以把一条经常使用的服务级聚合查询写成记录规则。Prometheus 定期计算并保存结果，多个面板便能直接查询新序列。告警规则则根据表达式及持续时间判断是否触发，由 Alertmanager 对收到的告警进行分组、去重、抑制和路由。

### 2. 从资源变化到配置生效

当一份 ServiceMonitor 的采集间隔被修改，Operator 要先找出受影响的 Prometheus 实例，再根据每个实例的选择器收集监控资源。通过校验的端点会生成相应的抓取配置，其中包括服务发现范围、元数据过滤和标签转换。

在常见的 Operator 部署中，生成的 Prometheus 配置以压缩形式保存在 Secret 中。Operator 还维护运行 Prometheus 的 StatefulSet。Pod 内的配置重载组件监视挂载文件的变化，准备实际配置并通知 Prometheus 重新加载。若新配置无法加载，排查时就需要对照生成的配置和进程当前生效的配置。

可以通过观察 Prometheus 不同页面的变化，验证究竟是配置更新还是实例发现更新。把 `interval` 改成 `15s`，应该能在 Prometheus 的 Configuration 页面看到新的抓取间隔。将 Deployment 从两个副本扩到三个，通常只会在 Service Discovery 和 Targets 页面看到第三个地址。[Operator 资源设计](https://prometheus-operator.dev/docs/getting-started/design/) · [配置排查](https://prometheus-operator.dev/docs/platform/troubleshooting/)

<figure><img src="../../media/kubernetes/monitoring-prometheus-operator/98267e45080182ec3dad.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

*示意常见 Operator 配置生成及热重载路径，具体文件、挂载与重载方式依版本和部署而定。*

## 四、ServiceMonitor 实战：三层选择器与端口映射

设 Prometheus 和 ServiceMonitor 位于 `monitoring` 命名空间，应用位于 `default`。目标是让监控系统找到前面的两个 vLLM 实例。此时有三个地方都用到了标签选择器，每一次选择面对的对象都不同。

<figure><img src="../../media/kubernetes/monitoring-prometheus-operator/6ffa4717b591e49b92a7.svg" alt="Prometheus 按 team 选 ServiceMonitor，ServiceMonitor 按 metrics 选 Service，Service 按 app 选 Pod" loading="lazy"><figcaption>Prometheus 按 team 选 ServiceMonitor，ServiceMonitor 按 metrics 选 Service，Service 按 app 选 Pod</figcaption></figure>

*图 2　每行左侧给出选择器的配置位置，右侧给出被匹配对象的标签。前两行决定监控范围，最后一行决定服务有哪些后端。*

### 1. Prometheus 选择监控规则

下面用 `main` 表示一个 Prometheus 实例。示例假定 Operator 和 CRD 已安装，`prometheus` 服务账号已经具备所需的发现权限，两个应用 Pod 已经在运行。

```yaml
apiVersion: monitoring.coreos.com/v1
kind: Prometheus
metadata:
  name: main
  namespace: monitoring
spec:
  replicas: 1
  serviceAccountName: prometheus
  serviceMonitorSelector:
    matchLabels:
      team: inference
```

`serviceMonitorSelector` 匹配 ServiceMonitor 自身的 `metadata.labels`。这里省略了 `serviceMonitorNamespaceSelector`，默认只在 Prometheus 所在的命名空间查找。因此监控规则应当放在 `monitoring`，并带上 `team: inference`。

### 2. ServiceMonitor 选择服务和端口

```yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: qwen
  namespace: monitoring
  labels:
    team: inference
spec:
  namespaceSelector:
    matchNames: [default]
  selector:
    matchLabels:
      metrics: vllm
  serviceDiscoveryRole: EndpointSlice
  endpoints:
    - port: http
      path: /metrics
      interval: 15s
```

`namespaceSelector.matchNames` 将服务发现范围指向 `default`，`selector` 再从中筛出带有 `metrics: vllm` 标签的 Service。若有五个服务带这个标签，同一份规则就能覆盖五个服务。若只希望采集其中一个，还可以增加一个标识服务身份的标签。

这里显式选用了支持 EndpointSlice 的发现方式，需要相应版本的 CRD 和 Prometheus，并给 Prometheus 服务账号授予读取、列举和监听 EndpointSlice 等对象的权限。在仍使用 Endpoints 的部署中，生成的角色和元标签名称会有所不同。[EndpointSlice 迁移说明](https://prometheus-operator.dev/docs/platform/troubleshooting/)

### 3. Service 选择后端

```yaml
apiVersion: v1
kind: Service
metadata:
  name: qwen-service
  namespace: default
  labels:
    metrics: vllm
spec:
  selector:
    app: qwen-service
  ports:
    - name: http
      port: 80
      targetPort: 8000
```

这个 Service 自身带有 `metrics: vllm`，所以能被上一层选中。它又通过 `app: qwen-service` 选择 Pod。仅把 `metrics: vllm` 写进 Pod 模板，ServiceMonitor 就找不到对应的 Service。

端口也有三个容易混淆的值。`endpoints[].port: http` 引用 Service 的端口名，`80` 是客户端访问 Service 的端口，`8000` 是流量最终到达的后端端口。按这里的配置，Prometheus 最终抓取的是 `http://10.0.1.7:8000/metrics` 和 `http://10.0.2.9:8000/metrics`。把监控规则中的 `http` 改成字符串 `"8000"`，匹配的就成了一个名为 `8000` 的 Service 端口。

把前面三个 YAML 片段连起来，可以得到下面的字段对应关系。这里特意将 Service 的访问端口与 Pod 端口设成不同的值，以便看清它们各自的用途。

| 配置位置 | 示例值 | 匹配 / 指向的对象 |
| --- | --- | --- |
| `Prometheus.spec.serviceMonitorSelector` | `team: inference` | ServiceMonitor 的元数据标签 |
| `ServiceMonitor.spec.selector` | `metrics: vllm` | Service 的元数据标签 |
| `Service.spec.selector` | `app: qwen-service` | Pod 的元数据标签 |
| `ServiceMonitor.spec.endpoints[].port` | `http` | Service 的命名端口 |
| `Service.spec.ports[].port` | `80` | Service 对客户端暴露的端口 |
| `Service.spec.ports[].targetPort` | `8000` | 实际后端的端口 |

三个选择器属于三个不同对象，不能相互替代。特别是 `metrics: vllm` 在这个例子中应该出现在 Service 的 `metadata.labels`，而不是仅仅出现在 Pod 标签中。

<figure><img src="../../media/kubernetes/monitoring-prometheus-operator/867db253554570dbddd0.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

*Service 的转发箭头表示逻辑数据路径，不表示 Service 对象本身执行网络转发。Prometheus 按发现结果直接抓取各实例。*

### 4. 两个命名空间选择器

如果团队希望把 ServiceMonitor 与业务一起部署到 `default`，可以把监控规则移过去，省略它自己的 `namespaceSelector`，同时允许 Prometheus 在 `default` 中查找监控规则。需要修改的字段分别属于两个对象。

| 字段 | 选择范围 | 省略时 | 扩展范围的写法 |
| --- | --- | --- | --- |
| `Prometheus.spec.serviceMonitorNamespaceSelector` | 去哪里找 ServiceMonitor | Prometheus 所在命名空间 | 按 Namespace 标签筛选，`{}` 表示全部命名空间 |
| `ServiceMonitor.spec.namespaceSelector` | 去哪里发现 Service | ServiceMonitor 所在命名空间 | `matchNames` 指定名称列表，`any: true` 覆盖全部 |

还有一个独立的范围限制来自 `Prometheus.spec.serviceMonitorSelector`。在 Operator 管理的配置中，`{}` 匹配范围内的全部 ServiceMonitor，`null` 不选取此类资源。若所有发现类选择器都为 `null`，还涉及旧版非托管配置模式。具体部署应以实际 CR 的字段为准。[Prometheus Operator API](https://prometheus-operator.dev/docs/api-reference/api/)

## 五、Helm 与 kube-prometheus-stack：从 values 到生效配置

直接安装 `prometheus-community/prometheus` 时，Chart 可以直接管理 Prometheus Server 的配置。使用 `kube-prometheus-stack` 时，Helm 先渲染出 Prometheus 等资源，Operator 再据此生成运行时配置。排查选择器问题时，多出来的这一步很重要。

例如，平台通过父 Chart 引入 `kube-prometheus-stack`，依赖没有设置别名。若希望收集各命名空间中由应用自行维护的全部 ServiceMonitor，可以在父 Chart 的 `values.yaml` 中写入以下配置。

```yaml
kube-prometheus-stack:
  prometheus:
    prometheusSpec:
      serviceMonitorSelectorNilUsesHelmValues: false
      serviceMonitorSelector: {}
      serviceMonitorNamespaceSelector: {}
```

独立安装子 Chart 时从 `prometheus:` 开始写即可。若父 Chart 给依赖设置了别名，最外层使用相应别名。这份配置演示全范围发现，和上一节只收集推理团队规则的部署是两种选择。

`serviceMonitorSelectorNilUsesHelmValues` 属于 Chart 模板。模板把空映射视为空值，当该开关为 `true`，即使在 values 里写了 `serviceMonitorSelector: {}`，渲染结果也可能是下面这样。

```yaml
spec:
  serviceMonitorSelector:
    matchLabels:
      release: monitoring
```

假设 Release 名为 `monitoring`，只有 `team: inference` 的 ServiceMonitor 就会被排除。关掉这个回退逻辑才会按上例生成空选择器。若希望限定团队范围，也可以直接传入非空的 `matchLabels`，清楚表达筛选条件。[Chart 的 Prometheus 模板](https://github.com/prometheus-community/helm-charts/blob/main/charts/kube-prometheus-stack/templates/prometheus/prometheus.yaml)

在依赖已准备好的父 Chart 目录中，可以依次核对本次渲染、已安装版本的清单和集群中的对象。

```bash
helm template monitoring . -n monitoring -f values.yaml
helm get manifest monitoring -n monitoring
kubectl -n monitoring get prometheus -o yaml
```

第一份输出能验证 values 的层级和模板分支，第二份反映上次安装或升级提交的内容，第三份才是 Operator 当前读到的声明。Chart 版本变化时，沿着这个顺序核对，往往比反复修改 ServiceMonitor 标签更快。

将这几层当成不同的事实来源，可以避免在错误的位置修改配置：

| 层次 | 应该观察什么 | 能说明什么 |
| --- | --- | --- |
| Helm values | `helm template` | 本次输入将渲染成什么资源 |
| 已安装 Release | `helm get manifest` | 上次 Helm 提交的清单 |
| Kubernetes API | `kubectl get prometheus -o yaml` | Operator 此刻能读到的实例声明 |
| Prometheus Configuration | 当前实际加载的配置 | 监控规则是否已经生成并生效 |
| Prometheus Targets | 目标集合、标签和抓取结果 | 运行时是否发现并成功访问目标 |

其中，前几层验证配置是否正确传递，最后一层验证采集是否成功。即使 values 完全正确，仍可能因权限、端点或网络问题无法抓取。

## 六、PromQL 实践：先验证采集完整性，再计算服务指标

### 1. 先核对实例集合

在 Prometheus 的 Targets 页面找到对应采集任务，确认实际地址、最后抓取时间、错误信息和最终标签。以下查询沿用第四节的 Service，假定目标标签里已有 `namespace`、`service` 和 `pod`。

```promql
up{namespace="default", service="qwen-service"}
```

`up` 由 Prometheus 根据抓取结果生成。两个目标各有一条值为 1 的序列，说明两个目标最近一次抓取都成功了。若只有一条值为 1 的序列，另一个目标可能根本没进入抓取列表。此时即使面板显示成功率 100%，算出来的服务总负载仍可能只覆盖一半副本。

```promql
count by (pod, instance) (
  up{namespace="default", service="qwen-service"}
)
```

在单个 Prometheus 实例、每个 Pod 只有一个指标端口的前提下，每组通常只有一条。若同一地址出现两次，展开原始序列对比 `job`、`endpoint` 等标签，再去 Targets 对照抓取池。两份相互重叠的监控规则可能分别抓取了同一端点，直接求和会重复计数。

### 2. 请求数、生成速率与首 Token 延迟

确认采集范围后，先保留 Pod 维度观察负载分布。对于开头的两个副本，第一条表达式得到 18 和 6，第二条得到 24。

```promql
sum by (pod) (
  vllm:num_requests_running{namespace="default", service="qwen-service"}
)
```

```promql
sum(vllm:num_requests_running{namespace="default", service="qwen-service"})
```

如果想看生成速度，需要计算 Counter 在一段时间内的增长率。下面的结果以 Token/s 为单位。

```promql
sum(
  rate(vllm:generation_tokens_total{namespace="default", service="qwen-service"}[2m])
)
```

`rate` 先在各条序列上识别计数器重置，再估算每秒增长量。若先把计数器加在一起，一个实例重启造成的下降可能被另一个实例的增长抵消，求和后便很难恢复每个实例实际生成了多少 Token。

要观察首 Token 延迟，可以使用 vLLM 暴露的经典直方图。以下查询计算最近五分钟全服务的 P95，返回单位为秒。

```promql
histogram_quantile(
  0.95,
  sum by (le) (
    rate(vllm:time_to_first_token_seconds_bucket{
      namespace="default", service="qwen-service"
    }[5m])
  )
)
```

`le` 表示桶的上界。假设有 100 次观测，其中 91 次在 0.2 秒内返回首个 Token，98 次在 0.5 秒内返回，那么第 95 百分位落在这两个边界之间。函数依据桶内分布假设进行插值，桶越宽，估计值就越依赖这一假设。[PromQL 函数说明](https://prometheus.io/docs/prometheus/latest/querying/functions/)

### 3. 查询结果中的零、空值与部分缺失

对于一个用于自动扩缩容的服务级查询，下面四种情况不能混为一谈。

| 场景 | 运行中请求数序列 | `sum(...)` 结果 | 应如何理解 |
| --- | --- | --- | --- |
| 两个实例均繁忙 | A=18，B=6 | 24 | 当前采到的总负载 |
| 两个实例均空闲 | A=0，B=0 | 0 | 有数据，且观测到零负载 |
| 两个实例都未采到有效序列 | 无 | 空向量 | 无法从该查询判断实际负载 |
| 只采到 A | A=18 | 18 | 返回合法数值，但可能低估真实负载 |

因此，不能只盯住业务数值，还要检查目标数量、`up`、抓取时间以及期望覆盖的实例。`or vector(0)` 一类的补零表达式可能适合特定展示需求，但若空结果代表采集失败，将它无条件变成零会掩盖伸缩所需的错误信号。

### 4. 当查询结果不符合预期

| 现象 | 最先核对的证据 | 常见原因 |
| --- | --- | --- |
| 生效配置中找不到采集任务 | Prometheus CR、ServiceMonitor 标签与事件 | 命名空间不在范围内、Helm 增加了筛选条件、规则校验失败 |
| 有抓取任务，Targets 中没有实例 | Service Discovery 中的候选目标和被丢弃的标签 | Service 标签或端口名不匹配、切片为空、发现权限不足 |
| 地址正确，目标显示 DOWN | Targets 中的 Last Error | 端口未监听、路径错误、网络策略、协议或认证不匹配 |
| `up=1`，业务查询为空 | 单个 Pod 的原始响应和最终标签 | 指标版本不同、尚无对应观测、样本被过滤、查询条件过窄 |
| 实例数增加后总量异常 | 每个地址的抓取池和原始序列 | 重复采集、遗漏实例或跨服务聚合 |

若怀疑某个实例没有暴露指标，可以把端口转发到具体的 Pod。假设实际 Pod 名为 `qwen-a`，在一个终端运行转发命令，在另一个终端读取响应。

```bash
kubectl -n default port-forward pod/qwen-a 18000:8000
```

```bash
curl -s http://127.0.0.1:18000/metrics
```

原始响应能确认应用暴露了哪些指标和标签。对照 Targets 里的目标标签，再回到 PromQL，只输入指标名，逐个增加筛选条件，就能判断是哪一步丢掉了序列。对于计数器，还要给范围查询留出至少两个有效样本。一个刚被发现的实例可能已经有 `up=1`，但暂时算不出 `rate`。

回到最初的两个副本。若它们都正常报告空闲，求和会得到数值 0。若选择器写错，输入集合为空，`sum` 返回空向量。仪表盘可以把两种情况画成不同状态。当查询结果开始参与副本数决策时，这个区别也得保留下来，否则一次采集异常就可能被解释为负载消失。

<figure><img src="../../media/kubernetes/monitoring-prometheus-operator/75b98b18b305ba792522.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

*不要直接从异常的总量猜测原因，应先确认配置、发现、抓取、查询四个环节是否完整。*

## 七、小结：从可观测性走向控制输入

Prometheus Operator 解决的是监控配置的声明式管理，Prometheus 解决的是实例发现与时序数据处理，PromQL 解决的是如何将数据转换成业务问题的答案。三者组合之后，业务团队可以随应用发布采集规则，而不必为每个 Pod 手工维护地址。

当指标只用于展示时，错误聚合可能导致仪表盘误读；当指标用于 HPA 或 KEDA 时，同样的错误还可能导致实际容量决策出错。因此，把一条查询交给自动扩缩容之前，至少要确认它的**单位正确、对象范围正确、采集完整、异常语义明确**。下一篇 HPA 与 KEDA 的笔记将从这里继续：同一个服务总并发，如何被换算成期望副本数。

## 附录 · 源码阅读路线

沿着 `port: http` 追踪一次配置生成，再看一个新 Pod 如何加入已有任务，就能分别看到 Operator 和 Prometheus 各自维护的状态。

| 观察点 | 阅读入口 |
| --- | --- |
| 哪些监控资源进入实例配置 | [Prometheus Server 控制器](https://github.com/prometheus-operator/prometheus-operator/tree/main/pkg/prometheus/server) 与 [监控资源选择逻辑](https://github.com/prometheus-operator/prometheus-operator/blob/main/pkg/prometheus/resource_selector.go) |
| 端口名和标签怎样转成过滤规则 | [promcfg.go](https://github.com/prometheus-operator/prometheus-operator/blob/main/pkg/prometheus/promcfg.go) 中的 `generateServiceMonitorConfig` |
| EndpointSlice 更新后怎样生成候选目标 | [endpointslice.go](https://github.com/prometheus/prometheus/blob/main/discovery/kubernetes/endpointslice.go) 与 [Kubernetes 服务发现实现](https://github.com/prometheus/prometheus/tree/main/discovery/kubernetes) |
| 候选目标怎样被保留、抓取和写入 | [target.go](https://github.com/prometheus/prometheus/blob/main/scrape/target.go) 和 [scrape.go](https://github.com/prometheus/prometheus/blob/main/scrape/scrape.go) |

进一步阅读　[EndpointSlice](https://kubernetes.io/docs/concepts/services-networking/endpoint-slices/) · [Prometheus 数据模型](https://prometheus.io/docs/concepts/data_model/) · [vLLM 指标](https://docs.vllm.ai/en/stable/usage/metrics/)
