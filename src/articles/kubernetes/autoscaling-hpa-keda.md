---
title: Kubernetes 自动扩缩容机制与 HPA、KEDA 实现原理
date: 2026-12-14
description: 从 CPU 利用率和服务总并发推导副本数，分析 HPA 的稳定窗口、Scale 子资源，以及 KEDA 接入 Prometheus 和从零唤醒的机制。
tags:
  - kubernetes
  - autoscaling
  - hpa
  - keda
  - prometheus
sourceId: e1649d8ee6ada8f8a8da8588eab161d98297c2fd0f9ee0d1f490617ae9b4cc43
---

一个服务有两个副本，分别正在处理 18 个和 6 个请求。若希望每个副本平均承担 8 个请求，当前总量 24 就对应 3 个副本。但假如流量几秒后回落，第三个 Pod 可能还没准备好，服务又只需要更少的副本了。

这说明自动扩缩容不仅是一个除法问题。它还需要考虑数据何时采到、负载是否持续、实例何时真正可用，以及调整过快会不会引起副本反复变化。

Kubernetes 将这件事拆成两类控制循环：工作负载控制器负责维持声明的副本数；Horizontal Pod Autoscaler（HPA，水平自动扩缩容器）则负责根据观测信号修改这个声明。KEDA 在此基础上接入外部事件和指标，并处理允许缩到零时的激活过程。

> 本文从 CPU 指标推导 HPA 的基本算法，再逐步深入缺失数据处理、稳定窗口、Scale 子资源、外部指标以及 KEDA 的实现。源码分析以 Kubernetes v1.34.0 与 KEDA v2.18.0 为基线，配置示例用于理解机制，不代表生产环境的推荐阈值。

## 0. 整体架构：三个层次的弹性控制

假设应用每个 Pod 申请 2 核 CPU，当前有两个副本。增加一个副本、提高每个副本的 CPU 申请量、给集群增加一台节点，都可能改善服务能力，所需的操作却分别发生在三个层次。

| 机制 | 调整对象 | 解决的问题 |
| --- | --- | --- |
| HPA | 工作负载的期望副本数 | 需要多少个实例分担负载 |
| VPA | 容器的资源请求量等 | 单个实例适合分配多少资源 |
| Cluster Autoscaler | 节点组的节点数 | 哪些待调度 Pod 可以通过增加节点获得资源 |

对于能横向分担请求的服务，可以先让 HPA 根据负载调整副本数。如果新 Pod 因资源不足而无法调度，节点扩缩容组件再根据调度约束、节点规格和节点组上限判断能否补充节点。

<figure><img src="../../media/kubernetes/autoscaling-hpa-keda/85a82cf6741bf74ae4e3.svg" alt="HPA 经资源指标 API 或 KEDA 提供的外部指标 API 读取数据，再通过 Scale 接口写入副本数" loading="lazy"><figcaption>HPA 经资源指标 API 或 KEDA 提供的外部指标 API 读取数据，再通过 Scale 接口写入副本数</figcaption></figure>

*图 1　左侧是资源用量的来源，中间是业务指标的一种接入方式。右侧的 ScaledObject 用来声明事件源和伸缩目标。箭头表示数值或配置的传递方向。*

HPA 可以直接利用 CPU 用量，也能接收队列长度、服务总并发等业务指标。后者需要有人把数据源里的数值转换成 Kubernetes 能查询的指标。KEDA 提供了这类适配能力，还能在应用没有运行实例时监听外部事件。先看最容易测量的 CPU，就可以理解 HPA 如何使用一个指标。

需要特别区分三种数量：期望副本（desired）、控制器报告的观测副本（observed）与就绪副本（ready）。HPA 主要改变第一种，工作负载控制器推动第二种接近第一种，调度、启动、探针与服务发现决定第三种何时可用。对于 GPU 推理服务，这些阶段相隔数分钟也并不罕见。

<figure><img src="../../media/kubernetes/autoscaling-hpa-keda/0bad99b5dbd00a687e12.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

*HPA 扩的是工作负载副本数，不是 GPU 或节点数量。节点扩容是另一条控制循环。*

## 一、HPA 的 API 与指标来源

### 1. 把伸缩策略绑定到工作负载

假设 `web` 是一个已经存在的 Deployment，每个 Pod 只有一个业务容器，资源配置如下。

```yaml
resources:
  requests:
    cpu: 500m
  limits:
    cpu: 1000m
```

`500m` 表示半个 CPU 核，`1000m` 表示一个核。希望每个副本平均使用其 CPU Request 的 60%，并允许服务在 2 到 10 个副本之间伸缩，可以创建下面的对象。

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: web
  namespace: default
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: web
  minReplicas: 2
  maxReplicas: 10
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 60
```

`scaleTargetRef` 给出目标的 API 版本、类型和名称，目标与 HPA 位于同一命名空间。控制器通过目标的 `/scale` 接口读取期望副本、观测副本和 Pod 选择器，再根据选择器确定需要查看哪些 Pod。

对于这里的 Resource 指标，Metrics Server 从各节点的 kubelet 获取资源用量，通过 `metrics.k8s.io` 提供近期采样。HPA 控制器默认约每 15 秒执行一次同步。指标自身也有采样窗口和刷新周期，连续两轮协调可能读到同一批样本。

从配置到执行，需要区分 HPA 对象和 HPA Controller。前者是保存伸缩目标、指标与行为策略的 Kubernetes API 对象；后者通常运行在控制平面，反复执行读取、计算和写入。

| 配置字段 | 对应的运行时问题 |
| --- | --- |
| `scaleTargetRef` | 应该调整哪个资源？ |
| `minReplicas` / `maxReplicas` | 允许多少副本？ |
| `metrics` | 用什么指标衡量需求，目标是多少？ |
| `behavior` | 建议值应该以多快的速度生效？ |

此例尚未配置 `behavior`，因此采用集群和 API 的默认伸缩行为。15 秒是默认同步周期，并不是扩容必然在 15 秒内完成的承诺。

### 2. CPU 利用率的分母

一个 Pod 在采样窗口内平均使用 `400m` CPU，占它申请的 `500m` 的 80%，占上限 `1000m` 的 40%。这里 HPA 使用的是前一个比例。因此，60% 的目标对应每个副本平均使用 `300m` CPU。

当多个 Pod 的 Request 不同，直接把各自的利用率做算术平均可能会算错。以两个副本为例，A 申请 `500m`、使用 `400m`，B 申请 `1000m`、使用 `500m`。A 和 B 的利用率分别为 80% 和 50%，而 HPA 在资源利用率路径上使用的总体比例为

$$
U = \frac{\sum_i \mathrm{usage}_i}{\sum_i \mathrm{request}_i}
  = \frac{400+500}{500+1000} = 60\%.
$$

较大的副本在分母中占的权重更大。相应地，即便流量和 CPU 消耗都没变，仅调高 Request 也会降低利用率。若相关容器缺少 CPU Request，控制器可能无法算出这个指标。对于带有日志代理等辅助容器的 Pod，还可以用 `ContainerResource` 单独跟踪业务容器。[HPA 指标与算法](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)

<figure><img src="../../media/kubernetes/autoscaling-hpa-keda/3c0cbf87a7245cf3b3b8.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

*逻辑时序图省略了 API 聚合代理和缓存等细节，指标查询经 Kubernetes API 完成。*

## 二、HPA 算法：从指标比例到副本建议

### 1. 从现有负载推算所需容量

回到规格相同的 `web` 服务。设 3 个就绪副本各用 `400m`，总共使用 `1200m`。每个副本的目标用量为 `300m`，分担同样的工作量需要 `1200 / 300 = 4` 个副本。

把这一步抽象为一般公式。设当前有 `N` 个可比的副本，平均负载为 `M`，单副本目标为 `T`。短时间内总负载近似稳定且可以重新分摊时，服务总需求约为 `N × M`。用单副本目标容量去除总需求，就能估算需要多少副本。副本必须取整数，因此向上取整：

$$
N_{\mathrm{desired}} = \left\lceil N \times \frac{M}{T} \right\rceil
= \left\lceil 3 \times \frac{80\%}{60\%} \right\rceil = 4.
$$

如果第四个副本就绪后流量能够均匀分配，每个副本将使用约 `300m`，下一次观测的利用率便会接近 60%。整个过程依赖一个假设，增加副本能够降低单个副本的负载。若每个副本启动后都要独立加载同样大小的缓存，单副本内存占用就很难随着扩容下降。

### 2. 接近目标时为什么不调整

当前有 3 个副本，CPU 利用率为 62%，目标为 60%。直接代入公式得到 3.1，向上取整就是 4。一次很小的波动会让实例数增加三分之一。

HPA 在比较负载与目标的比值时引入容差（Tolerance）。以默认 0.1 为例，`62 / 60 ≈ 1.033` 落在容差范围内，因此保留当前副本数。反过来，利用率降到 50% 时，比值虽已离开容差范围，`3 × 50 / 60 = 2.5` 向上取整仍为 3。**容差作用于负载比值，取整作用于副本数。** 两者都可能让副本数保持原值。

### 3. 新副本还没有指标

假如刚启动的第四个 Pod 尚未产生有效样本，已有三个副本仍各使用 `400m`。只看三条样本，平均利用率还是 80%。如果把这个平均值乘以四个副本，就相当于假定新实例也已经承担了同样的负载。

对于逐 Pod 的资源指标，控制器会区分正常采样、缺失样本、尚未就绪和应当忽略的 Pod。CPU 路径还会结合启动时间、Ready 转换时间和采样窗口，减少初始化阶段的高 CPU 用量对决策的影响。

先根据有效样本判断伸缩方向，再保守地补算缺失值。扩容方向上，缺失样本按零用量处理，需要纳入复算的未就绪 Pod 也按零计算。上例复算后，总用量仍为 `1200m`，四个 Pod 合计申请 `2000m`，利用率恰好回到 60%，这轮就无需再扩。

缩容时则要避免低估仍在工作的实例。例如，Kubernetes v1.34 的 `GetResourceReplicas` 对缺失样本采用 Request 的 100% 与目标利用率中的较大者。若复算使方向反转，或比值回到容差范围内，控制器会保留当前数量。HPA 状态中报告的原始平均值与最终决策因而可能看起来不一致。[资源指标复算逻辑](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/controller/podautoscaler/replica_calculator.go)

将新副本尚未产生指标时的两种计算方式放在一起，更容易看清保守复算的目的。

| 计算方式 | 总 CPU 用量 | 纳入的 Request | 利用率 | 本轮建议（简化） |
| --- | ---: | ---: | ---: | ---: |
| 只看 3 个有效样本，然后错误乘以 4 | 1200m | 1500m | 80% | 6 |
| 扩容方向对第 4 个缺失样本按 0 补算 | 1200m | 2000m | 60% | 4 |

第一行只是说明一种朴素算法为什么可能过度扩容，并非 HPA 源码的实际计算方式。第二行体现了原稿所述的保守处理：新容量正在形成时，不应直接把旧副本的平均压力套到所有副本上。

### 4. 多个指标如何共同决定容量

假设 CPU 建议 4 个副本，业务并发建议 6 个。要同时满足两个目标，就需要选取较大的建议值 6。这个规则也影响指标异常时的行为。

| 当前副本 | CPU 建议 | 业务指标建议 | 本轮结果，暂不计限速与稳定窗口 |
| ---: | ---: | ---: | --- |
| 4 | 3 | 6 | 可以扩至 6 |
| 4 | 2 | 3 | 可以缩至 3 |
| 4 | 2 | 获取失败 | 暂停缩容，缺失的指标可能仍然需要 4 个或更多副本 |
| 4 | 6 | 获取失败 | 有效指标已经支持扩容，可以扩至 6 |

这也解释了为什么监控查询返回空向量时需要谨慎处理。若适配器把采集失败转成了合法的零值，HPA 就无法利用上述错误处理逻辑。

<figure><img src="../../media/kubernetes/autoscaling-hpa-keda/c5571850a56852442e07.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

*此图聚焦常见正副本指标计算路径，省略了特殊边界与源码分支；实际实现可能直接处理超出上下限等情形。*

## 三、行为策略：避免副本振荡与限制调整速度

一次协调得出的建议只反映当前所见。假设服务有 6 个副本，短暂的流量低谷让建议值降为 2。两分钟后流量恢复，如果刚刚释放了 4 个实例，现在就得等它们重新启动。

### 1. 保留近期的容量建议

缩容稳定窗口（Stabilization Window）让控制器在最近一段时间的建议中取较高值。下面设窗口为 300 秒，为了便于观察，图中每隔 90 秒保留一个有代表性的建议值，其余时刻没有更高的建议。

<figure><img src="../../media/kubernetes/autoscaling-hpa-keda/c7c7bb58473be3b65d3f.svg" alt="300 秒窗口沿时间移动，早期 6 个副本的建议移出后，窗口最高值变为 3" loading="lazy"><figcaption>300 秒窗口沿时间移动，早期 6 个副本的建议移出后，窗口最高值变为 3</figcaption></figure>

*图 2　假定初始有 6 个副本。到第 270 秒，窗口仍覆盖第 0 秒的建议。到第 360 秒，6 已经过期，但第 180 秒的 3 仍然有效。图中暂时忽略速率限制。*

在第 360 秒，即使最新建议是 2，这轮也只会缩至 3。再过一段时间，若没有新的高值，才可能继续缩到 2。稳定窗口保存的是近期建议，低负载持续多久能触发缩容，取决于上一次较高建议出现的时刻。扩容方向也可设置窗口，此时选择近期较低的建议，以过滤短暂尖峰。

### 2. 限制一个时间段内允许改变的副本数

若服务从 20 个副本降到 3 个，即使需求下降已经持续很久，一次终止 17 个实例仍可能影响在途请求。HPA 的 `behavior` 可以进一步限制每个方向的变化速度。下面是可以放入 HPA `spec` 的一段配置。

```yaml
behavior:
  scaleUp:
    stabilizationWindowSeconds: 0
    selectPolicy: Max
    policies:
      - type: Pods
        value: 4
        periodSeconds: 60
      - type: Percent
        value: 100
        periodSeconds: 60
  scaleDown:
    stabilizationWindowSeconds: 300
    policies:
      - type: Pods
        value: 1
        periodSeconds: 60
```

假设过去一分钟没有伸缩事件，当前有 3 个副本，两条扩容策略分别允许增加 4 个和 3 个。`Max` 选取允许变化较大的策略，因此即使计算出需要 10 个，这一轮也只能从 3 增加到 7。下一次同步发生在 15 秒后，上一轮增加的 4 个仍在最近一分钟的记录中，不能立刻再用一遍全部额度。

缩容同时受两条约束。先在 300 秒窗口中保留近期高值，再按最近 60 秒最多减少一个副本的速度执行。前者决定何时有足够依据释放容量，后者限制集中释放容量的幅度。最终值还要落在 `minReplicas` 与 `maxReplicas` 之间。

### 3. 容差、稳定窗口与速率限制的区别

| 机制 | 关注的量 | 主要目的 | 示例 |
| --- | --- | --- | --- |
| 容差 | 当前指标与目标的比值 | 忽略微小波动 | 62% 对目标 60%，不变 |
| 稳定窗口 | 近期推荐副本数 | 过滤短暂负载变化 | 最新建议 2，但窗口内最高为 3，暂不缩到 2 |
| 速率策略 | 最近实际伸缩事件 | 限制短时间内的变化量 | 每 60 秒最多缩一个 |
| 副本上下限 | 最终副本数 | 维持业务及资源边界 | 不少于 2，不多于 10 |

它们是不同的约束，不应把缩容稳定窗口理解成每次缩容前固定睡眠 300 秒，也不应把 `periodSeconds` 理解成 HPA 的同步周期。源码中的归一化逻辑需要结合已有建议历史和实际伸缩事件来理解。

## 四、Scale 子资源：解耦容量决策与工作负载实现

### 1. HPA 实际写入了什么

一次扩容从 3 调整到 4，HPA 不需要知道镜像、端口或 Pod 模板。对 Deployment，可以直接读取这个接口。

```bash
kubectl get --raw /apis/apps/v1/namespaces/default/deployments/web/scale
```

在目标已修改、第四个副本尚未被工作负载控制器观测到的短暂时刻，响应的关键字段可能如下。

```yaml
apiVersion: autoscaling/v1
kind: Scale
metadata:
  name: web
  namespace: default
spec:
  replicas: 4
status:
  replicas: 3
  selector: app=web
```

`Scale.spec.replicas` 是可以修改的期望值，`status.replicas` 是目标资源报告的观测值，`status.selector` 用于确定对应的 Pod 集合。Deployment 的观测副本数包括已经创建但尚未 Ready 的副本。要判断第四个副本是否可以接收请求，还需查看 Deployment 的 `readyReplicas` 和服务端点。

### 2. 让自定义资源也支持伸缩

假设一个 InferenceService 控制器负责把推理服务声明转换成 Deployment。它每次协调都会将 `InferenceService.spec.replicas` 同步到下游。若 HPA 直接扩容 Deployment，下一次协调就可能按旧的推理服务声明把副本数改回去。

可以把 HPA 的目标上移到 InferenceService。为此，在 CRD 的 `spec.versions[]` 对应版本下声明以下映射，并在 Schema 中定义相应的字段及类型。

```yaml
subresources:
  status: {}
  scale:
    specReplicasPath: .spec.replicas
    statusReplicasPath: .status.replicas
    labelSelectorPath: .status.selector
```

API Server 据此构造统一的 Scale 视图。HPA 更新 `Scale.spec.replicas`，效果就是修改 CR 的 `spec.replicas`。自定义控制器继续沿用原先的协调逻辑，同时负责把下游状态写回 CR。一个将总副本与就绪副本分别记录的实现可以写成这样。

```go
svc.Status.Replicas = deployment.Status.Replicas
svc.Status.ReadyReplicas = deployment.Status.ReadyReplicas
svc.Status.Selector = metav1.FormatLabelSelector(deployment.Spec.Selector)
return r.Status().Update(ctx, svc)
```

选择器要序列化成 `app=web` 这样的字符串。即使使用的是与 Pod 无直接归属关系的外部指标，Kubernetes v1.34 的 HPA 控制器也会在进入具体指标分支前校验目标选择器。能用 `kubectl scale` 改副本数，只能验证写入路径，还需要检查返回的 `status.selector` 能否正确选中 Pod。[CRD 的 Scale 子资源](https://kubernetes.io/docs/tasks/extend-kubernetes/custom-resources/custom-resource-definitions/)

<figure><img src="../../media/kubernetes/autoscaling-hpa-keda/5298f562ad857f8d1d9e.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

*HPA 写上游期望状态，Operator 写下游资源；两者不应反复竞争同一个 Deployment 副本字段。*

## 五、指标 API 与目标语义：Value 和 AverageValue

### 1. 指标描述谁，目标又按什么单位给出

CPU 示例中，Kubernetes 已经知道每个 Pod 消耗了多少 CPU。换成每秒 HTTP 请求量，数据可能保存在 Prometheus 里，还需要确定查询返回的是每个 Pod 各自的值，还是整个服务的总量。

| 指标来源 | 典型例子 | 常用目标形式 |
| --- | --- | --- |
| `Resource` / `ContainerResource` | Pod 或指定容器的 CPU、内存 | `Utilization`、`AverageValue` |
| `Pods` | 每个 Pod 每秒处理的请求数 | `AverageValue` |
| `Object` | 某个 Ingress 的总请求速率 | `Value`、`AverageValue` |
| `External` | 消息队列深度、外部系统报告的服务总并发 | `Value`、`AverageValue` |

`Pods` 和 `Object` 通过 `custom.metrics.k8s.io` 获取，指标与 Kubernetes 对象相关联。`External` 通过 `external.metrics.k8s.io` 获取，指标可以来自集群外，也可以来自集群内的 Prometheus。这里的“外部”描述的是指标与 Kubernetes 对象的关联方式。

Prometheus Adapter 可以根据规则发现序列、把标签关联到 Kubernetes 资源，并将指标请求转换为 PromQL。配置 `Pods` 指标时，需要查询结果能按 Pod 对应回去。只返回整个队列的一个数字，使用 External 往往更直接。

### 2. 同样的 24，为什么可能得到 3 或 6

回到开头。两个实例各有 18 和 6 个运行中请求，采集系统返回总量 `Q = 24`。若目标是每个副本平均承接 `T = 8` 个请求，应该选用 External 的 `AverageValue`。当前两个副本平均各有 12 个请求，代入公式可得

$$
\left\lceil N \times \frac{Q/N}{T} \right\rceil
= \left\lceil \frac{Q}{T} \right\rceil
= \left\lceil \frac{24}{8} \right\rceil = 3.
$$

如果副本增加到 3，总量仍为 24，平均值就降到 8，下一轮可以稳定在 3。前提是采集端返回了总量。若在 PromQL 中先算出平均值 12，再把 12 作为总量交给 HPA，结果就变成 `ceil(12 / 8) = 2`，扩容机会也就错过了。

若把目标类型换成 `Value`，含义就变成希望**指标本身**降到 8。假设两个副本都已就绪，控制器用整体比值 `24 / 8 = 3` 放大当前数量，得到 6。若加副本后总并发仍维持 24，下一轮还会继续建议扩容。使用这种目标前，需要确认被观测的量会怎样响应副本变化。

将例子中的三个结果并排比较，就能理解为什么配置 PromQL 时必须先明确目标的单位。

| 查询返回的量 | 目标类型 | 目标值 | 简化推荐副本（当前 2 个） |
| --- | --- | ---: | ---: |
| 服务总量 24 | `AverageValue` | 8 请求/副本 | 3 |
| 已经求过均值的 12 | `AverageValue` | 8 请求/副本 | 2（重复做了归一化） |
| 服务总量 24 | `Value` | 整体目标 8 请求 | 6 |

这组计算假定副本正常就绪、不考虑上下限与其他行为策略。对于服务总并发、全局积压等能够分摊的存量，通常首先考虑“总量 ÷ 单副本目标”的语义；对于 `Value`，则要分析增加副本后整个指标值是否真的会下降。

## 六、KEDA 实现：外部指标适配与从零激活

### 1. 从 ScaledObject 到 HPA

假设 `qwen-service` 是一个直接由 Deployment 承载的应用，Prometheus 已经在采集每个实例的运行中请求数。希望按每副本 8 个运行中请求伸缩，可以在安装 KEDA 后提交下面的 ScaledObject。这里使用示例服务地址和教学阈值。

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: qwen-concurrency
  namespace: default
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: qwen-service
  minReplicaCount: 1
  maxReplicaCount: 6
  triggers:
    - type: prometheus
      metricType: AverageValue
      metadata:
        serverAddress: http://prometheus.monitoring.svc:9090
        query: sum(vllm:num_requests_running{namespace="default",service="qwen-service"})
        threshold: "8"
        ignoreNullValues: "false"
```

KEDA Operator 协调 ScaledObject，生成指向 `qwen-service` 的 HPA。打开生成的 HPA，可以看到一条 External 指标及其目标值 8。Prometheus 地址和查询表达式保留在 ScaledObject 中，HPA 按指标名和选择条件向 Kubernetes 请求数值。

这次请求经聚合 API 到达 KEDA Metrics Server，KEDA 通过 Prometheus Scaler 获取查询结果。若总数为 24，HPA 看到的每副本当前值是 12，目标为 8，因此建议将副本数从 2 调整到 3。工作负载控制器随后根据更新后的 `/scale` 创建第三个实例。

Prometheus Scaler 要求查询产生单个数值。保留 `by (pod)` 会在扩容后返回多条序列，容易出现单副本时正常、第二个副本上线后取值失败的现象。示例先按命名空间和服务限定范围，再求和。`ignoreNullValues: "false"` 让空结果走错误路径，正常空闲由应用明确报告 0。[KEDA Prometheus Scaler](https://keda.sh/docs/2.18/scalers/prometheus/)

<figure><img src="../../media/kubernetes/autoscaling-hpa-keda/cd9ed9779255ad0dcd90.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

*逻辑时序按未启用指标缓存的常见路径绘制；配置对象经 API Server 传递。*

### 2. 从零唤醒需要独立的信号

上例把最小副本数设为 1。最后一个 vLLM Pod 消失后，提供 `num_requests_running` 的进程也随之消失。即便此时有用户发来请求，已经停止的进程也无法把它记录到自己的指标里。

换成独立消息队列就不同了。消费者全部停止后，生产者仍能写入消息，队列仍能报告积压。假设允许缩到零，`activationThreshold` 为 0，`threshold` 为 8，使用每副本目标。第一条消息入队后，KEDA 发现积压严格大于激活阈值，先把消费者从 0 唤醒到 1。随后队列增长到 24 条，HPA 再按每个消费者分担 8 条的目标计算出 3 个副本。

| 阶段 | 主要决策者 | 相关时间参数 |
| --- | --- | --- |
| 0 → 1 | KEDA 检查触发器是否活跃 | `pollingInterval` 默认 30 秒 |
| 1 ↔ N | HPA 读取指标并更新 Scale | HPA 同步周期、容差、稳定窗口和速率策略 |
| 活跃结束后回到 0 | KEDA 检查所有触发器及冷却条件 | `cooldownPeriod` 默认 300 秒，针对缩到零 |

当应用运行时，HPA 仍按自己的同步周期请求指标。若开启 KEDA 的指标缓存，HPA 可能读到最近一次轮询缓存的值。将 `cooldownPeriod` 调成 30 秒，也不会把从 6 缩到 2 的 HPA 稳定窗口改成 30 秒。要调整正副本区间的行为，可在 `advanced.horizontalPodAutoscalerConfig.behavior` 中声明第三节的策略。[ScaledObject 参考](https://keda.sh/docs/2.18/reference/scaledobject-spec/) · [激活与伸缩](https://keda.sh/docs/2.18/concepts/scaling-deployments/)

<figure><img src="../../media/kubernetes/autoscaling-hpa-keda/3a9ccc868d61df6fa74d.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

*0 与正副本之间由 KEDA 激活逻辑处理；正副本之间由 HPA 调节。若 minReplicaCount ≥ 1，就不会进入零副本状态。*

### 3. 对照运行状态验证一次扩容

```bash
kubectl -n default describe scaledobject qwen-concurrency
kubectl -n default get hpa
kubectl -n default describe hpa keda-hpa-qwen-concurrency
kubectl -n default get deployment qwen-service -w
```

先确认 ScaledObject 已就绪，生成的 HPA 指向预期目标。再对照 Prometheus 的原始总量与 HPA 显示的平均值。看到 `12/8 (avg)` 时，配合两个副本便能还原出总量 24。如果指标显示 `<unknown>`，应先查看事件中的具体原因。

HPA 的 `AbleToScale` 反映控制器能否访问和调整伸缩目标，`ScalingActive` 反映指标是否能参与当前计算，`ScalingLimited` 则帮助判断建议是否受到了上下限或速率策略的约束。当 Deployment 已经变成 `READY 2/3`，说明期望值已经写入，这时应转向调度、容器启动和就绪探针。

即使第三个副本顺利就绪，已经交给前两个副本处理的长请求也未必能迁移。对持续数十秒的流式推理来说，扩容的收益首先体现在后续请求上。要把公式中的 8 换成有依据的目标值，还需要测量单副本在不同并发下的延迟，以及从扩容决策到新增实例可用之间的时间。

## 七、联调时按“信号—决策—执行”定位

下表把一次扩容拆成可观察的步骤。在一个完整系统中，监控、指标 API、HPA、业务 Operator 和工作负载控制器都可能分别正常或失败，不应只看最终 Pod 数量判断整条链路。

| 现象 | 首先检查 | 应有的证据 |
| --- | --- | --- |
| 指标为 `<unknown>` | PromQL 原始结果、KEDA Scaler、外部指标 API、HPA 事件 | 取得单个有效数值；目标 selector 合法 |
| 有数值但不扩容 | `metricType`、目标、容差、最大副本、速率策略 | HPA 的当前值、推荐值与限制原因 |
| HPA 已写入，CR / Deployment 未同步 | `/scale` 响应、Operator 日志及 RBAC | 上游期望副本数传递到下游 |
| Deployment 目标已增加，但 Pod Pending | Pod Events、节点资源与调度约束 | Pod 成功绑定到有可用资源的节点 |
| Pod Running，但 Ready 数没有增加 | 容器日志、启动与就绪探针 | 新实例完成初始化并通过探针 |
| Ready 数增加，延迟没有改善 | 每实例负载、网关路由、请求持续时间 | 新请求确实被分配到新增实例 |

```bash
# 以下命令用于只读观察，名称按实际部署调整
kubectl get apiservice v1beta1.external.metrics.k8s.io
kubectl -n default get hpa,scaledobject
kubectl -n default describe hpa keda-hpa-qwen-concurrency
kubectl -n default get deployment qwen-service -o yaml
kubectl -n default get pods -o wide
```

> 核心结论：HPA 负责计算容量建议并写入统一的 Scale 接口，KEDA 负责将事件源与外部指标接入这一机制。扩容是否真正改善用户体验，还取决于指标能否反映瓶颈、实例启动时间和新增容量是否能分担后续请求。实践篇将使用真实 vLLM 测量说明如何选择阈值与常驻副本。

## 附录 · 源码阅读路线

下面以 Kubernetes v1.34.0、KEDA v2.18.0 为阅读基线。沿着“2 个副本、总量 24、目标 8”这组数值跟踪，最容易看出总量在哪里转换为平均值。

| 要追踪的行为 | 源码入口 |
| --- | --- |
| 读取 Scale、校验选择器并合并多项建议 | [horizontal.go](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/controller/podautoscaler/horizontal.go) 中的 `reconcileAutoscaler`、`computeReplicasForMetrics`、`validateAndParseSelector` |
| CPU 缺失值复算与两种外部指标目标 | [replica_calculator.go](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/controller/podautoscaler/replica_calculator.go) 中的 `GetResourceReplicas`、`GetExternalMetricReplicas`、`GetExternalPerPodMetricReplicas` |
| 近期建议与历史伸缩事件怎样限制本次调整 | 回到 `horizontal.go`，沿 `normalizeDesiredReplicasWithBehaviors` 阅读稳定与限速逻辑 |
| ScaledObject 如何生成 HPA | [hpa.go](https://github.com/kedacore/keda/blob/v2.18.0/controllers/keda/hpa.go) 中的 `newHPAForScaledObject` 与 `getScaledObjectMetricSpecs` |
| 查询结果如何同时用于指标和激活判定 | [prometheus_scaler.go](https://github.com/kedacore/keda/blob/v2.18.0/pkg/scalers/prometheus_scaler.go) 中的 `ExecutePromQuery`、`GetMetricsAndActivity` |
| 没有运行副本时谁在轮询 | [scale_handler.go](https://github.com/kedacore/keda/blob/v2.18.0/pkg/scaling/scale_handler.go) 中的 `startScaleLoop` 和 `checkScalers` |

进一步阅读　[资源指标管道](https://kubernetes.io/docs/tasks/debug/debug-cluster/resource-metrics-pipeline/) · [Prometheus Adapter](https://github.com/kubernetes-sigs/prometheus-adapter) · [节点自动扩缩容](https://kubernetes.io/docs/concepts/cluster-administration/node-autoscaling/)
