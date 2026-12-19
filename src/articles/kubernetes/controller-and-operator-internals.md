---
title: Kubernetes 控制器机制与 Operator 实现原理
date: 2026-06-03
description: 从 Deployment 补建 Pod 的过程理解控制循环、Informer 和工作队列，再用 InferenceService
  说明自定义控制器如何管理资源与回报状态。
tags:
  - kubernetes
  - controller
  - crd
  - operator
sourceId: ca1250fd96c949ec02d553565352dbe49de0a3cb8988c14da65aa4667f1e16c5
---

一个 Deployment 管理着 3 个正常运行的 Pod。手动删除其中一个，稍后再执行 `kubectl get pods`，会发现这个应用又有了 3 个 Pod，其中一个是刚刚创建的。

这是因为删除 Pod 改变了应用的**实际状态**。活跃的 Pod 只剩 2 个，Deployment 中声明的副本数仍然是 3，控制器发现少了一个，就会请求补建。

如果希望应用今后只运行 2 个副本，可以把 Deployment 的 `spec.replicas` 从 3 改为 2。这次先改变的是**期望状态**。原来的 3 个 Pod 都还在，相对于新的期望值就多了一个，控制器随后会删除其中一个。

无论是补建还是缩容，控制器都要比较应用需要的副本数和当前的活跃副本数。这个例子体现了 Kubernetes 控制器的一般工作方式。API 对象记录期望状态，控制器持续观察实际状态，并根据两者的差异采取行动。

本文从 Deployment 的副本维护出发，逐步深入三个问题：

- **控制原理**：控制器如何判断当前状态是否符合期望，为什么一次协调不一定能够完成所有工作？
- **底层机制**：API 对象的变化如何经过 List/Watch、Informer 和 Workqueue，最终触发一次 Reconcile？
- **工程实现**：如何通过 CRD 定义一个推理服务，再用 Operator 管理其 Deployment、Service 和生命周期？

> 源码阅读以 Kubernetes v1.34.0 和 client-go v0.34.0 为基线。文中 `InferenceService` 使用教学 API 组 `serving.example.com`。

## 0. 全景：从声明一个 Deployment 到 Pod 运行

执行 `kubectl apply` 提交一份 Deployment，首先发生的是 API 对象的创建或更新，而不是容器的立即启动。

从 Deployment 到真正运行的容器，需要多个组件通过 Kubernetes API 协作。它们分别负责不同层次的决策和状态维护。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/f6c533d55924cd8ab587.svg" alt="API Server 保存 Deployment、ReplicaSet 和 Pod，控制器分别维护下一级资源，调度器和 kubelet 分别完成节点绑定和容器启动" loading="lazy"><figcaption>API Server 保存 Deployment、ReplicaSet 和 Pod，控制器分别维护下一级资源，调度器和 kubelet 分别完成节点绑定和容器启动</figcaption></figure>

*图 1　箭头表示组件对 API 对象的读写。控制器通过 API Server 交换状态，图中的对象最终持久化到 etcd。*

| 组件 | 主要职责 | 直接产生的结果 |
| --- | --- | --- |
| API Server | 接收、校验并保存 API 对象，提供读取和监听接口 | Deployment 等资源的声明被持久化 |
| Deployment Controller | 管理 Pod 模板版本及各 ReplicaSet 的期望副本数 | 创建或调整 ReplicaSet |
| ReplicaSet Controller | 维护符合其选择器及所有权规则的活跃 Pod 数量 | 创建缺少的 Pod，或删除多余的 Pod |
| Scheduler | 为尚未绑定节点的 Pod 选择合适的节点 | Pod 与节点完成绑定 |
| kubelet | 在所属节点启动并维护 Pod 中的容器 | 容器运行，Pod 状态逐步更新 |

这里需要特别注意：这些组件并不是沿着一条同步的函数调用链依次工作。它们通过 API Server 读取和写入资源，**各自运行独立的控制循环**。`kubectl apply` 成功，只说明对象的声明已被 API Server 接受，并不代表 Pod 已经全部 Ready。

当一个受 Deployment 管理的 Pod 被删除时，Deployment 的模板和期望副本数都没有变化，原有的 ReplicaSet 也仍然存在。此时直接发现副本不足、创建替代 Pod 的是 **ReplicaSet Controller，而不是 Deployment Controller**。新 Pod 拥有独立的名称和 UID，需要重新参与调度，也可能被分配到另一台节点。

理解这层分工之后，便可以进一步讨论控制器的共同工作原理。

## 一、声明式 API 与控制循环

### 1. 副本维护与版本更新是两个不同的问题

以下 Deployment 声明运行 3 个 Nginx 副本。`spec.replicas` 定义期望副本数，`spec.template` 定义每个 Pod 的规格，`spec.selector` 则指定工作负载所匹配的标签。Pod 模板中的标签必须满足该选择器。

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
spec:
  replicas: 3
  selector:
    matchLabels: {app: web}
  template:
    metadata:
      labels: {app: web}
    spec:
      containers:
        - name: nginx
          image: nginx:1.27
```

对这份 Deployment 进行两种不同的修改，可以看出 Deployment 与 ReplicaSet 的职责区别。

| 操作 | 变化的字段 | 控制器如何处理 |
| --- | --- | --- |
| 将副本数从 3 调整为 5 | `spec.replicas` | 在稳定运行且模板未变的情况下，调整现有 ReplicaSet 的副本数 |
| 修改 Nginx 镜像版本 | `spec.template` | 默认滚动更新策略下，逐步增加新模板对应的 ReplicaSet 副本，减少旧版本副本 |

因此，Deployment Controller 关心的是**每个版本应该运行多少个副本**，而 ReplicaSet Controller 关心的是**当前版本是否拥有足够的活跃 Pod**。滚动更新期间，新旧 ReplicaSet 可以同时存在，并分别维护自己的副本数量。

### 2. Reconcile：根据状态决策，而不是根据事件执行命令

假设用户删除了一个 Pod，同时将 Deployment 的副本数从 3 改为 2。如果新的期望已经同步到 ReplicaSet，那么剩下的两个活跃 Pod 正好满足要求，不需要补建。

如果控制器把每个删除事件都直接解释为“创建一个新 Pod”，反而可能造成副本过多（因为期望状态可能已经发生变更）。

因此，事件只能用来提示控制器某个对象需要重新检查，真正的决策必须基于**当前观察到的状态与期望状态之间的差异**。

一次读取、比较并执行必要修正的处理，就称为 **Reconcile（协调/调谐）**。持续重复这一过程，就形成了控制循环（Control Loop）。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/14961ab7ded1dabefdc0.svg" alt="PlantUML 图 1" loading="lazy"><figcaption>PlantUML 图 1</figcaption></figure>

*原理示意：这里只展示副本数量判断，实际实现还需要考虑缓存同步、创建预期、所有权等条件。*

这里所说的“当前状态”，实际上是控制器**最近观察到的状态**。Pod 删除与 ReplicaSet 缩容可能经由不同的监听连接传播，二者的到达顺序不一定一致。控制器可能先观察到 Pod 被删除，于是按旧的副本数补建；随后观察到新的期望值，再将数量调回 2。

这种短暂的不一致并不意味着控制循环失效。当期望保持稳定、变化能够被观察到且必要的操作可以成功执行时，系统会在后续协调中**逐步向期望状态收敛**。

### 3. 如何读懂 spec、status 与版本字段

声明式 API 把“希望发生什么”与“已经观察到了什么”区分开来。理解这些字段，对于判断控制器是否完成了工作非常重要。

| 字段 | 含义 | 阅读时关注的问题 |
| --- | --- | --- |
| `spec` | 期望状态 | 用户希望有几个副本、使用什么模板？ |
| `status` | 控制器上报的观测状态 | 集群目前观察到了哪些运行结果？ |
| `metadata.generation` | 期望配置的代数，由 API 按资源规则维护 | 当前对象是第几代配置？ |
| `status.observedGeneration` | Deployment 控制器最近观察到的配置代数 | 当前 status 是否已反映这一代配置？ |
| `metadata.resourceVersion` | API 提供的不透明对象版本 | 如何继续 Watch，或判断更新是否基于过期对象？ |
| `metadata.deletionTimestamp` | API Server 为已进入删除流程的对象设置的预定删除时间 | 这个对象还能按正常状态继续维护吗？ |

以 `kubectl get deployment web` 的 `READY 2/3` 为例，分母是 `spec.replicas`，分子是 `status.readyReplicas`。它描述的是就绪情况，不是 ReplicaSet 仍需创建多少个 Pod。

例如，ReplicaSet 已经创建了 3 个活跃 Pod，但其中一个仍在等待调度，此时创建第四个 Pod 并不能解决第三个 Pod 的调度问题。

更新镜像时，判断是否完成还要更加谨慎。即便界面仍显示 `3/3`，也可能是旧版本正在提供服务。此时需要联合观察以下状态：

| Deployment 状态 | 说明 |
| --- | --- |
| `observedGeneration` | 控制器是否已经观察到当前 Deployment 配置 |
| `updatedReplicas` | 符合当前 Pod 模板的非终止副本数 |
| `readyReplicas` | 已就绪的副本数，不单独区分模板版本 |
| `availableReplicas` | 满足可用条件的副本数 |

由此可以区分三个概念：**对象已创建、Pod 已就绪、目标版本已完成发布**。这也是后文为自定义推理服务设计状态字段时需要遵循的原则。

### 4. 旧 Pod 还在 Terminating，为什么新 Pod 已经创建了？

回到开头的例子。如果在删除 Pod 后立即观察副本变化，有时会看到四行记录。下面以 A、B、C 表示原来的三个 Pod，D 表示刚刚补建的副本。

```text
NAME    READY   STATUS
web-a   1/1     Running
web-b   1/1     Terminating
web-c   1/1     Running
web-d   0/1     Pending
```

Deployment 只要求三个副本。要理解为什么列表里有四行，先看 B 从收到删除请求到最终消失的这段时间。

假设 API Server 在 10:00:00（UTC）接受了删除请求，这次删除采用 30 秒的宽限期。此时仍然可以读到 B 的对象，下面是它的部分元数据。

```yaml
metadata:
  name: web-b
  deletionTimestamp: "2026-12-13T10:00:30Z"
  deletionGracePeriodSeconds: 30
```

`metadata.deletionTimestamp` 表示 API Server 预计删除对象的时间。在这个例子里，时间戳指向 10:00:30，但**字段一旦有值，删除流程就已经开始了**。kubelet 此时就可以着手终止容器。若进程提前退出，Pod 对象可能提前消失。若还有清理工作未完成，对象也可能在这个时间之后继续存在。`kubectl` 显示的 `Terminating` 是对这一过程的提示，Pod 的 `status.phase` 此时仍可能是 `Running`。

ReplicaSet Controller 统计活跃副本时，会排除已设置 `deletionTimestamp` 的 Pod。因此在 B 退出期间，原来的三个 Pod 中只有 A、C 仍计入活跃副本。控制器可以立即请求补建 D。D 一经创建，即使还在 Pending，也能计入活跃副本。此时共有四个可见对象、三个活跃副本，真正就绪的数量还要另看。

对于占用整张 GPU 的推理实例，这段重叠尤其容易观察。旧实例可能还在结束流式请求、释放显存，新 Pod 已经创建，却要等到调度器能为它分配 GPU 才能启动。[Pod 的终止流程](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/#pod-termination-flow)

在实际排查时，可以用下面的命令同时查看对象的阶段和删除标记。若某一行的 `PHASE` 仍是 `Running`，但 `DELETING` 已经出现时间戳，就能解释为什么看到的运行中 Pod 数量和控制器统计的活跃副本数不同。

```bash
kubectl get pods -l app=web -o custom-columns='NAME:.metadata.name,PHASE:.status.phase,DELETING:.metadata.deletionTimestamp,GRACE:.metadata.deletionGracePeriodSeconds'
```

## 二、client-go：从 API 对象变化到本地缓存

上一节说明了控制器要根据当前状态做决策。但集群中的资源可能频繁变化，如果每一次协调都重新从 API Server 查询所有相关对象，会产生大量重复的网络请求。

client-go 是 Kubernetes 的 Go 客户端库。它提供的 Informer 机制允许控制器在自己的进程内维护一份资源缓存，事件处理函数与 worker 可以共享这份视图。缓存不是新的权威数据源，API Server 才是资源状态的权威入口。

### 1. List 和 Watch 如何实现连续的状态同步

经典的 List-Watch 机制分两步工作：先通过 List 获取初始对象集合，再通过 Watch 持续接收后续新增、修改和删除事件。

问题在于，两次请求之间存在时间间隔。如果某个 Pod 恰好在 List 返回之后、Watch 建立之前被删除，如何保证这一变化不会遗漏？

答案是使用 **List 响应自身的 `metadata.resourceVersion`**。它标记了该列表快照对应的资源版本。只要服务端仍保留所需历史，客户端就能够从该位置开始接收后续变化。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/8f70b6449bd293cf9c30.svg" alt="PlantUML 图 2" loading="lazy"><figcaption>PlantUML 图 2</figcaption></figure>

*原理示意：Watch 从快照对应的位置继续监听，填补 List 和 Watch 建立之间可能出现的变化。*

`resourceVersion` 应作为 API 提供的不透明值使用，而不能把对象版本自行转为数字、排序，再选择其中的最大值作为 Watch 的起点。

### 2. Informer 如何把远程变化变成本地状态

在上例的优雅删除过程中，Watch 可以先后收到两条消息。第一条是 `MODIFIED`，B 仍在缓存中，只是多了 `deletionTimestamp`。ReplicaSet Controller 的 `updatePod` 看到这个字段，就会调用 `deletePod`，让所属的 ReplicaSet 进入协调队列。这也解释了为什么上一节的 D 可以在 B 消失之前创建。

第二条是 `DELETED`，表示 B 已从 API 中移除。下面单独看这条通知，假设此时还没有补建 D。控制器需要知道 B 原来归谁管理，还要知道这个 ReplicaSet 现在有几个活跃的 Pod。

这两项信息来自不同的地方。**删除通知保留了 B 原来的归属，更新后的缓存则反映了还剩哪些 Pod。** 要理解两者怎样配合，可以从图中的 `HandleDeltas` 沿两个方向看。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/e84237c4a0c88e0952f1.svg" alt="Pod Informer 先更新 Indexer，再分发删除通知。事件处理函数把 ReplicaSet 的键加入 Workqueue，worker 通过 Lister 读取期望副本数与当前 Pod 集合" loading="lazy"><figcaption>Pod Informer 先更新 Indexer，再分发删除通知。事件处理函数把 ReplicaSet 的键加入 Workqueue，worker 通过 Lister 读取期望副本数与当前 Pod 集合</figcaption></figure>

*图 2　以 Pod B 的删除事件为例。蓝色虚线表示 worker 通过 Pod Lister 读到的缓存数据。ReplicaSet Lister 读取另一份由 ReplicaSet Informer 维护的缓存，图中省略了它的同步过程。布局参考张磊《深入剖析 Kubernetes》第 25 讲。*

在经典的 SharedInformer 实现中，`Reflector` 通过 List 获取初始对象，再通过 Watch 接收后续变化。当它收到 B 的删除事件时，会把这条变化记录交给 `DeltaFIFO`。队列按 **Pod 的键**组织记录。如果 B 在删除前还发生过一次更新，两条尚未处理的记录就可能排在同一个键下。

**先看图中向下的一支。** Informer 从 `DeltaFIFO` 取出一组记录，交给 `HandleDeltas` 依次处理。处理到删除记录时，它先从本地存储及其索引（`Indexer`）中移除 B。假设期间没有其他变化，此时通过 Pod Lister 查询这组 Pod，就只能查到 A 和 C。

**再看向右的一支。** 缓存更新后，Informer 才分发删除通知。虽然缓存里已经查不到 B，注册的 `DeleteFunc` 仍能从通知携带的旧对象中读取 `ownerReferences`，找到管理它的 ReplicaSet，并把这个 ReplicaSet 的键 `default/web-replicaset` 放入工作队列。

两条路径在 worker 执行协调时汇合。worker 取出队列中的键，通过 ReplicaSet Lister 读到期望副本数是 3，再通过 Pod Lister 列出相关 Pod，确认其中只有 A 和 C 两个活跃副本，于是请求补建一个。如果这时它读到的期望副本数已经变成 2，同一条删除通知就不会导致补建。

这里的 `Lister` 直接查询 Informer 维护的本地缓存。它返回的对象可能由多个读者共享，需要修改时应先调用 `DeepCopy()`，再通过 API 客户端提交更新。直接修改缓存中的对象，会让其他读者看到一份从未被 API Server 接受过的状态。

### 3. 缓存什么时候可信，断线后又如何恢复

控制器刚启动时，空缓存不一定表示集群中没有资源，也可能只是初始数据尚未同步完成。因此，依赖缓存的 worker 通常要先等待 `WaitForCacheSync` 成功，再开始业务协调。

初始同步完成并不意味着缓存此后始终与 API Server 实时一致。尤其在刚执行写操作时，缓存可能仍处于旧版本，需要等待 Watch 更新。

| 场景 | 处理方式 | 目的 |
| --- | --- | --- |
| 控制器刚启动 | `WaitForCacheSync` | 避免基于尚未建立的初始视图进行协调 |
| Watch 连接中断 | 尝试从已知资源版本恢复监听 | 继续同步后续变化 |
| 所需历史已过期，返回 `410 Gone` | 重新获取快照，再基于新版本监听 | 重建本地视图 |
| 未变化的对象也需要重新检查 | Informer resync（启用时） | 基于已有缓存重新发送通知，而非必然重新 List |

支持初始事件的 Watch 还可以在同一条流中传递初始对象与后续变化。无论采用哪种实现，控制器依赖的都是可以重新建立的对象状态，而不是必须逐条重放的历史事件。

到这里，我们已经解决了“如何持续观察集群”的问题。接下来需要解决的是：如果许多对象短时间内发生变化，如何安排协调任务，避免重复工作和并发冲突？

## 三、Workqueue：从事件通知到协调任务

### 1. 为什么需要两种队列

Informer 内部的 DeltaFIFO 与控制器使用的 Workqueue 很容易混淆，因为两者都与事件处理有关，但它们承担的是不同层次的任务。

| 对比维度 | DeltaFIFO（经典 Informer 实现） | Workqueue（控制器业务队列） |
| --- | --- | --- |
| 处理对象 | 被监听资源的变化记录 | 需要协调的业务对象键 |
| 示例 | 某个 Pod 被删除 | `default/web-replicaset` 需要协调 |
| 消费者 | Informer 的缓存处理逻辑 | 控制器 worker |
| 目标 | 更新对象缓存并分发变化通知 | 安排协调、合并重复任务并支持重试 |

删除一个 Pod 时，DeltaFIFO 处理的是 Pod 的变化；ReplicaSet Controller 根据该 Pod 的 `ownerReferences` 找到所属 ReplicaSet，然后把 ReplicaSet 的键放入 Workqueue。

多个 Pod 即使同时变化，也可能只需要一次 ReplicaSet 协调。因为 worker 处理的是 ReplicaSet 的键，而不是逐条执行 Pod 的增删命令。若新的变化在本轮处理中才到达，队列仍需要保留下次协调的机会。

### 2. dirty 和 processing 如何实现去重

Workqueue 通过 `dirty` 和 `processing` 两个集合跟踪任务状态：前者记录还需要处理的键，后者记录已经被 worker 取走、尚未完成的键。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/cff9fb8c18212c571d17.svg" alt="同一键在排队、处理中再次收到通知、完成后重新入队五个时刻的 dirty 与 processing 集合" loading="lazy"><figcaption>同一键在排队、处理中再次收到通知、完成后重新入队五个时刻的 dirty 与 processing 集合</figcaption></figure>

*图 3　k 表示同一个 ReplicaSet。第二行和第四行都是重复通知，区别在于 worker 是否已经取走了 k。*

以同一个对象键 `k` 为例，按图 3 的过程理解：

| 操作 | `dirty` 中有 k | `processing` 中有 k | 结果 |
| --- | --- | --- | --- |
| 首次 `Add(k)` | 是 | 否 | k 进入队列 |
| 排队期间再次 `Add(k)` | 是 | 否 | 重复通知被合并 |
| worker 执行 `Get()` | 否 | 是 | 取走 k，开始协调 |
| 处理期间再次 `Add(k)` | 是 | 是 | 标记需要再次处理，暂不重复入队 |
| worker 执行 `Done(k)` | 是 | 否 | k 重新进入队列，等待下一轮 |

若处理期间没有收到新的通知，`Done(k)` 就不会因为 dirty 标记而把它重新入队。

这种设计使多个 worker 能并行处理不同的键，同时保证同一条队列中的同一个键不会被两个 worker 同时取走。它不代表所有控制器或外部写入者之间都实现了互斥。

### 3. 处理成功、失败与限速重试

worker 从队列中取出键之后，需要根据协调结果决定是否重试。对于限速工作队列，常见处理方式如下：

| 方法 | 作用 |
| --- | --- |
| `Get()` | 取出待处理的键 |
| `AddRateLimited(k)` | 按限速策略安排可重试任务再次入队 |
| `Forget(k)` | 成功后清除该键的限速失败记录，并不等于完成当前处理 |
| `Done(k)` | 结束当前 processing 状态，并在需要时允许重新入队 |

无论当前处理成功还是失败，都需要调用 `Done`。在 Go 中通常使用 `defer` 确保这一动作不会因提前返回而遗漏。

### 4. 为什么串行处理仍然需要幂等性

同一个键不会被两个 worker 同时处理，并不意味着控制器不会重复创建资源。关键原因仍然是：**写入 API Server 的成功时刻与缓存观察到新状态的时刻并不相同。**

假设 ReplicaSet 缺少一个 Pod。控制器已经提交创建请求，API Server 也已成功保存新 Pod，但 Informer 尚未收到新增通知。如果下一轮协调恰好在此时发生，缓存里仍然少一个 Pod，控制器便可能再次发出创建请求。

ReplicaSet 创建 Pod 时通常只指定名称前缀，因此重复创建可能产生不同名称的新 Pod。为处理这种情况，ReplicaSet Controller 使用创建预期（Controller Expectations）：在创建前登记预期新增数量，在相应新增事件被观察到时扣减，预期满足或过期前暂缓进一步的副本调整。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/6b7362222b604f7f1cfd.svg" alt="PlantUML 图 3" loading="lazy"><figcaption>PlantUML 图 3</figcaption></figure>

*原理示意：图中省略了创建失败时的预期补偿及其他状态处理，只说明创建预期如何弥补写入与观察之间的时间差。*

对于名称固定的 Deployment、Service 等资源，幂等性的实现更直接：使用稳定名称查询现有对象，核对所有者，仅在受管字段与期望不一致时修改。即使创建成功后响应丢失，下一轮也可以识别已经存在的对象，而不是无条件再次创建。

所谓**幂等性**，就是在相同的期望下反复执行协调，不应产生多余的副作用，最终应达到与成功执行一次相同的目标状态。它使控制器可以在重试、缓存延迟和进程重启后继续工作。

至此，内置控制器的基本运行机制已经完整串联：List/Watch 负责同步状态，Informer 负责维护缓存，Workqueue 负责安排任务，Reconcile 负责根据状态执行修正。下面将这套机制用于自定义资源。

## 四、CRD：将应用需求定义为 Kubernetes API

### 1. 为什么需要自定义资源

部署一组 vLLM 实例，需要配置镜像、模型路径、启动参数、GPU 资源、就绪探针以及访问服务。如果平台已经统一了这些部署规范，使用者真正希望调整的可能只有模型名称和副本数。

可以把这两个业务参数抽象成一种名为 `InferenceService` 的 Kubernetes 资源，让用户只声明想运行的模型和需要的实例数量。下面是本文后续使用的教学示例，GPU 规格和推理引擎版本由平台统一管理。

```yaml
apiVersion: serving.example.com/v1
kind: InferenceService
metadata:
  name: qwen-service
  namespace: default
spec:
  modelName: Qwen/Qwen2.5-0.5B-Instruct
  replicas: 1
```

Kubernetes 原生认识 Deployment 和 Service，却不认识这个新的 `InferenceService` 类型。为此，需要先通过 CRD（CustomResourceDefinition）在 API Server 注册相应的资源定义。

| 概念 | 在示例中的含义 |
| --- | --- |
| CRD（自定义资源定义） | 定义 `InferenceService` 资源的类型、版本、字段结构和校验规则 |
| CR（自定义资源） | `qwen-service`，即符合该定义的一个具体资源实例 |
| Operator | 观察 CR，将模型名称、副本数等业务声明落实为 Deployment、Service 等实际资源 |

CRD 解决“API Server 如何理解这份声明”的问题，Operator 解决“这份声明如何被持续落实”的问题。只有 CRD 而没有对应的业务控制器，API Server 可以保存合法的 CR，但不会因此自动启动 vLLM。

### 2. GVK 和 GVR：对象类型与 API 路径

同一种 Kubernetes 资源有两种常见的标识方式，它们分别服务于对象解析和 REST API 访问。

| 标识 | Group | Version | 第三个分量 |
| --- | --- | --- | --- |
| GVK（Group、Version、Kind） | `serving.example.com` | `v1` | Kind：`InferenceService` |
| GVR（Group、Version、Resource） | `serving.example.com` | `v1` | Resource：`inferenceservices` |

当客户端解析 YAML 时，通过 `apiVersion` 和 `kind` 确定 GVK；而在访问 REST 接口时，通过 GVR 确定资源路径。对于本文的命名空间级别资源 `qwen-service`，单个实例的访问路径为：

```text
/apis/serving.example.com/v1/namespaces/default/inferenceservices/qwen-service
```

这里要区分三个名字：`InferenceService` 是类型名，`inferenceservices` 是 REST 资源名，`qwen-service` 是某个实例的名称。

### 3. Schema、默认值与子资源

CRD 可以在 `spec.versions[]` 中为各个版本定义 OpenAPI Schema。例如，将 `modelName` 声明为必填字符串，将 `replicas` 声明为最小值为 0、默认值为 1 的整数。

默认值必须与用户显式表达的意图区分开：省略副本数时，可以采用默认值 1；明确填写 `replicas: 0` 时，则应保留零副本的期望。若控制器把所有零值都当成未配置并改回 1，就无法按声明停止服务。

在普通资源接口之外，还可以通过 CRD 启用标准子资源：

| 接口 | 用途 |
| --- | --- |
| 普通资源接口 | 读取资源，提交期望配置等常规更新 |
| `/status` | 控制器回报观测状态；启用后普通资源更新不会覆盖 status |
| `/scale` | 提供统一的副本数接口，将期望副本、观测副本和 Pod 选择器映射到 CR 的相应字段 |

这些接口定义的是 API 层的约定，不会自动创建工作负载。例如，`kubectl scale` 可以通过 `/scale` 修改 CR 的期望副本数，但如何把这个数字落实到 Deployment，仍然需要 Operator 负责。

## 五、Operator：将领域知识落实为控制循环

### 1. 业务控制器应该管理哪一层资源

Operator 是将特定应用的部署和运维规则实现为 Kubernetes 控制循环的一种模式。对于本文的推理服务，Operator 不需要重新实现 Pod 调度、滚动更新和副本维护，只需把 `InferenceService` 的业务声明转换成 Deployment 与 Service，就可以复用已有的 Kubernetes 能力。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/fb3b2158c74c83135008.svg" alt="InferenceService 直接拥有 Deployment 和 Service，两个 ReplicaSet 管理不同版本的 Pod，Service 按稳定标签选择 Pod" loading="lazy"><figcaption>InferenceService 直接拥有 Deployment 和 Service，两个 ReplicaSet 管理不同版本的 Pod，Service 按稳定标签选择 Pod</figcaption></figure>

*图 4　实线表示所有权，虚线表示标签选择。滚动更新期间，新旧 Pod 分属不同的 ReplicaSet，仍然可以通过同一个 Service 提供服务。*

理解图 4 时，需要区分两种关系：

| 关系 | 作用 | 示例 |
| --- | --- | --- |
| `ownerReferences` | 表达资源的从属和生命周期关系 | InferenceService 拥有 Deployment 和 Service；ReplicaSet 拥有 Pod |
| 标签选择器（selector） | 根据标签确定匹配的对象 | Service 通过稳定的服务标签选择 Pod |

删除 InferenceService 时，垃圾收集器可以按照 ownerReferences 及相应删除策略级联删除其子资源。Service 的标签选择器不表达所有权，因此删除 Service 不会因为 selector 而删除这些 Pod。

在滚动更新期间，新旧 Pod 可能分属不同的 ReplicaSet，却仍要通过同一个 Service 提供服务。因此，Service 选择器适合采用稳定的服务标识；模型版本可以作为独立标签记录。若将版本也写入固定的 Service 选择条件，升级后的新 Pod 即使已经 Ready，也可能无法被 Service 选中。

### 2. client-go、controller-runtime 与 Kubebuilder 的分工

前面介绍的 Informer、Workqueue 和 worker 都是实现控制器所需要的通用基础设施。直接使用 client-go 时，开发者需要自行组织这些组件。controller-runtime 将这些常见逻辑封装成框架，使业务代码主要关注两个问题：**监听什么资源，以及收到协调任务后如何处理。**

| 工具或库 | 提供的能力 |
| --- | --- |
| `client-go` | Kubernetes API 客户端、资源缓存、Informer、Workqueue 等基础组件 |
| `controller-runtime` | Manager、Client、Cache、事件监听、任务调度及 Reconciler 等控制器开发能力 |
| Kubebuilder | 项目脚手架；通过 `controller-gen` 从 Go 类型及标记生成 CRD、RBAC 等清单 |

Manager 负责启动缓存和各个控制器。其默认 Client 通常从本地缓存读取常见资源，而将写操作直接提交给 API Server。这就解释了为什么刚更新 Deployment 后，紧接着执行 `Get` 仍可能读到旧值。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/a3fe408165a214a62a15.svg" alt="PlantUML 图 4" loading="lazy"><figcaption>PlantUML 图 4</figcaption></figure>

*架构示意：缓存读取与 API 写入是两条不同的路径。具体读取行为也取决于 Client 与 Cache 的配置。*

如果业务允许最终一致，应让后续事件触发新的协调。确实需要绕过缓存读取 API Server 时，可以使用 `mgr.GetAPIReader()`。直读能避免这层本地缓存延迟，但不意味着后续操作不再需要处理并发变化。

### 3. OwnerReference 和 Finalizer：两种不同的清理机制

如果 Operator 只管理图 4 中的 Kubernetes 子资源，通常可以依靠 ownerReferences 完成级联清理。如果它还为服务创建独立的云端资源，Kubernetes 的垃圾收集器并不知道如何清理这些外部依赖。

假设 Operator 还为每个 InferenceService 创建一条外部路由。删除 CR 后，如果负责清理路由的控制器恰好重启，它从哪里得知还有一条路由需要撤销？

Operator 可以在创建路由之前，先把自己负责的清理标识写入 `metadata.finalizers`，确认写入成功后再创建路由。用户发出删除请求时，API Server 接受请求，设置 `metadata.deletionTimestamp`，并保留这份仍有 Finalizer 的 CR。即使控制器随后重启，也能重新读到下面这样的对象。

```yaml
metadata:
  name: qwen-service
  deletionTimestamp: "2026-12-13T10:00:00Z"
  finalizers:
    - serving.example.com/route-cleanup
```

这两个字段回答了不同的问题。**`deletionTimestamp` 告诉控制器应当停止维护服务，转入清理流程。`finalizers` 则列出对象移除前仍须完成的清理事项。Pod 的宽限期给进程留出退出时间，而这条路由要等外部系统确认删除。即使时间戳早已过去，仍然存在的 Finalizer 也会让对象继续保留**。

`deletionTimestamp` **一旦有值，就表示删除流程已经开始**。对正常宽限删除的 Pod，它的值通常是「发起删除的时间 + 宽限期」。这个时间点对应 Pod 的**预期宽限期终点**，API 对象实际消失的时间可以更早，也可能更晚。如果 `finalizers` 里还有条目，即使容器已经退出、时间也过了宽限期，仍然可以查到这个 Pod 对象。负责的控制器完成清理后要**把对应条目从列表里移除**。列表清空后，只要其他删除条件也已满足，API Server 就会完成这次删除，无需再发一次 `DELETE`。

删除一旦开始，已经设置的时间戳就不能清空，控制器也不能再向对象添加新的 Finalizer。这就是为什么登记清理标识要早于创建外部资源。如果登记刚完成，用户就删除了 CR，清理时发现路由尚不存在，控制器也可以安全地结束这次清理。[Finalizer 的语义](https://kubernetes.io/docs/concepts/overview/working-with-objects/finalizers/)

<figure><img src="../../media/kubernetes/controller-and-operator-internals/25e8d913e069db3183d1.svg" alt="PlantUML 图 5" loading="lazy"><figcaption>PlantUML 图 5</figcaption></figure>

*流程示意：清理应支持重复执行；其他控制器登记的 Finalizer 不应由当前控制器擅自移除。*

OwnerReference 解决的是“哪些 Kubernetes 对象从属于这个资源”，Finalizer 解决的是“这个资源真正删除前，还有什么工作必须完成”。两者可以同时使用，并不是相互替代的机制。

## 六、实战：实现一个简化的 InferenceService 控制器

现在已经具备实现 Operator 所需的几个基础概念。下面将它们串联起来，设计一个最小的推理服务控制器：用户维护第四节的 `InferenceService` 声明，Operator 在同一命名空间内维护同名 Deployment 和 Service，并把实际运行结果回填到 CR 状态中。

以下 Go 代码为教学片段，保留原稿的核心协调逻辑，省略工程初始化、API 类型生成、RBAC 配置以及完整容器模板。它们用于说明职责与执行路径，不是可以直接独立编译运行的完整工程。

### 1. SetupWithManager：哪些事件应该触发协调

```go
func (r *InferenceServiceReconciler) SetupWithManager(mgr ctrl.Manager) error {
    return ctrl.NewControllerManagedBy(mgr).
        For(&servingv1.InferenceService{}).
        Owns(&appsv1.Deployment{}).
        Owns(&corev1.Service{}).
        Complete(r)
}
```

这段代码声明了三类资源的监听关系：

- `For(&servingv1.InferenceService{})`：主资源发生变化时，安排该 InferenceService 的协调任务。
- `Owns(&appsv1.Deployment{})` 与 `Owns(&corev1.Service{})`：受控子资源变化时，通过控制器所有者引用定位主资源，同样触发 InferenceService 的协调。
- 对于没有直接所有权的依赖，例如共享的 ConfigMap，可以通过 `Watches` 和事件映射函数，找出所有受影响的 InferenceService。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/1012757ec3aec187d855.svg" alt="PlantUML 图 6" loading="lazy"><figcaption>PlantUML 图 6</figcaption></figure>

*原理示意：不同来源的变化最终映射到同一个主资源键，由同一个 Reconciler 根据最新可见状态处理。*

需要特别注意，`Owns` 只是注册监听关系，并不会自动为子资源建立所有权。创建 Deployment 和 Service 时，仍然需要调用 `ctrl.SetControllerReference` 等方法写入对应的所有者引用。

### 2. Reconcile：一次协调具体做什么

监听关系解决了何时触发协调的问题，`Reconcile()` 则定义每次协调应该完成的业务工作。

```go
func (r *InferenceServiceReconciler) Reconcile(
    ctx context.Context, req ctrl.Request,
) (ctrl.Result, error) {
    var svc servingv1.InferenceService
    if err := r.Get(ctx, req.NamespacedName, &svc); err != nil {
        return ctrl.Result{}, client.IgnoreNotFound(err)
    }
    if !svc.DeletionTimestamp.IsZero() {
        return ctrl.Result{}, nil
    }

    dep, err := r.reconcileDeployment(ctx, &svc)
    if err != nil {
        return ctrl.Result{}, err
    }
    if err := r.reconcileService(ctx, &svc); err != nil {
        return ctrl.Result{}, err
    }
    return ctrl.Result{}, r.updateStatus(ctx, &svc, dep)
}
```

整个函数可以按四个步骤阅读：

<figure><img src="../../media/kubernetes/controller-and-operator-internals/4911d08c08ef9abe8bf6.svg" alt="PlantUML 图 7" loading="lazy"><figcaption>PlantUML 图 7</figcaption></figure>

| 步骤 | 主要任务 |
| --- | --- |
| 读取主资源 | 对象不存在时结束；其他读取错误交给框架处理重试 |
| 判断删除状态 | 删除中的对象不再补建资源；需要 Finalizer 时在此执行清理分支 |
| 协调工作负载 | 将 `spec.modelName` 转换成 vLLM 启动参数，将 `spec.replicas` 同步到 Deployment，并维护 Service 的端口和选择器 |
| 回填状态 | 根据实际观察结果更新 InferenceService 的状态 |

`reconcileDeployment` 与 `reconcileService` 应使用稳定的资源名称。若同名对象已经存在，要先核对其所有者 UID，防止误接管其他业务对象。更新时仅修改当前控制器负责的字段，例如更新 Service 的端口与选择器时，仍应保留由集群分配的 `clusterIP`。

函数开头的两个返回分支对应删除过程中的不同时刻。`Get` 仍然成功且 `!svc.DeletionTimestamp.IsZero()` 成立时，CR 还在，控制器已经能看出用户要求停止服务。这里检查字段是否有值，无需拿它和当前时间做比较。若继续执行 `reconcileDeployment`，控制器反而可能把正在回收的工作负载重新建出来。

这段教学代码只管理可级联回收的子资源，因此可以在删除分支直接返回。若登记了上一节的路由 Finalizer，就要在这个分支先撤销路由，再移除自己的标识并提交更新。撤销失败时保留标识，返回错误以便重试。即使上次已经撤销成功、仅更新 CR 失败，再次执行时也应当把“路由已不存在”视为成功。

等到 CR 已经从 API 中移除，队列里仍可能留有一次协调任务。此时 `Get` 返回 `NotFound`，`client.IgnoreNotFound(err)` 会让这次协调正常结束，其他读取错误仍会向上传递。

### 3. 状态回填：为什么不能只判断 Ready 副本数

修改副本数与更换模型都会触发 Reconcile，但二者的完成条件不同。扩容主要关注副本是否达到目标；更换模型不仅要关心副本是否可用，还要关心**当前提供服务的是否已经是目标版本**。

假设某个单副本服务正在更换模型。滚动更新期间，旧 Pod 仍然能够接收请求，新 Pod 可能还在加载权重。此时 `readyReplicas` 仍可能等于 1，但模型升级显然尚未完成。

因此，判断 Deployment 滚动更新是否完成，需要联合检查模板代数、新版副本数量和可用副本数量。下面保留原稿中的判断逻辑。`desired` 来自已经应用默认值的 CR，`dep` 是本轮协调所得到的 Deployment。

```go
s := dep.Status
observed := s.ObservedGeneration >= dep.Generation
complete := observed &&
    s.UpdatedReplicas == desired &&
    s.Replicas == desired &&
    s.AvailableReplicas == desired

svc.Status.ReadyReplicas = s.ReadyReplicas
svc.Status.Selector = metav1.FormatLabelSelector(dep.Spec.Selector)
```

| 判断 | 解决的问题 |
| --- | --- |
| `ObservedGeneration >= Generation` | Deployment 控制器是否观察到了当前配置 |
| `UpdatedReplicas == desired` | 符合新模板的非终止副本数是否达到期望 |
| `Replicas == desired` | 是否还存在超出目标数量的非终止副本 |
| `AvailableReplicas == desired` | 满足可用条件的副本数是否达到期望 |

注意，第一项比较的是 **Deployment 自己的 generation 和 observedGeneration**。不能拿 InferenceService 的 generation 与 Deployment 的 observedGeneration 直接比较，因为它们属于不同的资源对象，代数独立演进。

### 4. 用 Conditions 表达多个状态维度

对推理服务而言，“可以接收流量”和“本次发布已经完成”并不是同一个概念。因此，可以使用两个独立的 Condition，而不是把所有运行情况压缩成单一的布尔值。

| Condition | 本文教学示例中的语义 |
| --- | --- |
| `Available` | 至少有一个满足可用条件的副本可以提供服务 |
| `RolloutComplete` | 上一节的完整滚动更新条件已满足 |

下面以单副本服务的滚动更新为例，说明两个条件为什么可能不同步。

<figure><img src="../../media/kubernetes/controller-and-operator-internals/f0abed9593aa2d746755.svg" alt="PlantUML 图 8" loading="lazy"><figcaption>PlantUML 图 8</figcaption></figure>

*示意：假设旧版本在更新期间始终可用，且状态已及时回填。图中不是对每一种滚动更新结果的保证。*

Condition 的 `observedGeneration` 应记录本次处理的 **InferenceService 自身的代数**，从而帮助调用方判断这份状态对应哪一代业务声明。`reason` 则应准确描述原因：只有确认模型正在加载时才使用 `WaitingForModelLoad`，否则采用 `RolloutInProgress` 更符合实际观测。

状态有变化时，再通过 `r.Status().Patch` 或 `Update` 提交。无条件重复写入状态可能产生额外的事件和协调任务。如果本轮发现 Deployment 尚未完成发布，可以正常结束；后续 Deployment 的状态变化将经由 `Owns` 再次触发协调。

### 5. 四种典型操作如何由不同控制器完成

将前面的设计放回实际使用场景中，可以看到 Operator 并不需要直接处理每一个 Pod 的变化，而是将副本维护和版本切换委托给内置控制器。

| 操作 | 首先需要修正的资源 | 最终负责落实的组件 | 预期结果 |
| --- | --- | --- | --- |
| 副本数从 1 改为 2 | Deployment 的副本数 | Operator、Deployment Controller、ReplicaSet Controller | 稳定模板下增加一个 Pod |
| 修改模型名称 | Deployment 的 Pod 模板 | Operator、Deployment Controller、ReplicaSet Controller | 新 ReplicaSet 逐步替换旧版本 |
| 删除 Service | Service | InferenceService Operator | 重新建立符合声明的访问入口 |
| 删除一个 Pod | Pod | ReplicaSet Controller | 补建缺失的 Pod，Operator 根据后续状态回填 CR |

最后两行尤其能体现职责边界。Service 属于 Operator 直接管理的子资源，Pod 的副本数量则由 ReplicaSet 管理。Operator 无须重写已有的副本维护和调度逻辑，只需保证业务声明与受控工作负载保持一致，并向使用者准确报告结果。

## 七、总结：把控制器看成一条状态反馈链

从 Deployment 自动补建 Pod，到 InferenceService Operator 管理 vLLM 工作负载，底层遵循的是同一套控制思想：**声明期望、观察现状、计算差异、执行修正、重新观察。**

读控制器源码时，可以沿着三条相互衔接的路径展开：

| 路径 | 关键组件 | 核心问题 |
| --- | --- | --- |
| 状态同步 | API Server、Reflector、Informer、Indexer、Lister | 如何获得可重建的资源视图？ |
| 任务调度 | 事件映射、Workqueue、worker | 哪个对象需要协调，如何去重和重试？ |
| 业务协调 | Reconciler、CRD、子资源、Conditions | 如何将期望落实到实际资源，并反馈运行结果？ |

对于 Operator 开发，最值得关注的是每一层的责任边界：谁拥有某个资源、谁负责写入某个字段、谁判断操作是否完成。只要这些问题足够清晰，就可以把复杂的应用运维过程拆成多个能够独立运行、支持重试、最终相互协作的控制循环。

## 附录 · 源码阅读路线

### 1. 从官方 sample-controller 理解事件映射

Kubernetes 官方的 [sample-controller](https://github.com/kubernetes/sample-controller) 定义了一个名为 `Foo` 的自定义资源。用户在 Foo 中指定 Deployment 名称和副本数，控制器负责创建或调整 Deployment，再把可用副本数写回 Foo。它和第六节的示例管理不同的业务对象，底层使用的仍然是同一种协调机制。

在 [controller.go](https://github.com/kubernetes/sample-controller/blob/master/controller.go) 中，从“用户修改 Foo”和“Deployment 就绪数变化”两个入口读，比顺着文件中的函数定义逐个阅读更容易理解。

| 入口或阶段 | 函数与关键行为 |
| --- | --- |
| Foo 变化 | `enqueueFoo` 提取 Foo 的命名空间和名称，加入工作队列 |
| Deployment 变化 | `handleObject` 查找控制器所有者，确认是 Foo 后调用 `enqueueFoo` |
| worker 取出任务 | `processNextWorkItem` 调用 `Get`，通过 `defer` 保证最后调用 `Done` |
| 按状态协调 | `syncHandler` 读取 Foo 和 Deployment，检查资源归属，维护副本数并更新 Foo 状态 |
| 处理结果 | 成功后 `Forget` 清除退避记录，可重试错误通过 `AddRateLimited` 延迟入队 |

对照第六节的 `For` 和 `Owns`，能看到两种实现对同一个问题的处理方式。sample-controller 自己编写事件映射和 worker，controller-runtime 将它们封装在控制器框架中，业务代码直接接收主对象的键。

### 2. 从行为定位底层实现

下表以 Kubernetes v1.34.0 和 client-go v0.34.0 为阅读基线。示例仓库的默认分支可能随版本演进，表中的文件链接固定到相应版本。

| 关注的行为 | 阅读入口 |
| --- | --- |
| 初始同步与断线恢复 | [reflector.go](https://github.com/kubernetes/client-go/blob/v0.34.0/tools/cache/reflector.go) 中的 `ListAndWatch` 及其上下文版本 |
| 增量记录与通知顺序 | [delta_fifo.go](https://github.com/kubernetes/client-go/blob/v0.34.0/tools/cache/delta_fifo.go) 的 `Pop`，以及 [shared_informer.go](https://github.com/kubernetes/client-go/blob/v0.34.0/tools/cache/shared_informer.go) 中的 `HandleDeltas` |
| 同一个键再次入队 | [queue.go](https://github.com/kubernetes/client-go/blob/v0.34.0/util/workqueue/queue.go) 的 `Add`、`Get` 和 `Done`，对照图 3 |
| 删除标记与活跃副本 | [ObjectMeta](https://github.com/kubernetes/apimachinery/blob/v0.34.0/pkg/apis/meta/v1/types.go) 的 `DeletionTimestamp`，再看 [updatePod](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/controller/replicaset/replica_set.go) 及 [IsPodActive](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/controller/controller_utils.go) |
| 补建与创建确认 | [replica_set.go](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/controller/replicaset/replica_set.go) 的 `syncReplicaSet`、`manageReplicas`，以及 [ControllerExpectations](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/controller/controller_utils.go) |
| 滚动更新完成条件 | [deployment_util.go](https://github.com/kubernetes/kubernetes/blob/v1.34.0/pkg/controller/deployment/util/deployment_util.go) 中的 `DeploymentComplete` |

### 3. 官方文档

- 基础机制　[Controllers](https://kubernetes.io/docs/concepts/architecture/controller/) · [Deployment](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) · [API 的版本与 Watch](https://kubernetes.io/docs/reference/using-api/api-concepts/)
- 自定义资源　[CRD 与子资源](https://kubernetes.io/docs/tasks/extend-kubernetes/custom-resources/custom-resource-definitions/) · [Operator 模式](https://kubernetes.io/docs/concepts/extend-kubernetes/operator/) · [所有者引用](https://kubernetes.io/docs/concepts/overview/working-with-objects/owners-dependents/) · [Finalizers](https://kubernetes.io/docs/concepts/overview/working-with-objects/finalizers/)
- 开发参考　[controller-runtime Builder](https://pkg.go.dev/sigs.k8s.io/controller-runtime/pkg/builder) · [Client](https://pkg.go.dev/sigs.k8s.io/controller-runtime/pkg/client) · [Kubebuilder 控制器实现](https://book.kubebuilder.io/cronjob-tutorial/controller-implementation)
