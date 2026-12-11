---
title: AI 集群通信技术全景：从底层互联到上层通信库
date: 2026-12-11
description: 分层梳理 AI 集群的机内互联、跨节点网络与通信库，以及训练和推理中的工程取舍。
tags:
  - GPU Networking
  - NCCL
  - RDMA
sourceId: 536f4f3ab72501cec4b607f6973c4ad012f78633110f17d0e4d72fa555d4d843
---

在大模型训练与分布式推理里，算力（GPU）固然重要，但**通信**往往才是决定集群扩展效率（MFU）和推理延迟的瓶颈。这篇笔记梳理 AI 算力集群里的通信技术栈：机内互联（NVLink、PCIe）、机间网络（TCP、IB、RoCE、GPUDirect RDMA）、上层通信库（NCCL、Gloo、NIXL），以及不同场景下的选型。

和其他几篇笔记的分工：通信原语、代价模型、Ring / Tree 算法见 [集合通信笔记](../collective-communication/)；DDP（分布式数据并行）怎样使用这些通信见 [PyTorch 分布式数据并行核心原理与通信架构](../../pytorch/pytorch-ddp/)。

> **版本与证据说明：** 带宽规格是各代硬件的公开数字，标 **[文档]**；标 **[实测]** 的来自本项目训练机（每台 4×V100-SXM2，NVLink 全连接，两台之间只有 TCP；torch 2.2.0a0 / CUDA 12.3 / NCCL 2.19.3）的实验。本项目的环境里**没有** InfiniBand、RoCE 或 GPUDirect RDMA，所以这几项只有文档层面的说明，没有本项目的实测。项目有两条线：**TFT**（Temporal Fusion Transformer，时间序列预测模型，在 GPU 上训练）和 **强化学习策略模型**（为每个对象每天选一个调整系数，在 CPU 上训练）。

---

## 全景：AI 通信技术栈分层

在 AI 集群里，**NVLink**、**RDMA（IB / RoCE）**、**NCCL**、**NIXL** 经常被同时提到，但它们分属不同层级，合起来构成“机内高速互联 + 机间高效传输 + 上层语义抽象”的完整体系。

图 1 是通用的通信技术栈：

<figure><img src="../../media/communication/ai-cluster-communication/eaa66c5e9a6bb5625ae4.svg" alt="AI 集群通信技术栈" loading="lazy"><figcaption>AI 集群通信技术栈</figcaption></figure>

*图 1　通用的通信技术栈。实测覆盖三条路径：预测模型单机走 NVLink、跨机走 TCP，强化学习策略模型在 CPU 上走 Gloo。*

### 核心组件速览

| 技术名称 | 所属层级 | 主要传输范围 | 核心作用与典型场景 |
| :--- | :--- | :--- | :--- |
| **NVLink / NVSwitch** | 硬件互联总线 / 交换芯片 | 节点内（及 NVSwitch 域内）GPU 之间 | 绕开 PCIe 的带宽瓶颈，让 GPU 显存之间超高带宽直连；适合**张量并行（TP）**这类高频通信 |
| **PCIe** | 通用总线 | CPU ↔ GPU、GPU ↔ GPU（无 NVLink 时）、GPU ↔ 网卡 | 没有 NVLink 时的降级路径；GPU 与网卡之间的通道 |
| **RDMA** | 网络传输机制 | 跨服务器节点之间 | **远程直接内存访问**（常见实现是 IB 与 RoCEv2）：网卡直接读写远端内存 / 显存，绕过 CPU 与内核协议栈 |
| **NCCL** | 集合通信库 | 单机多卡 / 多机多卡 | NVIDIA 的集合通信库，针对 AllReduce（全归约）、AllGather（全收集）等多卡同步原语做拓扑优化，是**大模型训练**的核心 |
| **Gloo** | 集合通信库 | CPU（也可用于 GPU，但很受限） | PyTorch 内置的跨平台后端；CPU 训练通常用它 |
| **NIXL** | 点对点数据搬运库 | GPU 显存、主机内存、存储之间 | NVIDIA 面向**推理**的点对点传输库，统一抽象底层介质，为 **PD 分离里的 KV Cache 传输**优化 |

各章回答的问题：

| 章节 | 回答的问题 |
| :--- | :--- |
| 一、机内互联 | NVLink 各代带宽多少，PCIe 是什么角色 |
| 二、机间传输：TCP 与 GPUDirect RDMA | 数据怎样从一台机器的 GPU 到另一台的 GPU，TCP 与 RDMA 差在哪 |
| 三、IB 与 RoCE | 两种 RDMA 网络的硬件要求与取舍 |
| 四、带宽阶梯 | 把各层带宽放在一起，差多少 |
| 五、软件生态 | NCCL、Gloo、MPI、NIXL 各自管什么 |
| 六、选型与排查 | 什么场景需要什么网络；常用环境变量 |

---

## 一、机内互联：NVLink、NVSwitch 与 PCIe

> **本章要点：** 一台机器内部，GPU 之间优先走 NVLink（单向每卡 150–900 GB/s），没有 NVLink 才降级到 PCIe（单向约 32–64 GB/s）；带 NVSwitch 的机器里任意两张卡都能以满带宽互通。

### 1. NVLink 各代带宽

| 代 | 代表 GPU | 每条链路（单向） | 链路数 | 每卡单向 / 双向 |
| :--- | :--- | :--- | :--- | :--- |
| NVLink 2 | V100 | 25 GB/s | 6 | 150 / 300 GB/s |
| NVLink 3 | A100 | 25 GB/s | 12 | 300 / 600 GB/s |
| NVLink 4 | H100 | 25 GB/s | 18 | 450 / 900 GB/s |
| NVLink 5 | B200 | 50 GB/s | 18 | 900 / 1,800 GB/s |

> 表中是各代 NVLink 的公开规格，取自 NVIDIA 各代产品的规格表与 NVLink 页面（该页面只列较新的几代，V100、A100 的数字见各自的数据手册）。**[文档]** 网上常见的 “NVLink 带宽 600 / 900 GB/s” 指的是**双向**总和，做带宽对比时要先统一口径；本笔记里的对比图一律用单向。

**NVSwitch** 是把多张 GPU 的 NVLink 连成全互联的交换芯片：8 卡的 HGX（NVIDIA 的 GPU 服务器基板平台）服务器里任意两张卡之间都能跑满单卡的 NVLink 带宽；GB200 NVL72 更把这个 NVLink 域扩展到整个机柜的 72 张 GPU。没有 NVSwitch 的机器（如本项目的 SXM2 V100 机器）靠 GPU 之间直连的 NVLink 链路：4 张卡两两各用 2 条链路相连，即 `nvidia-smi topo -m` 里的 `NV2`。

### 2. PCIe 的角色

没有 NVLink 时（如多张 RTX 4090），GPU 之间的通信要走 PCIe：PCIe 4.0 x16 单向约 32 GB/s，PCIe 5.0 x16 约 64 GB/s **[文档]**。即使有 NVLink，PCIe 仍是 GPU 与网卡、GPU 与 CPU 之间的通道；这也是 GPUDirect RDMA 要发挥最大效能时，网卡最好与 GPU 挂在同一个 PCIe Switch 或同一个 NUMA 节点下的原因（见第三章）。

> **项目对照：** 本项目每台机器 4 张 V100-SXM2，两两 `NV2`。V100 的单卡单向峰值是 150 GB/s，机内 NCCL all-reduce 的 busbw 实测约 121 GB/s（495 MB 消息），是峰值的 81%；NCCL 的拓扑日志里也有个 120 GB/s（每条环 20 GB/s × 6 条环），但那是 NCCL 为 V100 NVLink 内置的常数，不是测量，不能当作独立印证。**[实测]**

---

## 二、机间传输：传统 TCP 与 GPUDirect RDMA

> **本章要点：** 多机多卡本质上是“两层架构”：机内走 NVLink / PCIe，机间走网络。机间用 TCP 还是 RDMA，决定了通信延迟与 CPU 开销；TCP 路径要多次拷贝并经过内核协议栈，GPUDirect RDMA 让网卡直接读写 GPU 显存，两端 CPU 都不参与数据面。

### 1. 传统 TCP 互联的工作机制与瓶颈

没有 IB 或 RoCE 硬件时，**TCP 互联**是最通用的跨节点方案。以 NCCL 的 Socket 传输为例，一段数据要经历：

1. **GPU → 主机内存：** 普通网卡不能直接读显存，数据先经 PCIe 拷到主机的锁页（pinned）缓冲区。
2. **内核协议栈：** 由 NCCL 的一个 **CPU proxy 线程**调用 socket 发送，数据经过操作系统内核的 TCP/IP 协议栈（切包、加报头、拥塞控制、重传），再交给网卡驱动。
3. **跨机传输：** 经普通以太网交换机到达目标机器。
4. **逆向路径：** 目标机的网卡 → 内核解包 → CPU proxy 线程接收 → 主机缓冲区 → 拷到 GPU 显存。

> **核心瓶颈：** 频繁的 `GPU 显存 ↔ 主机内存` 拷贝、CPU 协议栈的开销，以及普通以太网的带宽上限，使得纯 TCP 在大梯度的训练里很容易成为瓶颈。（路径描述来自 NCCL 的 Socket 传输设计，**[文档]**。）

### 2. 破局之道：GPUDirect RDMA

**GPUDirect RDMA** 允许支持 RDMA 的网卡通过 PCIe 总线直接读写本机 GPU 显存，并经高速网络直接写入远端节点的 GPU 显存，全程**零拷贝**、**旁路内核**，两端 CPU 都不介入数据面。

图 2 把两条路径并排画出来：

<figure><img src="../../media/communication/ai-cluster-communication/7b7d39f132d9a600f26c.svg" alt="传统 TCP 与 GPUDirect RDMA 的数据路径" loading="lazy"><figcaption>传统 TCP 与 GPUDirect RDMA 的数据路径</figcaption></figure>

*图 2　传统 TCP 路径与 GPUDirect RDMA 路径的对比。*

### 3. 本项目的实测：只有 TCP

> **项目对照：** 本项目的两台训练机之间**只有 TCP**（MTU 1450，往返约 84 µs，没有 IB / RDMA），NCCL 日志里能看到 `NET/IB : No device found.` 然后 `NET/Socket : Using [0]eth0:<ip>`，以及 `NET/Socket : GPU Direct RDMA Disabled for HCA 0 'eth0'`。**[实测]** 在这条路径上：
>
> - 495 MB 的 all-reduce，机内 4 卡 6.1 ms（busbw 121 GB/s），跨机 4+4 437 ms（busbw 1.98 GB/s），时间差约 71 倍；4 B 的小消息则是 40 µs 对 115 µs，只差约 2.9 倍。
> - 调 NCCL 的 socket 参数（`NCCL_SOCKET_NTHREADS` × `NCCL_NSOCKS_PERTHREAD`，乘积 4–8）能把跨机 busbw 从 1.96（默认设置的对照组，与上一条的 1.98 是不同批次的测量）提到 2.6–3.2 GB/s，提高 34%–61%；乘积大到 32、64 反而回落。
> - 结论：在没有 RDMA 的环境里，NCCL 的 Socket 传输默认每条连接只用 1 个辅助线程、1 个 socket；调大这两个值能多拿到三四成到六成的带宽，但本项目没有可靠的网络上限数据，不能说“打满”，而且离机内 NVLink 仍差近两个数量级。
>
> 完整数据见 [集合通信笔记 §二](../collective-communication/#%E4%BA%8C%E4%BB%A3%E4%BB%B7%E6%A8%A1%E5%9E%8B%E6%90%AC%E4%B8%80%E6%AC%A1%E8%A6%81%E5%A4%9A%E4%B9%85busbw-%E6%80%8E%E4%B9%88%E8%AF%BB)。

---

## 三、跨节点高速网络：InfiniBand（IB）与 RoCE

> **本章要点：** IB 和 RoCE 是实现 RDMA 的两条路线：IB 全套专用、原生无损、性能极致；RoCE 复用以太网、成本低，但要把网络调成“无损”，运维更费功夫。两者都不是改软件配置就能得到的，都需要专用硬件。

用一句话区分：

- **IB（InfiniBand）** 是“专门新建的高速公路”：性能极致、原生无损，但全套专用、成本高。
- **RoCE（RDMA over Converged Ethernet）** 是“在现有以太网大路上改造出的快车道”：复用以太网生态、成本较低，但要精细调优才能避免丢包。

### 1. 升级到 IB 或 RoCE 需要哪些硬件

**仅靠改软件配置或升级驱动，无法让普通网卡跑出真正的 IB 或高性能 RoCE。** 真正的 RDMA 依赖网卡芯片对协议的硬件卸载（offload）和内存直接访问引擎。

**方案 A：InfiniBand（IB）：全套专用硬件。** IB 是独立于以太网的专用通信标准（目前主要由 NVIDIA / Mellanox 主导），不能与普通以太网设备混用：

- 专用 IB 网卡（HCA），如 NVIDIA ConnectX-6 / ConnectX-7 的 IB 版；
- 专用 IB 交换机，如 NVIDIA Quantum 系列；
- 专用线缆与光模块，匹配 HDR（200 Gb/s）、NDR（400 Gb/s）等速率；
- 子网管理器（Subnet Manager）：运行在交换机或主机上，负责拓扑发现与路由分配。

**方案 B：RoCE v2：半专用的以太网硬件。** RoCE v2 基于 UDP/IP，运行在标准以太网上，但对硬件与网络配置仍有硬性要求：

- **支持 RoCE 的智能网卡（RNIC）：** 普通板载网卡不支持硬件级 RoCE，要换成支持 RDMA 卸载的高速网卡（如 NVIDIA ConnectX 以太网版、Broadcom NetXtreme）。
- **支持“无损网络”的数据中心交换机：** RDMA 对丢包很敏感（一旦丢包，重传会让吞吐骤降），所以交换机要支持 **PFC（基于优先级的流量控制）** 和 **ECN（显式拥塞通知）**，构成无损以太网。
- **服务器的 PCIe 拓扑：** 为了让 GPUDirect RDMA 发挥最大效能，网卡与 GPU 应尽量挂在同一个 PCIe Switch 下或同一个 NUMA 节点内，避免跨 NUMA 带来的性能折损。

### 2. 三种跨机方案对比

| 对比维度 | 传统 TCP（Socket / Gloo） | RoCE v2（以太网上的 RDMA） | InfiniBand（IB） |
| :--- | :--- | :--- | :--- |
| **硬件成本** | 极低（普通网卡 + 普通交换机） | 中等（RNIC + 无损交换机） | 高（全套专用网卡 / 交换机 / 线缆） |
| **与现有网络兼容** | 完全兼容 | 兼容（可与普通以太网互通） | 不兼容（独立的物理网络） |
| **CPU 占用** | 高（协议栈计算 + 内存拷贝） | 极低（硬件卸载，零拷贝） | 极低（完全硬件卸载） |
| **通信延迟** | 数十到数百微秒（本项目实测往返约 84 µs） | 约 1–5 µs（硬件与配置相关） | 约 1–5 µs，通常略低于 RoCE |
| **运维复杂度** | 简单（有 IP 能 ping 通即可） | 复杂（要精细调优 PFC / ECN，防死锁与丢包） | 中等（要配置子网管理器） |
| **典型使用** | 数据并行、中小模型、没有 RDMA 的环境 | 大规模训练与推理集群 | 大规模训练集群 |

> 延迟数字是通行的量级，具体取决于硬件、拓扑与配置，**[文档]**，本项目只测过 TCP 那一列。
>
> **关于“超大规模必须用 IB”的说法：** 这并不成立。Meta 公开过他们的 RoCE 训练网络：把数万张 GPU 互联起来，训练了 Llama 3.1 405B 等模型；同时文章也提到 RoCE 的流控比 InfiniBand 粗粒度，需要在拥塞扩散与带宽利用率之间更仔细地平衡。（来源：Meta Engineering，[RoCE networks for distributed AI training at scale](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)，2024-08-05。**[文档]**）所以 IB 与 RoCE 的取舍主要是**成本、生态与运维能力**，不是规模的硬门槛。

> **避坑提示：什么是 Soft-RoCE（RXE）？** Linux 内核自带的 Soft-RoCE 驱动模块可以用纯软件在普通网卡上模拟 RoCE 协议，通常只用于开发测试、验证代码逻辑，**没有硬件卸载，不能带来性能提升**，不要用于生产训练。**[文档 / 经验]**

---

## 四、带宽阶梯：把各层的数字放在一起

> **本章要点：** 机内 NVLink 比以太网高近两个数量级。本项目的跨机 TCP 实测只相当于 10–25 GbE 的水平，所以梯度很大的任务不适合跨机，而“跨机多卡”能不能划算，取决于每步的通信量和计算时间之比。

图 3 把各层互联的带宽放在同一张图里：

<figure><img src="../../media/communication/ai-cluster-communication/2a7747218e711ab2a50d.svg" alt="带宽阶梯：互联规格与本项目实测的对比" loading="lazy"><figcaption>带宽阶梯：互联规格与本项目实测的对比</figcaption></figure>

*图 3　各层互联的带宽（GB/s，对数坐标）。蓝点是规格（单向线速率），橙色菱形是本项目实测。NVLink 2（V100）的单卡单向峰值 150 GB/s，实测 NCCL busbw 121 GB/s；跨机 TCP 默认设置下 1.98 GB/s，调 socket 参数后最好的一组 3.16 GB/s，与 10–25 GbE 同一量级。注意 busbw 在 Ring 下才约等于链路速率，Tree 下会高估。*

**几点读法：**

1. **规格与实测要分开看。** 蓝点是线速率，没有任何协议开销；橙点是实际跑出来的。机内 NVLink 实测达到峰值的 81%；跨机这条链路的网卡线速率本项目没有记录，只有实测值（2–3 GB/s）。另外要注意：Python socket 测得的 TCP 多流是 2.26 GB/s，而 NCCL 调参后跑到了 3.16 GB/s，说明“网络的真实上限”并没有测准，**那个 2.26 只是该测试工具的结果**。**[实测]**
2. **跨机能不能划算，看一个比值。** 粗略地，跨机 4+4 每步的通信开销约等于“梯度大小 ÷ 2–3 GB/s × 约 1.75”（495 MB 的梯度约 0.3–0.4 s）。只有每步的计算时间远大于这个数，跨机才划算。**[推算]** 本项目的合成负载 M124（梯度 495 MB）在 4+4 上，每卡 1,024 / 4,096 / 16,384 个 token 时对单卡的扩展效率分别是 17% / 47% / 85%（调 socket 参数后 25% / 57% / 88%）。**[实测]**
3. **TFT 自己的梯度只有 3.8 MB**，机内通信几乎可以忽略（占步时 0.05%–0.15%）；跨机一次约 5.9 ms，约占步时的 4%–5%，通信不是瓶颈。项目的结论是 **TFT 不需要跨机**：单机 4 卡一次完整训练只要约 1.27 小时，再加一台机器带来的复杂度不值得。**[推算]**

---

## 五、软件生态：训练与推理的通信库

> **本章要点：** 底层硬件决定带宽上限，通信库决定框架能不能把它榨出来。训练是“参与方固定、数据规整、集体同步”，用 NCCL / Gloo 这类集合通信库；推理的 PD 分离是“动态请求、点对点、海量 KV Cache”，用 NIXL 这类点对点库。

### 1. 分布式训练：集合通信库

训练里的通信以**规整、同步的集合通信**为主（梯度 `AllReduce`、参数 `AllGather` 等，见 [集合通信笔记](../collective-communication/)）。常见实现：

1. **NCCL（NVIDIA 最主流的方案）。**
   - 默认优先探测 IB / RoCE 网卡；没有 RDMA 硬件就自动回退到 **NCCL over Socket（TCP）**。
   - 对 PyTorch 等框架完全透明，业务代码不用改。Socket 模式默认每条连接 1 个辅助线程、1 个 socket，可以用环境变量调大（见第六章）。
2. **Gloo（PyTorch 内置的轻量后端）。**
   - Meta 开源，走 TCP，配置极简，适合小规模多机验证、CPU 训练。
   - **GPU 张量支持很受限：** PyTorch 2.2 里只支持 broadcast 和 all_reduce，且要经过 CPU；CPU 张量也不支持 reduce_scatter 与 all_to_all。所以 GPU 训练一般用 NCCL，Gloo 只做控制面。**[文档]**
3. **MPI over TCP（传统超算与学术界的方案）。** 基于 OpenMPI / MPICH，用 `mpirun` 启动，常与 Horovod 配合，见于高校集群。
4. **云厂商的旁路内核变种（如 AWS EFA、阿里云 eRDMA）。** 公有云为了解决标准内核 TCP 性能差的问题，在以太网之上做的用户态旁路传输，性能介于普通 TCP 与标准 RoCE 之间。

### 2. 分布式推理：NIXL 与 PD 分离

随着推理向 **Prefill（预填充）与 Decode（解码）分离**的架构演进，传统集合通信库不太合适了：

- **训练（NCCL）：** 参与方固定、数据量规整、集体同步。
- **推理（NIXL）：** 请求动态到达，节点之间不对齐，搬运的是海量 KV Cache，是**点对点（P2P）**的。

**NIXL（NVIDIA Inference Xfer Library）** 统一抽象了 NVLink、RDMA（IB / RoCE）、主机内存乃至本地存储等不同介质，为分布式推理（如 NVIDIA Dynamo、llm-d 里的 PD 分离）提供低延迟、异步、点对点的 KV Cache 传输。PD 分离本身的原理见 vLLM 笔记 §四。

### 3. 什么时候用哪个

| 场景 | 通信库 | 传输 |
| :--- | :--- | :--- |
| GPU 训练（单机或多机） | NCCL | 机内 NVLink / PCIe；机间 IB / RoCE，没有就用 Socket |
| CPU 训练（强化学习策略模型） | Gloo | TCP（同机多进程也是） |
| GPU 训练里的控制面（指标汇总、`monitored_barrier`） | Gloo | TCP |
| PD 分离的 KV Cache 传输 | NIXL | NVLink / RDMA / 主机内存 |
| 传统 HPC、Horovod | MPI | 取决于 MPI 的实现 |

---

## 六、工程选型与排查

> **本章要点：** 先看梯度（或激活）的大小和每步的计算时间，再决定要不要升级网络；排查时先确认 NCCL 选的传输是不是预期的那条，再用环境变量逐个验证。

### 1. 网络选型指南

- **单机能装下模型，只想多机扩展数据吞吐（纯 DDP）：** NCCL over TCP 可能就够。判断方法见第四章 §2：每步通信约 “梯度大小 ÷ 2–3 GB/s × 1.75”，只有计算时间远大于它才划算。优化手段：梯度累积降低通信频率，通信与计算重叠（Overlap）藏延迟，必要时 fp16 压缩。本项目在跨机 4+4 的合成负载上，累积 4 次让每个 micro-step 的耗时下降 31%–34%，fp16 压缩下降 26%–36%。**[实测，每格 1–3 次]**
- **模型太大，必须跨机切分（TP / PP / EP）：** 建议使用 **RoCE v2 或 InfiniBand**。原因是 TP 每层前向反向都要同步激活、EP 每层要做 AllToAll，通信在关键路径上、藏不住（PP 的通信量小，对网络的要求低得多）；跨机 TCP 的带宽（本项目实测 2–3 GB/s）和延迟都撑不住。**这是依据通信量与带宽比值做的推断，本项目没有在 RDMA 环境上做过对照实验。** **[推断]**

### 2. 常用环境变量速查

NCCL 的环境变量以 [NCCL 官方文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) 为准。下面是排查多机通信时最常用的几个（语义已对照文档核对）：

```bash
# 1. 指定 NCCL 使用的网卡（避免误选 docker0、lo 等）
#    前缀匹配；^ 开头表示排除；= 开头表示精确匹配。默认不会选 lo 和 docker*，除非没有别的可用
export NCCL_SOCKET_IFNAME=eth0

# 2. 禁用 InfiniBand / RoCE，强制回退到 IP socket（用于排查 RDMA 故障）
export NCCL_IB_DISABLE=1

# 3. 禁用 GPU 之间的 P2P（NVLink / PCIe 直连），用来判断是不是 P2P 的硬件 / 驱动问题
export NCCL_P2P_DISABLE=1

# 4. 开日志：INFO 看拓扑与传输，WARN 只看错误；NCCL_DEBUG_SUBSYS 可以按子系统过滤（如 INIT,NET,GRAPH）
export NCCL_DEBUG=INFO

# 5. Socket 传输的并发度：每条连接的 CPU 辅助线程数 × 每个线程的 socket 数
#    线程数 1–16，两者乘积不超过 64；文档建议通用 100G 网络可手动设为 4
export NCCL_SOCKET_NTHREADS=4
export NCCL_NSOCKS_PERTHREAD=1

# 6. RoCEv2 的 GID 索引：较新的 NCCL（文档标注自 2.32 起）默认自动判断；老版本需要按 show_gids 的结果手动指定
export NCCL_IB_GID_INDEX=3
```

> **项目对照：** 本项目 NCCL 2.19.3 的跨机实验里，第 5 项是效果最明显的一个：乘积 4–8 的几个组合（如 4×1、4×2、1×8）把 495 MB 的 busbw 提高了 34%–61%，乘积 32、64 回落到接近默认。前几名之间的差别在测量噪声之内，所以结论是“乘积 4–8 比默认好”，不是某个组合最优。**[实测，每格 3 次]**

Gloo 对应的变量是 `GLOO_SOCKET_IFNAME`（指定网卡）。关于 `NCCL_ALGO` / `NCCL_PROTO`（强制算法与协议）见 [集合通信笔记 §四](../collective-communication/#%E5%9B%9Btree-%E4%B8%8E-nccl-%E7%9A%84%E7%AE%97%E6%B3%95%E9%80%89%E6%8B%A9)，DDP 层面的故障速查见 [DDP 笔记 §五](../../pytorch/pytorch-ddp/#%E4%BA%94%E5%B7%A5%E7%A8%8B%E5%AE%9E%E8%B7%B5%E6%9C%80%E5%B0%8F%E6%A8%A1%E6%9D%BF%E4%B8%8E%E6%8E%92%E6%9F%A5)。

---

## 附录 A：缩写速查

| 缩写 | 全称与含义 |
| :--- | :--- |
| NVLink / NVSwitch | NVIDIA 的 GPU 间高速互联 / 把多张 GPU 的 NVLink 连成全互联的交换芯片 |
| PCIe | Peripheral Component Interconnect Express，通用外设总线 |
| NUMA | Non-Uniform Memory Access，非一致内存访问；多路 CPU 服务器里每颗 CPU 带自己的内存 |
| RDMA | Remote Direct Memory Access，远程直接内存访问 |
| GPUDirect RDMA | 网卡通过 PCIe 直接读写 GPU 显存的技术 |
| IB / HCA | InfiniBand / Host Channel Adapter（IB 网卡） |
| RoCE / RNIC | RDMA over Converged Ethernet / RDMA-capable NIC |
| PFC / ECN | Priority Flow Control（基于优先级的流量控制）/ Explicit Congestion Notification（显式拥塞通知），构成无损以太网 |
| Soft-RoCE（RXE） | Linux 内核里用软件模拟 RoCE 的驱动 |
| EFA / eRDMA | AWS 的 Elastic Fabric Adapter / 阿里云的弹性 RDMA |
| NCCL / Gloo / MPI | NVIDIA Collective Communications Library / Meta 的集合通信库 / Message Passing Interface |
| NIXL | NVIDIA Inference Xfer Library，推理用的点对点传输库 |
| PD 分离 | Prefill–Decode Disaggregation，把预填充与解码拆到不同的实例上 |
| KV Cache | 注意力里缓存的 Key / Value，PD 分离里要在实例之间搬运 |
| MFU | Model FLOPs Utilization，模型算力利用率 |
| TP / PP / EP / DP | 张量并行 / 流水线并行 / 专家并行 / 数据并行 |
| busbw / algbw | 总线带宽 / 算法带宽，见 [集合通信笔记](../collective-communication/) |
| MTU / RTT | Maximum Transmission Unit（最大传输单元）/ Round-Trip Time（往返时间） |

---

## 参考与延伸阅读

- **NVIDIA NCCL 官方文档：** [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html)，其中 [环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) 一节有完整的说明与调优建议。
- **GPUDirect RDMA：** [Developing a Linux Kernel Module using GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html)。
- **NIXL：** [ai-dynamo/nixl](https://github.com/ai-dynamo/nixl)（分布式推理与 PD 分离里的点对点数据传输）。
- **NVLink 与 NVSwitch：** [NVIDIA NVLink 与 NVLink Switch](https://www.nvidia.com/en-us/data-center/nvlink/)。
- **RoCE 在大规模训练里的实践：** Meta Engineering，[RoCE networks for distributed AI training at scale](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)。
- **PyTorch 分布式：** [Distributed Overview](https://pytorch.org/tutorials/beginner/dist_overview.html)、[torch.distributed（2.2）](https://docs.pytorch.org/docs/2.2/distributed.html)（后端对原语的支持表）。
- **AWS EFA：** [Elastic Fabric Adapter](https://aws.amazon.com/hpc/efa/)。
- **相关笔记：** [集合通信](../collective-communication/)、[PyTorch DDP 核心原理与通信架构](../../pytorch/pytorch-ddp/)。
