---
title: 集合通信（Collective Communication）核心要点：原语、代价模型与 Ring / Tree 算法
date: 2026-12-11
description: 梳理集合通信原语、通信代价与带宽口径，并用 NCCL 实测对照 Ring、Tree 和链路表现。
tags:
  - Collective Communication
  - NCCL
  - All-Reduce
sourceId: 4bce8d4aa304cf6ee5dba63e8392b980a963e236ac419dc182d5521c2f0d93f3
---

这篇笔记回答分布式训练里绕不开的几个问题：多张卡之间“一起做”的通信操作有哪几种，各自怎样搬数据；搬一次要多久，实测数据怎么读；为什么 All-Reduce 最常用的算法是 Ring，什么时候该换 Tree；最后怎样用 nccl-tests 和 NCCL（NVIDIA 的 GPU 集合通信库）的日志验证自己的环境。

和其他几篇笔记的分工：硬件与通信库怎样分层、IB（InfiniBand）/ RoCE（RDMA over Converged Ethernet）/ RDMA（远程直接内存访问）见 [AI 集群通信全景](../ai-cluster-communication/)；DDP（分布式数据并行）怎样在训练里用这些原语见 [PyTorch 分布式数据并行核心原理与通信架构](../../pytorch/pytorch-ddp/)。

> **版本与证据说明：** 文中 NCCL 行为以 NCCL 2.19.3（CUDA 12.3，PyTorch 2.2.0a0）为准，日志和数字来自本项目训练机（每台 4×V100-SXM2，NVLink 全连接），标 **[实测]**；用公式从实测数据算出来的标 **[推算]**；没有在本项目环境里验证、只引自文档或论文的标 **[文档]**。busbw 的系数引自 nccl-tests 的 [PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)。注意：本项目的测量用了两套工具——单机实验同时用了 nccl-tests 和自写的 torch.distributed 脚本，跨机实验用的是自写脚本（busbw 口径与 nccl-tests 相同）；**两个工具的数字不能混用**（如单机 4 卡：torch 脚本在 1 GiB 处 121.0 GB/s，nccl-tests 在 512 MiB 处 130.0 GB/s，消息大小不同，不是同一点的对比）。本文的曲线与表格都来自自写脚本。

---

## 全景：集合通信用在训练和推理的哪些地方

先看它用在哪，再看每个原语怎么搬数据。下表按并行方式列出每一步要做的集合通信（Ψ 表示模型参数个数）：

| 并行方式 | 用到的集合通信 | 每卡收发的通信量（Ψ = 参数个数） | 能不能和计算重叠 |
| :--- | :--- | :--- | :--- |
| **DDP**（分布式数据并行，DistributedDataParallel） | AllReduce（梯度，分桶异步）；启动时 Broadcast 参数；每步前向前 Broadcast buffers | 约 2Ψ（Ring AllReduce：ReduceScatter 的 Ψ 加 AllGather 的 Ψ） | 能和反向传播重叠，可以跨机 |
| **ZeRO-1 / ZeRO-2** | ReduceScatter（梯度）+ AllGather（更新后的参数） | 合计 2Ψ，与数据并行（DP）的 AllReduce 相同 | 能重叠 |
| **ZeRO-3 / FSDP** | AllGather（前向取参数）+ AllGather（反向再取一次）+ ReduceScatter（梯度） | 3Ψ，是 DP 的 1.5 倍：用通信换显存 | 要提前预取才能重叠 |
| **张量并行 TP**（Megatron） | 每个 Transformer 层前向 2 次、反向 2 次 AllReduce（激活） | 随层数、序列长度、隐藏维度增长 | 在关键路径上，很难重叠，所以通常限制在一台机器的 NVLink 域内 |
| **序列并行 SP**（与 TP 配合） | 把 TP 的 AllReduce 拆成 ReduceScatter + AllGather | 总量不变，但激活显存下降 | 同 TP |
| **流水线并行 PP** | 相邻 stage 之间的 P2P Send / Recv（激活、激活梯度） | 小 | 靠微批次流水线隐藏，有“气泡” |
| **专家并行 EP**（MoE） | 每个 MoE 层两次 AllToAll（dispatch、combine） | 随 token 数、专家数、路由是否均衡而变 | 难重叠，由最慢的 rank 决定 |
| **推理 TP**（如 vLLM） | 每层 2 次 AllReduce（前向） | 随 batch 内 token 数增长 | 在关键路径上 |
| **PD 分离的 KV 传输** | P2P（NIXL 等），**不是集合通信** | KV Cache 大小 | 异步搬运 |

> 来源：ZeRO 的 2Ψ / 3Ψ 来自 [ZeRO 论文](https://arxiv.org/abs/1910.02054) §7；TP 的“前向 2 次、反向 2 次”来自 [Megatron-LM 论文](https://arxiv.org/abs/1909.08053)；SP 的拆分来自 [Korthikanti 等 2022](https://arxiv.org/abs/2205.05198)。**[文档]**

读这张表有两个结论：

- **越靠近关键路径的通信，越要放在带宽高的链路上。** TP 每层都要同步，所以几乎总是放在一台机器的 NVLink 里；DDP 的梯度 AllReduce 能和反向重叠，所以能容忍跨机。
- **同一份梯度，通信量由“怎么切”决定，不由“用哪个库”决定。** ZeRO-3 比 DDP 多 50% 的通信，是它省显存的代价，换成别的通信库也一样。

各章回答的问题：

| 章节 | 回答的问题 |
| :--- | :--- |
| 一、八个原语 | 每个操作把数据怎么搬，谁发谁收，哪些可以互相拆解 |
| 二、代价模型 | 搬一次要多久；busbw 怎么读；实测曲线长什么样 |
| 三、Ring All-Reduce | 为什么说它“带宽最优”，逐步怎么走，代价是什么 |
| 四、Tree 与 NCCL 的算法选择 | Ring 的短板在哪，NCCL 怎样选算法和协议 |
| 五、实战：nccl-tests 与日志 | 怎样验证自己的环境，日志里哪些行值得看 |

---

## 一、八个原语

> **本章要点：** 集合通信是“一组进程（rank）同时调用同一个操作”。八个原语按“谁发、谁收、要不要求和”分类；其中 AllReduce = ReduceScatter + AllGather，后面所有算法的讨论都围绕这个等式展开。

### 1. 几个基本概念

- **rank**：参与通信的一个进程，从 0 编号；**world size**（记作 $N$）是 rank 的总数。一个 GPU 训练进程通常就是一个 rank。
- **通信组**（process group / communicator）：一组 rank。集合通信只在组内发生，同一台机器可以同时有多个组（比如 TP 组和 DP 组）。
- **所有 rank 必须以相同的顺序调用同一个集合操作**，否则会死锁（hang）。这是分布式训练最常见的卡死原因之一：某个 rank 因为条件分支少调用了一次，其余 rank 就一直等它。
- **数据量记号：** 用 $S$ 表示“完整向量”的大小。AllReduce 里每个 rank 的输入输出都是 $S$；AllGather 与 ReduceScatter 里的 $S$ 指**整个数组**（AllGather 的输出、ReduceScatter 的输入），每个 rank 只持有其中的 $S/N$。

### 2. 八个原语的输入与输出

图 1 画出了 $N = 4$ 个 rank 上每个原语在操作前后的数据变化，下表给出每个原语的输入输出大小。

<figure><img src="../../media/communication/collective-communication/6de283da39f87adbc649.svg" alt="集合通信的 8 个原语：4 个 rank 上的数据在操作前后的变化" loading="lazy"><figcaption>集合通信的 8 个原语：4 个 rank 上的数据在操作前后的变化</figcaption></figure>

*图 1　N = 4 个 rank 上的数据在操作前后的变化。每行是一个 rank 的缓冲区；字母表示数据来自哪个 rank，数字是块编号，Σ 表示求和后的结果；虚线框表示该位置没有有效数据。*

| 原语 | 做什么 | 每个 rank：输入 → 输出 | 典型用途 |
| :--- | :--- | :--- | :--- |
| **Broadcast** | root 的数据复制给所有 rank | root：$S$ → $S$；其余：（空）→ $S$ | DDP 启动时广播参数；每步前向前广播 buffers |
| **Reduce** | 所有 rank 的数据求和，结果只给 root | $S$ → root 得 $S$ | 把指标汇总到 rank 0 |
| **Scatter** | root 的数据切成 $N$ 块，每个 rank 拿一块 | root：$S$ → $S/N$ | 从 rank 0 分发一批数据 |
| **Gather** | 各 rank 的数据拼接到 root | $S/N$ → root 得 $S$ | 把各卡的预测结果收集到 rank 0 |
| **AllGather** | 各 rank 的数据拼接，所有 rank 都拿到完整结果 | $S/N$ → $S$ | FSDP / ZeRO-3 取回被切开的参数 |
| **ReduceScatter** | 先逐块求和，再把第 $j$ 块的和交给 rank $j$ | $S$ → $S/N$ | FSDP / ZeRO 的梯度；TP + SP |
| **AllReduce** | 求和，结果给所有 rank | $S$ → $S$ | DDP 的梯度同步；TP 每层的激活 |
| **AllToAll** | rank $i$ 的第 $j$ 块发给 rank $j$（相当于转置） | $S$ → $S$ | MoE 专家并行的 dispatch / combine |

归约算子除了求和（sum），还有 avg、max、min、prod 等。NCCL 从 2.10 起支持 `avg`，PyTorch 里对应 `ReduceOp.AVG`，只有 NCCL 后端可用；DDP 自己并不依赖它：默认的做法是先把梯度除以 $N$，再做一次 SUM 的 All-Reduce（先除后加，是为了避免 fp16 求和溢出）。**[文档：PyTorch 源码与文档]**

### 3. 几个值得记住的关系

- **AllReduce = ReduceScatter + AllGather。** 先把求和结果按块分给各个 rank（每个 rank 持有一块完整的和），再让大家互相交换这些块。Ring All-Reduce 的两个阶段正是这两步，见第三章。
- **ReduceScatter 与 AllGather 互为对偶。** 数据流向正好相反：FSDP / ZeRO-3 在前向里用 AllGather 把参数拼回来，在反向里用 ReduceScatter 把梯度切开送回去。
- **大消息的 Broadcast 也可以写成 Scatter + AllGather**，MPI 里就是这么做的（Thakur 等，2005）。**[文档]**
- **AllToAll 是例外：** 它不做求和，只做转置。MoE 里每对 rank 之间要交换多少 token 由路由决定，通常不均匀（各对 rank 的数据量不同，对应 `all_to_all_single` 的 split sizes），最慢的那一对决定整体耗时。
- **P2P**（`send` / `recv`，NCCL 2.7 起支持）不属于集合通信：只有一对 rank 参与。流水线并行相邻 stage 之间传激活、PD 分离里传 KV Cache（NIXL），都是 P2P。

### 4. 在 PyTorch 里对应什么，哪个后端支持

对应的接口：`dist.broadcast`、`dist.reduce`、`dist.scatter`、`dist.gather`、`dist.all_gather`（以及 `all_gather_into_tensor`）、`dist.reduce_scatter`（以及 `reduce_scatter_tensor`）、`dist.all_reduce`、`dist.all_to_all`（以及 `all_to_all_single`）、`dist.send` / `dist.recv`。

**后端支持的原语并不一样**（PyTorch 2.2 文档，“Backends that come with PyTorch”一表）：**[文档]**

| 原语 | Gloo（CPU） | Gloo（GPU） | NCCL（GPU） |
| :--- | :---: | :---: | :---: |
| send / recv | ✓ | ✘ | ✓ |
| broadcast、all_reduce | ✓ | ✓ | ✓ |
| reduce、all_gather、gather、scatter、barrier | ✓ | ✘ | ✓ |
| reduce_scatter | ✘ | ✘ | ✓ |
| all_to_all | ✘ | ✘ | ✓ |

上表是 PyTorch 2.2 文档的原样转录，实际情况比表细一点：我们在 torch 2.2.2（本机 CPU、Gloo、2 个进程）上试过，`all_to_all_single`、`reduce_scatter_tensor`、`all_gather_into_tensor` 可以运行，列表形式的 `all_to_all` 和 `reduce_scatter` 会报错，`ReduceOp.AVG` 也不支持。**[实测，非项目环境]** 所以某个原语能不能用，要以所用版本上的实际行为为准。

两个直接的后果：一是 Gloo 的 GPU 张量支持很受限（按文档只有 broadcast 和 all_reduce），GPU 训练基本只用 NCCL；二是 NCCL 只能在 GPU 上用，CPU 训练通常用 Gloo（MPI 也是 CPU 后端，但要另外安装和配置）。

---

## 二、代价模型：搬一次要多久，busbw 怎么读

> **本章要点：** 通信时间 = 固定延迟 + 数据量 ÷ 带宽。小消息被延迟决定，时间几乎不随大小变化；大消息被带宽决定，时间随大小线性增长。nccl-tests 的 busbw 把不同原语、不同卡数的结果折算成“每张卡的链路上每秒大约搬了多少字节”（按 Ring 算法折算），所以能和硬件峰值直接比。

### 1. α–β 模型

一条链路上传 $n$ 字节的时间可以写成

$$T = \alpha + \frac{n}{\beta}$$

$\alpha$ 是每次通信的固定开销（启动、同步、kernel 发射、网络往返），$\beta$ 是链路带宽。把它代入 Ring All-Reduce（算法见第三章）：共 $2(N-1)$ 步，每步每张卡传 $S/N$ 字节，所以

$$T_{\text{ring}} \approx \underbrace{2(N-1)\,\alpha}_{\text{延迟项}} + \underbrace{\frac{2(N-1)}{N}\cdot\frac{S}{B}}_{\text{带宽项}}$$

其中 $B$ 是每张卡单方向的链路带宽。这个式子忽略了“求和本身的计算时间”（GPU 上的加法远快于链路，可以忽略）和多条链路互相争抢的情况。它给出两个区间：

- **延迟受限（$S$ 很小）：** 时间被 $2(N-1)\alpha$ 主导，几乎是个常数，再减少数据量也没用。
- **带宽受限（$S$ 很大）：** 时间被带宽项主导，随 $S$ 线性增长，这时才值得谈“带宽利用率”。

两个区间的交界叫“半带宽点”：busbw 达到平台值一半时的消息大小。小消息很多的场景（比如 DDP 分桶太碎）会长时间停在延迟受限区。

### 2. algbw 与 busbw

nccl-tests 报告两个带宽：

- **algbw**（算法带宽）$= S / t$。简单，但换一个原语或换一个卡数就没法比。
- **busbw**（总线带宽）$=$ algbw × 修正系数。它的目的是反映“卡间链路实际跑到了多快”，因此**和卡数无关，可以直接和硬件峰值比较**。

| 原语 | 修正系数 |
| :--- | :--- |
| AllReduce | $2(n-1)/n$ |
| ReduceScatter、AllGather、AllToAll | $(n-1)/n$ |
| Broadcast、Reduce | 1 |

> 来源：nccl-tests 的 PERFORMANCE.md。**[文档]** AllReduce 的系数就是第三章推出的“每张卡发送 $2(n-1)/n \cdot S$ 字节”：busbw 等于每张卡实际发送的字节数除以耗时。
>
> 注意这个“busbw 等于链路速率”的解读，是按 Ring 算法推出来的。换成 Tree，每条链路上传的数据量不同（双二叉树里，一条跨机链路大约只传 $S$ 左右），busbw 就不能再直接当链路速率读，只能当作“和别的配置比较的统一口径”。**[推断]**

### 3. 项目实测：机内 4 卡与跨机 4+4

图 2 是本项目在两台 4×V100 机器上测的 `all_reduce`（自写的 torch.distributed 微基准，busbw 口径同 nccl-tests，每点 3 次中位数）。机内用训练机 A 的 4 张卡，走 NVLink；跨机用训练机 A、B 各 4 张卡，两台机器之间只有 TCP。

<figure><img src="../../media/communication/collective-communication/9892a09d3bcec13b0ac3.svg" alt="NCCL all-reduce 实测：机内 4 卡与跨机 4+4，时间与 busbw 随消息大小的变化" loading="lazy"><figcaption>NCCL all-reduce 实测：机内 4 卡与跨机 4+4，时间与 busbw 随消息大小的变化</figcaption></figure>

*图 2　左：完成一次 all-reduce 的时间；右：busbw。横轴是每个 rank 的消息大小，纵轴都是对数坐标。浅蓝色带是 TFT 自己的两个梯度桶（1.05 MB、2.75 MB），虚线是 M124 合成负载的整块梯度（495 MB）。数据来自上述微基准。*

几个关键数据点（时间与 busbw 都取自图 2 的数据）**[实测]**：

| 消息大小 | 机内 4 卡：时间 / busbw | 跨机 4+4：时间 / busbw | 说明 |
| :--- | :--- | :--- | :--- |
| 4 B | 40 µs / ≈ 0 | 115 µs / ≈ 0 | 纯延迟：跨机是机内的约 2.9 倍 |
| 64 KiB | 41 µs / 2.4 GB/s | 493 µs / 0.23 GB/s | 机内仍然是平的，跨机已在增长 |
| 1.05 MB | 64 µs / 24.5 GB/s | 1.65 ms / 1.11 GB/s | TFT 的第 1 个梯度桶 |
| 2.75 MB | 97 µs / 42.5 GB/s | 4.25 ms / 1.13 GB/s | TFT 的第 2 个梯度桶 |
| 64 MiB | 0.90 ms / 111.5 GB/s | 60.5 ms / 1.94 GB/s | 接近平台 |
| 495 MB（M124 整块梯度） | 6.12 ms / 121.4 GB/s | 437 ms / 1.98 GB/s | 跨机的时间约是机内的 71 倍，busbw 差约 60 倍 |
| 1 GiB | 13.1 ms / 122.7 GB/s | 948 ms / 1.98 GB/s | 平台 |

> **一个 busbw 的算例（[推算]）：** 机内 4 卡、495,006,720 B、6,117.4 µs。algbw $= 495{,}006{,}720 / 6{,}117.4\,\mu\text{s} = 80.9$ GB/s；busbw $= 80.9 \times 2 \times 3 / 4 = 121.4$ GB/s，与表中一致。跨机 8 个 rank：436,984.8 µs，algbw $= 1.133$ GB/s，busbw $= 1.133 \times 2 \times 7 / 8 = 1.98$ GB/s。
>
> 把 busbw 和硬件比：V100 的 NVLink 单卡单向峰值是 150 GB/s（6 条 × 25 GB/s），121.4 是它的 81%；NCCL 的拓扑日志里也有个“120 GB/s”（每条环 20 GB/s × 6 条环），但它是 NCCL 为 V100 NVLink 内置的常数算出来的预期值，不是测量，所以不能当作对实测的独立印证（见第三章 §6）。

**从这些数据读出的几件事：**

1. **小消息两条曲线都是平的，但平的范围差很多。** 机内到 256 KiB 都在 40 µs 上下；跨机只有约 64 B 以内是平的（115–121 µs），再大就开始增长。跨机的 $\alpha$ 大，而且带宽小，延迟受限区更短。
2. **半带宽点差约 7 倍。** 由中位数插值，跨机在约 0.6 MiB 处 busbw 就超过平台值（1.98）的一半；机内要到约 4.4 MiB（4 MiB 时 59 GB/s，平台的一半是 61）。**[推算]**
3. **用“固定延迟 + 平台带宽”估算，平台区很准，膝盖区会低估。** 用 $T \approx T_0 + S/\text{algbw}_{\text{平台}}$（$T_0$ 取 4 B 的耗时，平台 algbw 由 1 GiB 的数据算出）估算：495 MB 处与实测只差 0.4%（机内）和 0.1%（跨机），64 MiB 处差 5% 和 2%；但在 1–3 MB 处，机内低估 18%–24%，跨机低估 37%–40%（如跨机 1.05 MB：估算 1.04 ms，实测 1.65 ms），因为这个区间 busbw 还没到平台。**[推算]**
4. **TFT 自己的梯度（3.8 MB，两个桶）恰好落在跨机曲线的膝盖上。** 两个桶跨机共 $1.65 + 4.25 = 5.9$ ms，机内只要 $0.064 + 0.097 \approx 0.16$ ms，约 37 倍；用“固定延迟 + 平台带宽”逐桶估算只能得到约 3.6 ms，低估约 40%。相比之下，495 MB 的梯度跨机要 437 ms，机内只要 6.1 ms，约 71 倍。**[实测 + 推算]**
5. **跨机曲线在 2.7 MB → 4 MiB 之间有一个台阶**（busbw 从 1.13 升到 1.83 GB/s），原因没有单独查证。这提醒我们：别拿一个点的 busbw 推断另一个大小。

---

## 三、Ring All-Reduce：带宽最优的接力

> **本章要点：** 把每张卡的数据切成 $N$ 块，沿一个环接力两轮——第一轮边传边累加，第二轮边传边覆盖——每张卡发送的总量是 $2(N-1)/N \cdot K$，与卡数几乎无关；代价是步数 $2(N-1)$ 随卡数线性增长。

### 1. 为什么需要它

最朴素的 AllReduce 有两种做法：让所有 rank 把数据发给 root、求和后再发回去（“参数服务器”模式）；或者每个 rank 把完整数据发给其他所有 rank。第一种里，root 的网卡要收 $(N-1)K$、发 $(N-1)K$，$N = 64$ 时是 $63K$，**中心节点的带宽随卡数线性恶化**；第二种每个 rank 要发 $(N-1)K$。

Ring All-Reduce 把负载摊平：每张卡只和环上的两个邻居通信，发送总量约 $2K$，与 $N$ 无关。

### 2. 准备：成环与切块

设有 $N = 4$ 张 GPU，逻辑上连成单向闭环 $0 \to 1 \to 2 \to 3 \to 0$。每张卡持有一份总大小为 $K$ 的向量，算法先把它切成 $N = 4$ 块（chunk 0 至 chunk 3），每块 $K/N$。整个算法分两个阶段，各 $N-1 = 3$ 步，共 $2(N-1) = 6$ 步。

### 3. 逐步走一遍

图 3 用 4 张卡、4 个数据块把 6 步走了一遍。

<figure><img src="../../media/communication/collective-communication/9b3cc42cd1a04c908108.svg" alt="Ring All-Reduce：4 张卡、4 个数据块的逐步状态" loading="lazy"><figcaption>Ring All-Reduce：4 张卡、4 个数据块的逐步状态</figcaption></figure>

*图 3　格子里的字母表示这一块目前累加了哪几张卡的数据（a 是 GPU 0，b 是 GPU 1……），粗边框是这一步刚写入的块，金色是已经集齐 4 张卡的完整总和。上行是 Scatter-Reduce 的 3 步，下行是 All-Gather 的 3 步。*

**阶段 1：Scatter-Reduce（接收后累加）。** 目标：经过 $N-1$ 步，让每张卡各自拥有**某一块**的完整总和。第 $s$ 步（从 0 起），GPU $i$ 把 chunk $(i - s) \bmod N$ 发给 GPU $i+1$，对方把它**加到**自己的同号块上。注意每步发出去的是“上一步刚刚累加过的块”，所以块在环上走一圈的过程中，把沿途每张卡的数据都吸收了进来。

**阶段 2：All-Gather（接收后覆盖）。** 目标：再用 $N-1$ 步，把每张卡手里那一块完整总和扩散给所有卡。路径与阶段 1 相同，但**不再做加法，收到的块直接覆盖本地对应的块**。第 $t$ 步（从 0 起），GPU $i$ 把 chunk $(i + 1 - t) \bmod N$ 发给 GPU $i+1$。

$N = 4$ 时，每一步各 GPU 发出的块如下（这就是图 3 里每张表下面“发送”一行的来源）：

| 阶段 / 步 | GPU 0 发 | GPU 1 发 | GPU 2 发 | GPU 3 发 | 这一步之后 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Scatter-Reduce 第 1 步（$s=0$） | c0 | c1 | c2 | c3 | 每块累加了 2 张卡 |
| Scatter-Reduce 第 2 步（$s=1$） | c3 | c0 | c1 | c2 | 每块累加了 3 张卡 |
| Scatter-Reduce 第 3 步（$s=2$） | c2 | c3 | c0 | c1 | GPU $i$ 拥有完整的 c$(i+1)$ mod 4 |
| All-Gather 第 1 步（$t=0$） | c1 | c2 | c3 | c0 | 每卡有 2 块完整 |
| All-Gather 第 2 步（$t=1$） | c0 | c1 | c2 | c3 | 每卡有 3 块完整 |
| All-Gather 第 3 步（$t=2$） | c3 | c0 | c1 | c2 | 每卡有全部 4 块完整 |

Scatter-Reduce 结束时：GPU 0 拥有完整的 chunk 1，GPU 1 拥有 chunk 2，GPU 2 拥有 chunk 3，GPU 3 拥有 chunk 0（即 GPU $i$ 拥有 chunk $(i+1) \bmod N$）。DDP 里最后再把总和除以 $N$ 得到平均梯度。

### 4. 自己跑一遍

下面这段代码就是画图 3 用的模拟（去掉了画图部分），用集合记录“每一块累加了哪些卡的数据”，并在关键位置用 `assert` 检查上面的结论。可以直接运行：

```python
N = 4
# state[i][k] = 集合：GPU i 的第 k 块目前累加了哪几张卡的数据
state = [[{i} for _ in range(N)] for i in range(N)]

# 阶段 1：Scatter-Reduce，N-1 步，接收后累加
for s in range(N - 1):
    sends = [(i, (i - s) % N) for i in range(N)]        # GPU i 把第 (i-s)%N 块发给下一张卡
    snap = [row[:] for row in state]                      # 同一步里所有发送同时发生，用快照
    for i, k in sends:
        state[(i + 1) % N][k] = state[(i + 1) % N][k] | snap[i][k]
for i in range(N):
    assert state[i][(i + 1) % N] == set(range(N))        # GPU i 拥有完整的第 (i+1)%N 块

# 阶段 2：All-Gather，N-1 步，接收后覆盖
for t in range(N - 1):
    sends = [(i, (i + 1 - t) % N) for i in range(N)]
    snap = [row[:] for row in state]
    for i, k in sends:
        assert snap[i][k] == set(range(N))                # 只发送已经完整的块
        state[(i + 1) % N][k] = snap[i][k]
assert all(state[i][k] == set(range(N)) for i in range(N) for k in range(N))
print("OK：每张卡的每一块都是 4 张卡的总和")
```

### 5. 代价：为什么说“带宽最优”

设向量总大小 $K$，卡数 $N$：

1. **步数** $2(N-1)$。
2. **单卡总发送量**（接收量相同）：每步发 $K/N$，共 $2(N-1)$ 步，

$$\text{DataSent}_{\text{per GPU}} = 2(N-1)\cdot\frac{K}{N} = 2\cdot\frac{N-1}{N}\,K$$

3. **带宽最优：** $N$ 从 8 增大到 64、1024 时，系数 $(N-1)/N$ 趋近 1，**单卡通信量收敛于 $2K$**，不随卡数恶化。“带宽最优”的意思是发送总量已经达到下界，不可能再少（证明见 Patarasuk & Yuan 2009；Ring 的通俗讲解见 [Gibiansky 的博客](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)）。**[文档]**
4. **全双工：** 每一步里每张卡都在**同时**向下游发送、从上游接收，把链路的双向带宽都用上了。
5. **最慢的一跳决定速度。** Ring 的每一步要等环上最慢的那条链路传完，所以 NCCL 会尽量把环排成每一跳都走最快的链路：机内走 NVLink，跨机时先在机内串成链，再经网卡连到下一台机器。环里只要有一跳是 TCP，整个环就被 TCP 限速。本项目跨机 busbw 默认只有 1.98 GB/s，与 Python socket 测得的单条连接（约 1.1 GB/s）、多条连接（约 2.3 GB/s）是同一个量级；但调 socket 参数后能到 3.16 GB/s，所以 1.98 并不是网络的上限。**[推断]**

代价是延迟项：步数 $2(N-1)$ 随卡数线性增长。小消息或卡数很多时这一项成了主要矛盾，见下一章。

### 6. 本项目里看到的 Ring

在机内 4 卡的 `NCCL_DEBUG=INFO` 日志里能直接看到这个环（IP 已隐去；这些行属于 GRAPH 子系统，本项目的日志同时设了 `NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,ENV`）**[实测]**：

```text
NCCL INFO Ring 00 : 2 -> 3 -> 0           # rank 3 打印：上游是 2，下游是 0
NCCL INFO Channel 00/12 :    0   1   2   3
NCCL INFO Channel 00/0 : 3[3] -> 0[0] via P2P/CUMEM
NCCL INFO Pattern 4, crossNic 0, nChannels 6, bw 20.000000/20.000000, type NVL/PIX, sameChannels 0
```

`Pattern … nChannels 6` 是拓扑搜索的结果：找到 6 条不同的环，每条按内置的常数 20 GB/s 估计（`bw 20`，不是测量值）。NCCL 再把它们复制一份，所以实际有 12 个并行的集合通信通道（`Channel 00/12`，通道 06–11 重复 00–05 的路径）；数据被切开分给这些通道，合起来才跑满 NVLink 的带宽。用 `nsys` 或 profiler 看 kernel 名，TFT 的 3.8 MB 梯度桶用的是 `AllReduce_Sum_f32_RING_LL`，即 Ring 算法 + LL 协议。**[实测]**

---

## 四、Tree 与 NCCL 的算法选择

> **本章要点：** Ring 的延迟随卡数线性增长；Tree（NCCL 2.4 起的 double binary tree）延迟对数增长，同时保持全带宽。NCCL 会按“消息大小 × 拓扑”自动选算法和协议，一般不用手动干预，调试时可以用环境变量强制，对比验证。

### 1. Ring 的短板与 Tree

Ring 的延迟项是 $2(N-1)\alpha$，卡数到数百、数千，或者消息很小时，一圈圈接力的启动延迟成了主要瓶颈。**Tree** 把这一项降到 $O(\log N)$：数据沿树向上归约到根，再沿树向下广播。

单棵二叉树有个问题：负载不均。叶子节点在归约阶段只发不收、在广播阶段只收不发，链路的另一个方向闲着，带宽用不满。NCCL 2.4 引入的 **double binary tree** 的做法是：构造两棵树，让一棵树的叶子节点在另一棵树里充当内部节点（没有 rank 同时是两棵树的内部节点），每个 rank 的收发负担就均衡了；数据分成两半，各走一棵树。NVIDIA 的测试里，这样既保持了全带宽，又在 Summit 上 24k 张 GPU 时把延迟最多降到原来的 1/180。NCCL 也会在 Ring 的带宽更好时回退到 Ring。（来源：NVIDIA 技术博客 [Massively Scale Your Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)。**[文档]**）

| | Ring | Tree（double binary tree） |
| :--- | :--- | :--- |
| 延迟项 | $O(N)$：$2(N-1)\alpha$ | $O(\log N)$ |
| 带宽项 | 带宽最优 | 全带宽（每个 rank 的收发均衡） |
| 适合 | 卡数不多、消息大 | 卡数多、消息小或中等；跨机时的大消息也可能更优（见下） |

### 2. 协议：LL、LL128、Simple

除了“走哪个拓扑”（算法），NCCL 还要选“怎么传”（协议）。三种协议在延迟和带宽之间取舍 **[文档：NCCL 源码注释与 [Hu 等 2025，Demystifying NCCL（arXiv 2507.04786）](https://arxiv.org/abs/2507.04786)；本项目未单独验证，只在日志里看到 RING_LL]**：

| 协议 | 做法 | 有效带宽 | 延迟 | 适合 |
| :--- | :--- | :--- | :--- | :--- |
| **LL**（Low Latency） | 每 8 字节里 4 字节数据 + 4 字节标志，接收方轮询标志，不需要内存栅栏 | 峰值的约 25%–50% | 最低 | 小消息 |
| **LL128** | 每 128 字节里 120 字节数据 + 8 字节标志，依赖 NVLink 这类能保证 128 字节写入顺序的硬件 | 约 94%（120/128） | 低 | 中等消息，机内 NVLink |
| **Simple** | 数据与标志分开，用内存栅栏保证顺序 | 接近 100% | 较高 | 大消息 |

NCCL 内部有一套调优模型，按（原语、消息大小、卡数、拓扑）预测每种“算法 × 协议”的耗时，选最小的。所以同一个 `all_reduce`，小消息可能走 Ring + LL，大消息走 Ring + Simple 或 Tree + Simple。想看实际选了什么，最直接的办法是看 profiler 里的 kernel 名（`ncclDevKernel_AllReduce_Sum_f32_RING_LL` 里就写着原语、归约算子、数据类型、算法、协议）。

### 3. 手动干预：`NCCL_ALGO`、`NCCL_PROTO`

用 `NCCL_ALGO=Ring`、`NCCL_ALGO=Tree`、`NCCL_PROTO=Simple` 之类的环境变量可以**强制**选择。生产里一般不设，只在对比实验里用。本项目在跨机 4+4 上做过一次对比（495 MB，socket 参数固定为 1 线程 × 8 连接，3 次）**[实测]**：

| 设置 | busbw（GB/s） |
| :--- | :--- |
| 强制 Ring | 1.64–1.99（中位约 1.8） |
| 强制 Tree | 2.56–3.18（中位约 2.9），比 Ring 高约 62% |
| 不强制（自动选择） | 3.05（同一组 socket 参数） |

强制 Tree 与自动选择相当、强制 Ring 明显更差，所以 NCCL 在跨机大消息上默认大概已经选了 Tree。**[推断：没有看 NCCL 的算法选择日志，依据只是这三组数的关系]** 另外要注意，Tree 下 busbw 不能直接当链路速率读（见第二章 §2 的说明）：所以“Tree 比 Ring 高 62%”说的是同一口径下的比较，不等于链路真的多跑了 62%。 这也是个提醒：**不要想当然地认为 Ring 永远最好**，在带宽低、单条连接吃不满的跨机 TCP 环境里，Tree 可能更好。

---

## 五、实战：用 nccl-tests 和 NCCL 日志验证环境

> **本章要点：** 拿到一套新机器，先跑 nccl-tests 看 busbw 平台值和硬件峰值差多少，再开 `NCCL_DEBUG=INFO` 确认走的是预期的传输；数字不对时，先看有没有别的任务在抢资源，再看传输选错没有。

### 1. nccl-tests 怎么跑、怎么读

```bash
# 单机 4 卡：消息从 8 B 起每次翻 4 倍（`-e 1G -f 4` 的序列实际止于 512 MiB）；20 次热身，100 次计时，校验结果正确性
all_reduce_perf -b 8 -e 1G -f 4 -g 4 -w 20 -n 100 -c 1
```

输出里每行对应一个消息大小，主要几列：`size`（字节）、`time`（µs）、`algbw`、`busbw`，以及 `#wrong`（结果校验，应为 0）；每个大小会给出 out-of-place 和 in-place 两组数。读法：

- **先看 busbw 的平台值**，和硬件峰值比（本项目机内：自写 torch 脚本在训练机 A 上读到 121–123 GB/s，对 150 GB/s 的峰值约 81%；nccl-tests 在训练机 B 上 512 MiB 处读到 130 GB/s，约 87%。两个工具的数字不能混用）。差得多就要查传输、拓扑和 NCCL 版本。
- **小消息看 `time`，不要看 busbw。** 小消息的 busbw 本来就趋近于 0（见图 2 左端），它反映的是延迟，不是带宽。
- **热身要够**（`-w`）：第一次调用要建连、分配缓冲，会让前几次偏慢。
- **不要在别人的任务运行时测。** 本项目的一次 TCP 延迟测量，是在训练机 A 上另一个自己的训练任务（负载约 20）运行时做的，任务结束后重测，结果没有明显差别；但这个干扰本身是需要先排除的。

### 2. 日志里哪些行值得看

`NCCL_DEBUG=INFO` 的输出很长，下面是真正有用的几类，全部取自本项目的真实日志（IP 已隐去）**[实测]**。其中 `Pattern`、`Ring`、`GPU Direct RDMA` 这几类行属于 GRAPH、NET 子系统，只开 `NCCL_DEBUG=INFO` 时默认不一定会打印（以所用版本的文档为准）；本项目的日志同时设了 `NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET,ENV`，跨机一列的 Pattern 与 Ring 行来自跨机测试日志：

| 想确认什么 | 看哪一行 | 机内 4 卡（NVLink） | 跨机（只有 TCP） |
| :--- | :--- | :--- | :--- |
| NCCL 版本 | `NCCL version …` | `NCCL version 2.19.3+cuda12.3` | 同左 |
| 用了哪个网络 | `Using network …` | `Using network Socket`（机内不走网络，这行只表示网络插件） | `NET/IB : No device found.`，然后 `NET/Socket : Using [0]eth0:<ip>`，`Using network Socket` |
| GPU 间传输 | `… via …` | `Channel 00/0 : 3[3] -> 0[0] via P2P/CUMEM` | `Channel 00/0 : 0[0] -> 1[0] [receive] via NET/Socket/0` |
| 通道数与带宽估计 | `Pattern …` | `nChannels 6, bw 20.0/20.0, type NVL/PIX` | `nChannels 1`，每通道带宽 1.2–2.4 GB/s |
| 环与树 | `Ring 00 : …`、`Trees […]`、`Connected all rings` | 有 | 有 |
| 硬件特性 | `NVLS …` | `NVLS multicast support is not available on dev 0`（V100 不支持） | — |
| 是否用了 GPUDirect RDMA | `GPU Direct RDMA …` | — | `NET/Socket : GPU Direct RDMA Disabled for HCA 0 'eth0'` |

几条判读规则：

- 看到 `via P2P/CUMEM`（或 `P2P/IPC`）说明 GPU 之间直连；看到 `via SHM` 说明退回了主机共享内存，通常慢很多；看到 `via NET/IB` 是 InfiniBand / RoCE，`via NET/Socket` 是 TCP。
- 日志里 `NET/IB : No device found` 不是错误，只是说明没有 IB 网卡，随后回退到 Socket。
- **别依赖 `Via NVLink`、`Via P2P/PCIe` 这类关键词。** 本项目 NCCL 2.19.3 的日志里没有这种写法，实际看到的是 `via P2P/CUMEM`；NVLink 与 PCIe 的区别要从 `Pattern … type NVL/PIX` 的 `type` 字段，或者 `nvidia-smi topo -m` 的矩阵里看。

### 3. 用 `nvidia-smi topo -m` 看拓扑

本项目两台机器的结果是：4 张 GPU 两两之间都是 `NV2`（2 条 NVLink 绑在一起），GPU 0、1 属 NUMA 0，GPU 2、3 属 NUMA 1。矩阵里常见的几种连接：

| 标记 | 含义 |
| :--- | :--- |
| `NV#` | 经过 # 条绑定的 NVLink（最快） |
| `PIX` | 最多经过一个 PCIe 桥 |
| `PXB` | 经过多个 PCIe 桥，但不经过 CPU 的 host bridge |
| `PHB` | 经过 PCIe host bridge（通常在 CPU 上） |
| `NODE` | 经过同一个 NUMA 节点内的多个 host bridge |
| `SYS` | 还要经过 NUMA 节点之间的 SMP 互联（如 QPI / UPI），最慢 |

> 数据来源说明：这篇笔记里的 NCCL 数字和日志，都来自项目之前保留的原始结果和日志（其中数字来自自写的 torch 微基准，nccl-tests 的命令与读法见本章 §1）。写笔记时没有重新跑 GPU 测试：训练机上有别人的任务在跑，不应该去抢卡。

---

## 附录 A：缩写与术语速查

| 缩写 / 术语 | 全称与含义 |
| :--- | :--- |
| rank | 通信组里的一个进程，从 0 编号；训练中通常对应一个 GPU |
| world size（$N$） | 通信组里 rank 的总数 |
| collective | 集合通信：一组 rank 同时调用同一个操作 |
| P2P | Point-to-Point，点对点通信（一对 rank） |
| AllReduce / AllGather / ReduceScatter / AllToAll | 全归约 / 全收集 / 归约散射 / 全交换，见第一章 |
| $\alpha$、$\beta$ | α–β 模型里的固定延迟与链路带宽 |
| $K$、$S$ | 数据量。$K$ 常指每卡的梯度总量，$S$ 指完整向量的大小 |
| algbw / busbw | 算法带宽 $S/t$ / 总线带宽（algbw 乘修正系数），见第二章 |
| 半带宽点 | busbw 达到平台值一半时的消息大小 |
| Ring / Tree / double binary tree | 环形 / 树形 / 双二叉树 All-Reduce 算法 |
| channel（通道） | NCCL 并行使用的一条独立的环或树，通常对应一个 CUDA block |
| LL / LL128 / Simple | NCCL 的三种传输协议，见第四章 |
| NVLS | NVLink SHARP：Hopper 及之后配合 NVSwitch 的网内归约；V100 不支持 |
| NCCL | NVIDIA Collective Communications Library |
| Gloo | Meta 开源的集合通信库，PyTorch 的 CPU 后端 |
| nccl-tests | NVIDIA 的 NCCL 性能与正确性测试工具 |
| ZeRO / FSDP | Zero Redundancy Optimizer / Fully Sharded Data Parallel，切分优化器状态、梯度、参数的数据并行 |
| TP / SP / PP / EP | 张量并行 / 序列并行 / 流水线并行 / 专家并行 |
| MoE | Mixture of Experts，混合专家模型 |
| DP / DDP | 数据并行 / 分布式数据并行（DistributedDataParallel） |
| NVSwitch | 把多张 GPU 的 NVLink 连成全互联的交换芯片 |
| PCIe | Peripheral Component Interconnect Express，通用外设总线 |
| NUMA | Non-Uniform Memory Access，非一致内存访问；多路 CPU 服务器里每颗 CPU 带自己的内存 |
| SHM | Shared Memory，共享内存；NCCL 在 P2P 不可用时的一种传输 |
| RDMA / IB / RoCE | 远程直接内存访问 / InfiniBand / RDMA over Converged Ethernet，见 [AI 集群通信全景](../ai-cluster-communication/) |
| HCA / GPUDirect RDMA | Host Channel Adapter（IB 网卡）/ 网卡通过 PCIe 直接读写 GPU 显存的技术 |
| busId、cudaDev、nvmlDev | NCCL 日志里的 PCIe 总线号、CUDA 设备号、NVML 设备号 |

---

## 参考与延伸阅读

- **nccl-tests 的性能说明：** [PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)（algbw、busbw 与各原语的修正系数）。
- **NCCL 文档：** [环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)（`NCCL_DEBUG`、`NCCL_ALGO`、`NCCL_PROTO`、`NCCL_SOCKET_*` 等）、[集合操作的用法](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)。
- **Ring All-Reduce 的讲解：** Andrew Gibiansky，[Bringing HPC Techniques to Deep Learning](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)。
- **Double binary tree：** NVIDIA 技术博客，[Massively Scale Your Deep Learning Training with NCCL 2.4](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)。
- **带宽最优的 AllReduce 与集合通信的代价分析：** P. Patarasuk, X. Yuan, *Bandwidth optimal all-reduce algorithms for clusters of workstations*, JPDC 2009；R. Thakur, R. Rabenseifner, W. Gropp, *Optimization of Collective Communication Operations in MPICH*, 2005。
- **NCCL 协议与算法的机制分析：** Hu 等，[Demystifying NCCL: An In-depth Analysis of GPU Communication Protocols and Algorithms](https://arxiv.org/abs/2507.04786)，2025。
- **并行方式与通信量：** [ZeRO（arXiv 1910.02054）](https://arxiv.org/abs/1910.02054)、[Megatron-LM（arXiv 1909.08053）](https://arxiv.org/abs/1909.08053)、[Reducing Activation Recomputation in Large Transformer Models（arXiv 2205.05198）](https://arxiv.org/abs/2205.05198)。
- **PyTorch 分布式文档：** [torch.distributed（2.2）](https://docs.pytorch.org/docs/2.2/distributed.html)（后端支持表、`ReduceOp`、各集合接口）。
