---
title: 集合通信（Collective Communication）核心要点：原语、代价模型与 Ring / Tree 算法
date: 2026-12-11
description: 梳理集合通信原语、通信代价与带宽口径，并用 NCCL 实测对照 Ring、Tree 和链路表现。
tags:
  - NCCL
  - All-Reduce
sourceId: 81f2ad82434bf14944b6ad3c3bf378b49bfae104dcecb53cef787bd9091c8353
---

这篇笔记回答分布式训练里绕不开的几个问题：多张卡之间“一起做”的通信操作有哪几种，各自怎样搬数据；搬一次要多久，实测数据怎么读；为什么 All-Reduce 最常用的算法是 Ring，什么时候该换 Tree；最后怎样用 nccl-tests 和 NCCL的日志验证自己的环境。


---

## 全景：集合通信用在训练和推理的哪些地方

下表按并行方式列出其用到的集合通信（Ψ 表示模型参数个数）：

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

> 来源：ZeRO 的 2Ψ / 3Ψ 来自 [ZeRO 论文](https://arxiv.org/abs/1910.02054) §7；TP 的“前向 2 次、反向 2 次”来自 [Megatron-LM 论文](https://arxiv.org/abs/1909.08053)；SP 的拆分来自 [Korthikanti 等 2022](https://arxiv.org/abs/2205.05198)。

这张表主要有两个结论：

- **越靠近关键路径的通信，越要放在带宽高的链路上。** TP 每层都要同步，所以几乎总是放在一台机器的 NVLink 里；DDP 的梯度 AllReduce 能和反向重叠，所以能容忍跨机。
- **同一份梯度，通信量由“怎么切”决定，不由“用哪个库”决定。** ZeRO-3 比 DDP 多 50% 的通信，是它省显存的代价，换成别的通信库也一样。

各章的主要内容：

| 章节                  | 主要的内容                     |
| :------------------ | :------------------------ |
| 一、八个原语              | 每个操作把数据怎么搬，谁发谁收，哪些可以互相拆解  |
| 二、代价模型              | 搬一次要多久；busbw 怎么读；实测曲线长什么样 |
| 三、Ring All-Reduce   | 为什么说它“带宽最优”，逐步怎么走，代价是什么   |
| 四、Tree 与 NCCL 的算法选择 | Ring 的短板在哪，NCCL 怎样选算法和协议  |
| 五、实战：nccl-tests 与日志 | 怎样验证自己的环境，日志里哪些行值得看       |

---

## 一、八个原语

> **本章要点：** 集合通信是“一组进程（rank）同时调用同一个操作”。八个原语按谁发、谁收、是否归约来区分。Ring All-Reduce 可拆成 ReduceScatter 和 AllGather，Tree All-Reduce 可拆成 Reduce 和 Broadcast。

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

### 3. 几个重要关系

- **AllReduce = ReduceScatter + AllGather。** 先把求和结果按块分给各个 rank（每个 rank 持有一块完整的和），再让大家互相交换这些块。Ring All-Reduce 的两个阶段正是这两步，见第三章。
- **ReduceScatter 与 AllGather 互为对偶。** 数据流向正好相反：FSDP / ZeRO-3 在前向里用 AllGather 把参数拼回来，在反向里用 ReduceScatter 把梯度切开送回去。
- **大消息的 Broadcast 也可以写成 Scatter + AllGather**，MPI 里就是这么做的（Thakur 等，2005）。**[文档]**
- **AllToAll 是例外：** 它不做求和，只做转置。MoE 里每对 rank 之间要交换多少 token 由路由决定，通常不均匀（各对 rank 的数据量不同，对应 `all_to_all_single` 的 split sizes），最慢的那一对决定整体耗时。
- **P2P**（`send` / `recv`，NCCL 2.7 起支持）不属于集合通信：只有一对 rank 参与。流水线并行相邻 stage 之间传激活、PD 分离里传 KV Cache（NIXL），都是 P2P。

### 4. PyTorch不同后端支持的集合通信原语

**不同后端支持的原语并不一样**（PyTorch 2.2 文档，“Backends that come with PyTorch”一表）：**[文档]**

| 原语 | Gloo（CPU） | Gloo（GPU） | NCCL（GPU） |
| :--- | :---: | :---: | :---: |
| send / recv | ✓ | ✘ | ✓ |
| broadcast、all_reduce | ✓ | ✓ | ✓ |
| reduce、all_gather、gather、scatter、barrier | ✓ | ✘ | ✓ |
| reduce_scatter | ✘ | ✘ | ✓ |
| all_to_all | ✘ | ✘ | ✓ |

上表是 PyTorch 2.2 文档的原样转录，实际情况比表细一点：在 torch 2.2.2（本机 CPU、Gloo、2 个进程）上测试时，`all_to_all_single`、`reduce_scatter_tensor`、`all_gather_into_tensor` 可以运行，列表形式的 `all_to_all` 和 `reduce_scatter` 会报错，`ReduceOp.AVG` 也不支持。所以某个原语能不能用，要**以所用版本上的实际行为为准**。

两个直接的后果：一是 Gloo 的 GPU 张量支持很受限（按文档只有 broadcast 和 all_reduce），GPU 训练基本只用 NCCL；二是 NCCL 只能在 GPU 上用，CPU 训练通常用 Gloo（MPI 也是 CPU 后端，但要另外安装和配置）。

---

## 二、代价模型：搬一次要多久，busbw 怎么读

> **本章要点：** 通信时间 = 固定延迟 + 数据量 ÷ 带宽。小消息主要看延迟，大消息主要看带宽。nccl-tests 的 busbw 是按原语和 rank 数折算的吞吐指标。在链路负载均匀的 Ring 上，大消息的 busbw 可以近似反映单卡的单向链路速率。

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

对于集合通信操作，nccl-tests 报告两个带宽：

- **algbw**（算法带宽）$= S/t$，即消息大小除以操作耗时。对 AllReduce，$S$ 是每个 rank 的输入大小。
- **busbw**（总线带宽）$=$ algbw × 修正系数。nccl-tests 按原语和 rank 数换算，用同一口径比较集合通信的吞吐。

| 原语 | 修正系数 |
| :--- | :--- |
| AllReduce | $2(N-1)/N$ |
| ReduceScatter、AllGather、AllToAll | $(N-1)/N$ |
| Broadcast、Reduce | 1 |

AllReduce 的系数按点对点传输量推导。每个元素做 $N-1$ 次归约传输，再做 $N-1$ 次结果分发，全组发送量按 $2(N-1)S$ 计。除以 $N$ 再除以耗时，就是折算到每个 rank 的平均发送速率。**[文档]** [nccl-tests 性能说明](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#allreduce)

Ring算法中，因为**每个 rank 的角色对等，承担的发送量也相同**。每个 rank 都从上游接收、向下游发送，每步发 $S/N$，共走  $2(N-1)$ 步。因此，Ring 下的 busbw 正好等于任一 rank 的发送字节数除以整次 All-Reduce 的耗时。因此当链路负载均匀、启动开销可以忽略时，busbw 就接近每张卡实际使用的单向链路带宽。Tree 也用这个系数，叶子和内部节点的收发量却不同，所以 Tree 的 busbw 表示**归一化后**的 AllReduce 吞吐。具体链路速率要结合该链路承担的流量来判断。 [NCCL 维护者对 busbw 的说明](https://github.com/NVIDIA/nccl-tests/issues/274)

### 3. 实测：机内 4 卡与跨机 4+4

图 2 是在两台 4×V100 机器上测的 `all_reduce`（自写的 torch.distributed 微基准，busbw 口径同 nccl-tests，每点 3 次中位数）。机内用机器 A 的 4 张卡，走 NVLink；跨机用机器 A、B 各 4 张卡，两台机器之间只有 TCP。

**SLoad** 是项目里用于压测的 GPT 合成训练负载，约有 1.24 亿个参数。按每个参数一个 FP32 梯度（4 字节）计算，每张卡的全量梯度约为 495 MB。图 2 的微基准用一块同样大小的张量做 All-Reduce，单独测这次通信的耗时。

<figure><img src="../../media/communication/collective-communication/9892a09d3bcec13b0ac3.svg" alt="NCCL all-reduce 实测：机内 4 卡与跨机 4+4，时间与 busbw 随消息大小的变化" loading="lazy"><figcaption>NCCL all-reduce 实测：机内 4 卡与跨机 4+4，时间与 busbw 随消息大小的变化</figcaption></figure>

*图 2　左图是完成一次 all-reduce 的时间，右图是 busbw。横轴是每个 rank 的消息大小，两轴均为对数坐标。浅蓝色带标出 TFT 的两个梯度桶（1.05 MB、2.75 MB），虚线标出与 SLoad 全量梯度等大的消息（495 MB）。*

几个关键数据点（时间与 busbw 都取自图 2 的数据）**[实测]**：

| 消息大小 | 机内 4 卡：时间 / busbw | 跨机 4+4：时间 / busbw | 说明 |
| :--- | :--- | :--- | :--- |
| 4 B | 40 µs / ≈ 0 | 115 µs / ≈ 0 | 纯延迟：跨机是机内的约 2.9 倍 |
| 64 KiB | 41 µs / 2.4 GB/s | 493 µs / 0.23 GB/s | 机内仍然是平的，跨机已在增长 |
| 1.05 MB | 64 µs / 24.5 GB/s | 1.65 ms / 1.11 GB/s | TFT 的第 1 个梯度桶 |
| 2.75 MB | 97 µs / 42.5 GB/s | 4.25 ms / 1.13 GB/s | TFT 的第 2 个梯度桶 |
| 64 MiB | 0.90 ms / 111.5 GB/s | 60.5 ms / 1.94 GB/s | 接近平台 |
| 495 MB（SLoad 全量梯度大小） | 6.12 ms / 121.4 GB/s | 437 ms / 1.98 GB/s | 跨机的时间约是机内的 71 倍，busbw 差约 60 倍 |
| 1 GiB | 13.1 ms / 122.7 GB/s | 948 ms / 1.98 GB/s | 平台 |

> **一个 busbw 的算例（[推算]）：** 机内 4 卡、495,006,720 B、6,117.4 µs。algbw $= 495{,}006{,}720 / 6{,}117.4\,\mu\text{s} = 80.9$ GB/s；busbw $= 80.9 \times 2 \times 3 / 4 = 121.4$ GB/s，与表中一致。跨机 8 个 rank：436,984.8 µs，algbw $= 1.133$ GB/s，busbw $= 1.133 \times 2 \times 7 / 8 = 1.98$ GB/s。
>
> V100 的 NVLink 单卡单向峰值是 150 GB/s（6 条 × 25 GB/s）。若该测点走的是负载均匀的 Ring，121.4 GB/s 对应约 81% 的单向峰值。

**从这些数据读出的几件事：**

1. **小消息两条曲线都是平的，但平的范围差很多。** 机内到 256 KiB 都在 40 µs 上下；跨机只有约 64 B 以内是平的（115–121 µs），再大就开始增长。跨机的 $\alpha$ 大，而且带宽小，延迟受限区更短。
2. **半带宽点差约 7 倍。** 由中位数插值，跨机在约 0.6 MiB 处 busbw 就超过平台值（1.98）的一半；机内要到约 4.4 MiB（4 MiB 时 59 GB/s，平台的一半是 61GB）。**[推算]**
3. **用“固定延迟 + 平台带宽”估算，平台区很准，膝盖区会低估。** 用 $T \approx T_0 + S/\text{algbw}_{\text{平台}}$（$T_0$ 取 4 B 的耗时，平台 algbw 由 1 GiB 的数据算出）估算：495 MB 处与实测只差 0.4%（机内）和 0.1%（跨机），64 MiB 处差 5% 和 2%；但在 1–3 MB 处，机内低估 18%–24%，跨机低估 37%–40%。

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

### 4. Ring的“带宽最优”解释

设向量总大小 $K$，卡数 $N$：

1. **步数** $2(N-1)$。
2. **单卡总发送量**（接收量相同）：每步发 $K/N$，共 $2(N-1)$ 步，

$$\text{DataSent}_{\text{per GPU}} = 2(N-1)\cdot\frac{K}{N} = 2\cdot\frac{N-1}{N}\,K$$

3. **带宽最优：** $N$ 从 8 增大到 64、1024 时，系数 $(N-1)/N$ 趋近 1，**单卡通信量收敛于 $2K$**，不随卡数恶化。“带宽最优”的意思是发送总量已经达到下界，不可能再少（证明见 Patarasuk & Yuan 2009；Ring 的通俗讲解见 [Gibiansky 的博客](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)）。**[文档]**
4. **全双工：** 每一步里每张卡都在**同时**向下游发送、从上游接收，把链路的双向带宽都用上了。
5. **最慢的一跳决定速度。** Ring 的每一步要等环上最慢的那条链路传完，所以 NCCL 会尽量把环排成每一跳都走最快的链路：机内走 NVLink，跨机时先在机内串成链，再经网卡连到下一台机器。环里只要有一跳是 TCP，整个环就被 TCP 限速。

代价是延迟项：步数 $2(N-1)$ 随卡数线性增长。小消息或卡数很多时这一项成了主要矛盾。


---

## 四、Tree 与 NCCL 的算法选择

> **本章要点：** Ring 的启动延迟随卡数线性增长，平衡树的启动延迟随卡数对数增长。NCCL 的双二叉树用两棵互补的树分摊收发负担。NCCL 会根据消息大小和拓扑自动选算法和协议，调试时可以用环境变量强制选择以做对比。

### 1. Ring 的短板与 Tree

Ring 的延迟项是 $2(N-1)\alpha$。卡数很多或消息很小时，这些逐轮接力的启动开销可能成为瓶颈。**Tree All-Reduce** 把 rank 排成一棵树，先把各 rank 的数据归约到根，再把总结果广播回每个 rank。

<figure><img src="../../media/communication/collective-communication/22f817d6a5213d6feffb.svg" alt="7 个 rank 的 Tree All-Reduce 求和示例。左图向上归约到 rank 0，右图向下广播 28。" loading="lazy"><figcaption>7 个 rank 的 Tree All-Reduce 求和示例。左图向上归约到 rank 0，右图向下广播 28。</figcaption></figure>

*图 4　每个 rank 起初持有一个数，r0 到 r6 分别持有 1 到 7。两侧子树并行求出部分和 11 和 16，根节点 r0 再加上自己的 1 得到 28。随后各分支逐层转发 28，最终每张卡都拿到总和。对张量求和时，每个位置都按同样的方式累加。*

同一层里互不依赖的分支可以并行。图里的树高为 2，归约和广播各走两层。平衡二叉树的树高 $h=O(\log N)$，每层按一次启动开销计，延迟项约为 $2h\alpha$。

**分块流水线。** 大张量切成小块，每块都可以按图 4 的方向传。第一块进入第二层归约时，第二块已经可以在第一层归约。广播也逐块转发。流水线填满后，各层同时搬不同的块，大消息的耗时主要由瓶颈处的持续吞吐决定。 [双树算法论文](https://doi.org/10.1016/j.parco.2009.09.001)

**双二叉树。** 单树中，有两个孩子的节点在归约时要接收两路，广播时要发出两路。NCCL 让每个 rank 把张量分成两半，两棵树并行处理各自的一半。同一个 rank 至多在一棵树里担任内部节点，较重的收发工作由不同 rank 分担。NVIDIA 在 Summit 的 24,576 张 GPU 上测到，延迟最多降到 Ring 的 1/180。**[文档]** [NVIDIA NCCL 2.4 技术博客](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)

Tree 的时间可用简化模型 $T_{\text{tree}} \approx 2h\alpha + S/B_{\mathrm{eff}}$ 估算。$B_{\mathrm{eff}}$ 是大消息下整个 AllReduce 的有效吞吐，对应 algbw 的平台值，取决于拓扑、共享链路和协议。

| | Ring | Tree（double binary tree） |
| :--- | :--- | :--- |
| 延迟项 | $2(N-1)\alpha$，随 $N$ 线性增长 | 约 $2h\alpha$，随 $N$ 对数增长 |
| 带宽项 | $\frac{2(N-1)}{N}\frac{S}{B}$ | $\frac{S}{B_{\mathrm{eff}}}$ |
| 适合 | 卡数不多、消息大 | 卡数多、消息小或中等；跨机时的大消息也可能更优（见下） |

### 2. 协议：LL、LL128、Simple

除了“走哪个拓扑”（算法），NCCL 还要选“怎么传”（协议）。三种协议在延迟和带宽之间取舍 **[文档：NCCL 源码注释与 [Hu 等 2025，Demystifying NCCL（arXiv 2507.04786）](https://arxiv.org/abs/2507.04786)]**：

| 协议 | 做法 | 有效带宽 | 延迟 | 适合 |
| :--- | :--- | :--- | :--- | :--- |
| **LL**（Low Latency） | 每 8 字节里 4 字节数据 + 4 字节标志，接收方轮询标志，不需要内存栅栏 | 峰值的约 25%–50% | 最低 | 小消息 |
| **LL128** | 每 128 字节里 120 字节数据 + 8 字节标志，依赖 NVLink 这类能保证 128 字节写入顺序的硬件 | 约 94%（120/128） | 低 | 中等消息，机内 NVLink |
| **Simple** | 数据与标志分开，用内存栅栏保证顺序 | 接近 100% | 较高 | 大消息 |

NCCL 内部有一套调优模型，按（原语、消息大小、卡数、拓扑）预测每种“算法 × 协议”的耗时，选最小的。所以同一个 `all_reduce`，小消息可能走 Ring + LL，大消息走 Ring + Simple 或 Tree + Simple。想看实际选了什么，最直接的办法是看 profiler 里的 kernel 名（`ncclDevKernel_AllReduce_Sum_f32_RING_LL` 里就写着原语、归约算子、数据类型、算法、协议）。

### 3. 手动干预：`NCCL_ALGO`、`NCCL_PROTO`

用 `NCCL_ALGO=Ring`、`NCCL_ALGO=Tree`、`NCCL_PROTO=Simple` 之类的环境变量可以**强制**选择。生产里一般不设，只在对比实验里用。在真实的机器（GPU，4+4）上做过一次对比（495 MB，socket 参数固定为 1 线程 × 8 连接，3 次）**[实测]**：

| 设置 | busbw（GB/s） |
| :--- | :--- |
| 强制 Ring | 1.64–1.99（中位约 1.8） |
| 强制 Tree | 2.56–3.18（中位约 2.9），比 Ring 高约 62% |
| 不强制（自动选择） | 3.05（同一组 socket 参数） |

强制 Tree 与自动选择相当、强制 Ring 明显更差，所以 NCCL 在跨机大消息上默认大概已经选了 Tree。Tree 下 busbw 不能直接当链路速率读（见第二章 §2 的说明）：所以“Tree 比 Ring 高 62%”说的是同一口径下的比较，不等于链路真的多跑了 62%。 这也是个提醒：**不要想当然地认为 Ring 永远最好**，在带宽低、单条连接吃不满的跨机 TCP 环境里，Tree 可能更好。

---

## 五、实战：用 nccl-tests 和 NCCL 日志验证环境

> **本章要点：** 拿到一套新机器，先跑 nccl-tests 看 busbw 平台值和硬件峰值差多少，再开 `NCCL_DEBUG=INFO` 确认走的是预期的传输；数字不对时，先看有没有别的任务在抢资源，再看传输选错没有。

### 1. nccl-tests

```bash
# 单机 4 卡：消息从 8 B 起每次翻 4 倍（`-e 1G -f 4` 的序列实际止于 512 MiB）；20 次热身，100 次计时，校验结果正确性
all_reduce_perf -b 8 -e 1G -f 4 -g 4 -w 20 -n 100 -c 1
```

输出里每行对应一个消息大小，主要几列：`size`（字节）、`time`（µs）、`algbw`、`busbw`，以及 `#wrong`（结果校验，应为 0）；每个大小会给出 out-of-place 和 in-place 两组数。读法：

- **先看 busbw 的平台值**，和硬件峰值比（机内：自写 torch 脚本在机器 A 上读到 121–123 GB/s，对 150 GB/s 的峰值约 81%；nccl-tests 在机器 B 上 512 MiB 处读到 130 GB/s，约 87%。两个工具的数字不能混用）。差得多就要查传输、拓扑和 NCCL 版本。
- **小消息看 `time`，不要看 busbw。** 小消息的 busbw 本来就趋近于 0（见图 2 左端），它反映的是延迟，不是带宽。
- **热身要够**（`-w`）：第一次调用要建连、分配缓冲，会让前几次偏慢。
- **排除干扰。** 不要在别人的任务运行时测。

### 2. NCCL 日志

`NCCL_DEBUG=INFO` 的输出很长，下面是真正有用的几类，其中 `Pattern`、`Ring`、`GPU Direct RDMA` 这几类行属于 GRAPH、NET 子系统，只开 `NCCL_DEBUG=INFO` 时默认不一定会打印（以所用版本的文档为准）：

| 想确认什么 | 看哪一行 | 机内 4 卡（NVLink） | 跨机（只有 TCP） |
| :--- | :--- | :--- | :--- |
| NCCL 版本 | `NCCL version …` | `NCCL version 2.19.3+cuda12.3` | 同左 |
| 用了哪个网络 | `Using network …` | `Using network Socket`（机内不走网络，这行只表示网络插件） | `NET/IB : No device found.`，然后 `NET/Socket : Using [0]eth0:<ip>`，`Using network Socket` |
| GPU 间传输 | `… via …` | `Channel 00/0 : 3[3] -> 0[0] via P2P/CUMEM` | `Channel 00/0 : 0[0] -> 1[0] [receive] via NET/Socket/0` |
| 通道数与带宽估计 | `Pattern …` | `nChannels 6, bw 20.0/20.0, type NVL/PIX` | `nChannels 1`，每通道带宽 1.2–2.4 GB/s |
| 环与树 | `Ring 00 : …`、`Trees […]`、`Connected all rings` | 有 | 有 |
| 硬件特性 | `NVLS …` | `NVLS multicast support is not available on dev 0`（V100 不支持） | — |
| 是否用了 GPUDirect RDMA | `GPU Direct RDMA …` | — | `NET/Socket : GPU Direct RDMA Disabled for HCA 0 'eth0'` |

判读规则：

- 看到 `via P2P/CUMEM`（或 `P2P/IPC`）说明 GPU 之间直连；看到 `via SHM` 说明退回了主机共享内存，通常慢很多；看到 `via NET/IB` 是 InfiniBand / RoCE，`via NET/Socket` 是 TCP。
- 日志里 `NET/IB : No device found` 不是错误，只是说明没有 IB 网卡，随后回退到 Socket。
- **别依赖 `Via NVLink`、`Via P2P/PCIe` 这类关键词。** 一些NCCL版本（实测用的2.19.3） 的日志里没有这种写法，实际看到的是 `via P2P/CUMEM`；NVLink 与 PCIe 的区别要从 `Pattern … type NVL/PIX` 的 `type` 字段，或者 `nvidia-smi topo -m` 的矩阵里看。

### 3. 用 `nvidia-smi topo -m` 看拓扑

常见的几种连接：

| 标记 | 含义 |
| :--- | :--- |
| `NV#` | 经过 # 条绑定的 NVLink（最快） |
| `PIX` | 最多经过一个 PCIe 桥 |
| `PXB` | 经过多个 PCIe 桥，但不经过 CPU 的 host bridge |
| `PHB` | 经过 PCIe host bridge（通常在 CPU 上） |
| `NODE` | 经过同一个 NUMA 节点内的多个 host bridge |
| `SYS` | 还要经过 NUMA 节点之间的 SMP 互联（如 QPI / UPI），最慢 |


---

## 附录 A：缩写与术语速查

| 缩写 / 术语                                          | 全称与含义                                                                                                                       |
| :----------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------- |
| rank                                             | 通信组里的一个进程，从 0 编号；训练中通常对应一个 GPU                                                                                              |
| world size（$N$）                                  | 通信组里 rank 的总数                                                                                                               |
| collective                                       | 集合通信：一组 rank 同时调用同一个操作                                                                                                      |
| P2P                                              | Point-to-Point，点对点通信（一对 rank）                                                                                               |
| AllReduce / AllGather / ReduceScatter / AllToAll | 全归约 / 全收集 / 归约散射 / 全交换，见第一章                                                                                                 |
| $\alpha$、$\beta$                                 | α–β 模型里的固定延迟与链路带宽                                                                                                           |
| $K$、$S$                                          | 数据量。$K$ 常指每卡的梯度总量，$S$ 指完整向量的大小                                                                                              |
| algbw / busbw                                    | 算法带宽 $S/t$ / 总线带宽（algbw 乘修正系数），见第二章                                                                                         |
| 半带宽点                                             | busbw 达到平台值一半时的消息大小                                                                                                         |
| Ring / Tree / double binary tree                 | 环形 / 树形 / 双二叉树 All-Reduce 算法                                                                                                |
| channel（通道）                                      | NCCL 并行使用的一条独立的环或树，通常对应一个 CUDA block                                                                                        |
| LL / LL128 / Simple                              | NCCL 的三种传输协议，见第四章                                                                                                           |
| NVLS                                             | NVLink SHARP：Hopper 及之后配合 NVSwitch 的网内归约；V100 不支持                                                                           |
| NCCL                                             | NVIDIA Collective Communications Library                                                                                    |
| Gloo                                             | Meta 开源的集合通信库，PyTorch 的 CPU 后端                                                                                              |
| nccl-tests                                       | NVIDIA 的 NCCL 性能与正确性测试工具                                                                                                    |
| ZeRO / FSDP                                      | Zero Redundancy Optimizer / Fully Sharded Data Parallel，切分优化器状态、梯度、参数的数据并行                                                  |
| TP / SP / PP / EP                                | 张量并行 / 序列并行 / 流水线并行 / 专家并行                                                                                                  |
| MoE                                              | Mixture of Experts，混合专家模型                                                                                                   |
| DP / DDP                                         | 数据并行 / 分布式数据并行（DistributedDataParallel）                                                                                     |
| NVSwitch                                         | 把多张 GPU 的 NVLink 连成全互联的交换芯片                                                                                                 |
| PCIe                                             | Peripheral Component Interconnect Express，通用外设总线                                                                            |
| NUMA                                             | Non-Uniform Memory Access，非一致内存访问；多路 CPU 服务器里每颗 CPU 带自己的内存                                                                  |
| SHM                                              | Shared Memory，共享内存；NCCL 在 P2P 不可用时的一种传输                                                                                     |
| RDMA / IB / RoCE                                 | 远程直接内存访问 / InfiniBand / RDMA over Converged Ethernet，见 <a href="https://trin9.github.io/communication/ai-cluster-communication/">AI 集群通信全景</a> |
| HCA / GPUDirect RDMA                             | Host Channel Adapter（IB 网卡）/ 网卡通过 PCIe 直接读写 GPU 显存的技术                                                                       |
| busId、cudaDev、nvmlDev                            | NCCL 日志里的 PCIe 总线号、CUDA 设备号、NVML 设备号                                                                                        |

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
