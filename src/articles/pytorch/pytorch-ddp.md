---
title: PyTorch 分布式数据并行（DDP）核心原理与通信架构
date: 2026-11-03
description: 拆解 DDP 的单步训练、梯度分桶与通信重叠，并对照 NCCL、Gloo 和底层互联的分工。
tags:
  - PyTorch
  - DDP
  - NCCL
sourceId: a910a2b47415d47e50249cdab5b41a80a8b8102ede9469c7b998d15048396a36
---

这篇笔记讲 DDP 在训练里是怎么工作的：一步训练里 All-Reduce 在什么时候发生、怎样藏在反向计算后面、有哪些旋钮和坑，以及 DDP 下面 Gloo（CPU 后端）/ NCCL（GPU 后端）/ 物理链路是怎样分层的。

---

## 全景：DDP 一个训练步里有哪些通信

先看一个训练步里到底有哪几次集合通信，后面各章都是在展开其中某一行。

| 时机       | 通信                                                         | 作用                 | 实测                    |
| :------- | :--------------------------------------------------------- | :----------------- | :-------------------- |
| 构造 DDP 时 | Broadcast：参数与 buffers，rank 0 → 全体                          | 保证所有 rank 起点一致     | —                     |
| 每步前向之前   | Broadcast：buffers（`broadcast_buffers=True` 且模型有 buffers 时） | 同步 BatchNorm 的统计量等 | 每步 1 次 Broadcast      |
| 反向传播过程中  | AllReduce：每个梯度桶 1 次，异步发起                                   | 同步梯度               | 2 个桶，每步 2 次 AllReduce |
| 业务代码里    | AllReduce：loss 等标量                                         | 汇总日志、早停用的指标        | 每步 1 次 AllReduce      |
| 评估阶段     | AllReduce / AllGather                                      | 汇总各卡的指标或预测         | —                     |



各章节的主要内容：

| 章节        | 主要内容                                              |
| :-------- | :------------------------------------------------ |
| 一、单步闭环    | DDP 一步训练包括哪五件事；和老的 `DataParallel` 有什么区别           |
| 二、分桶与重叠   | 通信怎样藏在反向计算后面；分桶大小怎么取舍                             |
| 三、工程要点    | `find_unused_parameters`、`no_sync`、通信钩子等旋钮；哪些坑最常见 |
| 四、通信架构分层  | Gloo、NCCL、物理链路各管什么；GPU DDP 一定走 NVLink 吗           |
| 五、最小模板与排查 | 可运行的 DDP 模板；日志与常见故障                               |

---

## 一、DDP 单步训练的完整闭环

> **本章要点：** 每个 rank 持有完整的模型副本，各自用 $1/N$ 的数据算出局部梯度，再用一次 All-Reduce 把梯度求平均，让所有副本用同一份梯度更新，从而始终保持一致。

在分布式数据并行（**DDP**，DistributedDataParallel）中，All-Reduce（全归约）是核心的集合通信操作。它的目标可以概括为两步：**把所有计算节点（GPU 或 CPU 进程）上各自算出的局部梯度汇总（求和并求平均），再把最终的全局梯度原封不动地发回每一个节点。**

### 1. 一步训练的五个环节

假设用 4 张 GPU（进程编号 Rank 0 至 Rank 3）做 DDP 训练，一个训练步（iteration）包含：

1. **模型复制：** 初始化阶段，Rank 0 把模型的初始参数和缓冲区（buffers）广播给所有进程，保证每张 GPU 上都是**完全一致**的模型副本。
2. **数据切分：** 借助 `DistributedSampler`，全局 batch 被均匀切成 4 个互不重叠的 micro-batch，每张 GPU 只读取自己负责的 $1/4$。
3. **独立前向与反向：** 每张 GPU 独立前向算 loss，再反向算出**只基于自己那 $1/4$ 数据的局部梯度**。此时 4 张卡的梯度互不相同。
4. **All-Reduce 梯度同步：** 如果直接用局部梯度更新，各卡的权重会立刻分叉。DDP 用 All-Reduce 把 4 张卡的局部梯度求和并除以卡数 $N$，让每张 GPU 都拿到完全一致的**全局平均梯度**。（NCCL 2.10 起支持直接做 `avg` 归约；PyTorch 里对应 `ReduceOp.AVG`，只有 NCCL 后端可用。）
5. **独立参数更新：** 各 GPU 拿到相同的全局梯度后，各自运行本地优化器（AdamW、SGD 等）。初始权重一致、梯度一致、优化器超参一致，所以更新后的权重在所有卡上依然保持同步。

> **补充：为什么生产环境几乎都用 DDP，而不是早期的 `DataParallel`（DP）？**
>
> - **多进程 vs 单进程多线程：** DP 是单进程多线程，受限于 Python 的全局解释器锁（GIL），多卡扩展效率低；DDP 为每张 GPU 启动独立进程，彻底绕开 GIL。
> - **去中心化 vs 主卡瓶颈：** DP 每步都要在主卡上汇总输出、计算 loss，并把更新后的权重重新复制出去，主卡的显存和通信带宽容易过载；DDP 用去中心化的 All-Reduce，负载均衡，也天然支持多机多卡。

### 2. 实践中的两个常见误用

DDP 的“每个 rank 只处理自己那一份数据”这个约定，有两个很容易踩的坑：

**（1）二次切分：** `DistributedSampler` 的本意是“每个进程都拿着同一份完整数据时，把它切给 $N$ 个进程”。在实践中，新手容易犯的错误是，在每个rank训练时又套了一层`DistributedSampler`，这样等于把样本二次切分，导致训练过程使用到的有效样本变成了`1/rank`。

**（2）各 rank 的 batch 数不一致：** All-Reduce 要求所有 rank 以相同次数调用。如果某个 rank 的数据少、少跑了一个 batch，其余 rank 就会卡在 All-Reduce 里等它，一直等到超时（Gloo 的默认超时是 30 分钟）。对此的修复方法是：每次更新开头对各 rank 的本地样本数做一次 `all_reduce(MIN)` 取最小值 $m$，每个 rank 随机打乱自己全部样本后取前 $m$ 条（种子带上 rank，避免各 rank 取到相同的顺序）。这样就保证了各rank的样本数一致。

---

## 二、通信与计算并行：梯度分桶与 Overlap

> **本章要点：** 反向传播从最后一层往第一层推进，DDP 把参数按这个顺序分成若干个桶，每个桶的梯度一算完（且编号在前的桶都已发起）就异步发起 All-Reduce，让通信和后面层的反向计算同时进行；最后一个桶的通信永远藏不住。

### 1. 为什么要重叠

反向传播在计算图上是**从模型最后一层向第一层逆序推进**的。如果等整张网络反向传播彻底结束再发起 All-Reduce，GPU 的计算单元就会在通信期间空转。

### 2. 分桶（Bucketing）与钩子（Hook）的机制

1. **逆序分桶：** DDP 构造时，按参数的**近似逆序**（反向传播时梯度算出来的大致顺序）把参数划成多个连续的内存块，称为**桶**（bucket）。默认每个桶最多 25 MB（`bucket_cap_mb=25`）；**第一个桶更小，只有 1 MiB**，让第一次通信尽早开始。
2. **就绪即触发：** 每个参数注册了 autograd hook，梯度一算完就把它标为“就绪”；一个桶里所有参数都就绪时，DDP 就在通信流（CUDA stream）里**异步**发起这个桶的 All-Reduce。所有 rank 必须以相同的顺序调用集合操作，所以 DDP 总是**按桶的编号顺序**发起，而不是按实际就绪的先后 **[文档]**。
3. **掩盖延迟：** 通信流在同步靠后层梯度的同时，计算流继续推进前面层的反向传播，大部分通信时间被藏在计算时间里。
4. **按真实顺序重建：** 第一次迭代结束后，DDP 会按梯度**实际**就绪的顺序重建一次桶。

图 1 用时间线画出了不分桶与分桶两种情形：

<figure><img src="../../media/pytorch/pytorch-ddp/e22ee77fce4cf7cf370b.svg" alt="DDP 反向传播与梯度通信：不分桶与分桶重叠" loading="lazy"><figcaption>DDP 反向传播与梯度通信：不分桶与分桶重叠</figcaption></figure>

*图 1　上：不分桶，反向传播结束后才一次性 All-Reduce，整段通信都在关键路径上。下：分桶后桶 0、桶 1 的 All-Reduce 被后面层的反向计算遮住（绿色），只有最后一个桶（桶 2）的通信暴露在外（红色）。时间不按比例。*

### 3. 分桶大小怎么取舍

- **桶太小：** 每个桶都要付一次固定延迟（见 <a href="https://trin9.github.io/communication/collective-communication/#%E4%BA%8C%E4%BB%A3%E4%BB%B7%E6%A8%A1%E5%9E%8B%E6%90%AC%E4%B8%80%E6%AC%A1%E8%A6%81%E5%A4%9A%E4%B9%85busbw-%E6%80%8E%E4%B9%88%E8%AF%BB">集合通信笔记 §二</a> 的 α 项），桶数多了，延迟项累加；而且小消息的 busbw 远低于平台值。
- **桶太大：** 要等更多参数的梯度都算完才能发起，可重叠的计算变少；极端情况是只有一个桶，等价于“反向结束后一次性通信”。
- **重叠只能藏住“后面层还有计算”的那段通信。** 最后一个桶永远暴露；如果计算本身比通信还短（例如跨机 TCP 上的大梯度），这种通信藏在计算背后的机制就不起作用了。


---

## 三、DDP 工程要点：旋钮与坑

> **本章要点：** DDP 的多数参数都是在“少通信”或“让通信更好藏”之间做取舍；真正常见的故障则集中在三类：有的参数没参与反向、各 rank 的步数不一致、某个 rank 卡住后全体无限等待。

### 1. 常用旋钮

| 旋钮                                           | 作用                                 | 什么时候用，代价                                       |
| :------------------------------------------- | :--------------------------------- | :--------------------------------------------- |
| `broadcast_buffers`（默认 `True`）               | 每步前向前把 rank 0 的 buffers 广播给其他 rank | 模型有 BatchNorm 等 buffers 时需要；没有 buffers 就没有这次通信 |
| `find_unused_parameters`                     | 反向时遍历计算图，找出没参与 loss 的参数并标记就绪       | 模型有条件分支、部分参数可能没用到时开启；每步多一次图遍历，有额外开销            |
| `static_graph=True`                          | 告诉 DDP 计算图每步都一样，缓存第一轮得到的信息         | 图固定时可以省掉每步的检查                                  |
| `gradient_as_bucket_view`                    | 梯度直接作为桶内存的视图，省一次拷贝                 | 省显存 / 带宽；要注意不要在外部改梯度的存储                        |
| `no_sync()` 上下文 + 梯度累积                       | 累积的前几个 micro-step 不通信，最后一个再同步      | 大幅降低通信频率；会改变有效 batch 大小，学习率要相应调整               |
| 通信钩子（`fp16_compress_hook`、`powerSGD_hook` 等） | 通信前压缩梯度                            | 带宽紧张时有用；压缩有损，收敛性需要另外验证                         |
| AMP（自动混合精度）                                  | 前向反向用低精度                           | 减少计算；但 autocast 下梯度仍是 fp32，通信量不变，通信占比反而升高      |



### 2. 最常见的三类故障

**（1）有参数没参与反向，报 “Expected to have finished reduction in the prior iteration…”。** 模型的前向里有条件分支，导致某些参数没有参与 loss，DDP 等不到这些参数的梯度，下一次迭代前向开始时就会报这个错（或者在更早版本里静默阻塞）。检查计算图逻辑，必要时开 `find_unused_parameters=True`，并接受它带来的额外遍历开销。

**（2）各 rank 的步数不一致。** 见第一章 §2（2）：某个 rank 少跑了一个 batch，其余 rank 就一直等它。每个 epoch 前统一各 rank 的 batch 数，或者在数据层补齐。

**（3）某个 rank 卡住或崩溃，其余 rank 无限等待。** 这是最难排查的一类，因为所有 rank 的日志里都没有报错，只是不再前进。关键是 `torchrun` **只对非零退出码有反应**：出错的 rank 如果是被训练脚本顶层的 `except` 吞掉异常后以 0 退出，或者干脆冻结，其余 rank 就会一直卡在 All-Reduce 里。在 4 卡单机上做的故障注入实验（每类只跑 1 次，设了时间上限）：

| 注入 | 结果 |
| :--- | :--- |
| rank 2 在第 200 步抛异常（脚本顶层 `except` 吞掉它，进程以 0 退出 **[推断]**） | 其余 3 个 rank 卡住，**等了 40 分钟仍无报错**（这版 2.2.0a0 里 NCCL 的默认超时是 30 分钟；正式版 2.2 的文档写的是 NCCL 10 分钟） |
| 杀掉 rank 2 的一个 DataLoader worker | rank 2 主进程同样被 `except` 吞掉后退出；其余 rank 卡住，观察了 15 分钟没有报错 |
| 用 `SIGSTOP` 冻结 rank 2 | 其余 rank 的 GPU 100% 空转，40 分钟无报错 |
| 对照：直接 `SIGKILL` rank 2 的主进程 | `torchrun` 检测到非零退出码，10.2 s 内全部退出 |
| `SIGKILL` 杀掉 `torchrun` 本身 | 4 个 worker 变成孤儿，把 626 步训练跑完（160 s）才退出 |

对应的防护，按效果排序：

- **出错就以非零码退出。** 在顶层 `except` 之后补 `sys.exit(1)`，如果某个rank出错，`torchrun` 随即终止其余 rank。
- **设 NCCL 超时。** `init_process_group` 设 `timeout=60s`，并开 `NCCL_ASYNC_ERROR_HANDLING=1`（同时 `CUDA_LAUNCH_BLOCKING=0`）：不改 `except` 时，NCCL 的 watchdog 约 74 s 后报 `… ran for 60517 ms before timing out` 并全部退出。
- **外部守护脚本。** 按 `training.log` 的最后修改时间判断是否卡死（测试用 120 s 无进度）：冻结后 140 s 内清理整个进程组，`torchrun` 被杀留下的孤儿清理掉。

### 3. 弹性启动与多机

`torchrun` 会给每个进程注入 `RANK`、`WORLD_SIZE`、`LOCAL_RANK` 等环境变量；单机用 `--standalone`，多机要指定 `--nnodes`、`--rdzv_backend c10d`、`--rdzv_endpoint`。

`--max_restarts` 打开后，节点失败时可以重新组队，**但不会自主恢复训练状态**： 实测跨机DDP训练中，当一台机器的 `torchrun` 被杀，外部守护脚本将其重新拉起后，两边的 `torchrun` 重新会合，启动一组训练 worker，分配 `RANK` 和 `WORLD_SIZE`。训练脚本随后初始化进程组，重新做梯度 All-reduce。这里只是故障后的任务重启，并不是继续之前的训练进度，后者需要靠训练脚本加载 checkpoint，恢复模型、优化器和步数等状态，在实测中没有涉及。

---

## 四、通信架构的分层解耦：Gloo、NCCL 与物理链路

> **本章要点：** `torch.distributed` 把“通信后端”和“物理链路”分成两层：上层调用统一的接口，`init_process_group(backend=...)` 切换后端，后端再根据硬件自己选传输方式。GPU 训练用 NCCL，CPU 训练通常用 Gloo（MPI 也能跑 CPU）；两者在传输层选的东西并不一样。

图 2 是 DDP 下面的四层结构：

<figure><img src="../../media/pytorch/pytorch-ddp/b26699910040f8d0185a.svg" alt="PyTorch DDP 的四层通信架构" loading="lazy"><figcaption>PyTorch DDP 的四层通信架构</figcaption></figure>

*图 2　DDP 下面的四层。注意 Gloo 只走 TCP/IP；共享内存（SHM）是 NCCL 的一种传输，不是 Gloo 的。*

### 1. CPU DDP 与 Gloo 后端

（1） **Gloo** 是 Meta（Facebook）开源的集合通信库，是 PyTorch 内置的跨平台后端。它不依赖 NVIDIA 的硬件生态，可以在纯 CPU 集群、macOS、Windows 上运行，也实现了 Ring 等常见的集合通信算法。

**（2）CPU DDP 怎么工作。** 没有 GPU 的机器上跑 DDP，指定 `backend="gloo"`：

- **单机多进程：** 启动多个独立的 Python 进程，梯度张量放在主内存里，Gloo 在进程之间做 All-Reduce。**同一台机器上的进程之间走的也是 TCP**（通过本机 IP，或者 `GLOO_SOCKET_IFNAME` 指定的网卡，指定 `lo` 就是回环），**不是共享内存**。
- **多机 CPU 集群：** 通过常规网卡走 TCP/IP，在多台机器的主内存之间交换并归约梯度。
- **CPU 算子线程：** 每个训练进程都有自己的线程设置，配置与实测见第五章 §4。

**（3）Gloo 的能力边界。** PyTorch 2.2 文档里 Gloo 的支持情况是：CPU 张量支持 send / recv、broadcast、all_reduce、reduce、all_gather、gather、scatter、barrier，**不支持** reduce_scatter 与 all_to_all；GPU 张量只支持 broadcast 和 all_reduce。

**（4）GPU 训练通常不用 Gloo。** 主要有两个原因：a.原语限制；b.GPU 张量走 Gloo 通常要经过“GPU 显存 → CPU 内存 → 同步归约 → 写回显存”的路径，带宽损耗和延迟都明显高于 NCCL。所以在 GPU 集群里，Gloo 一般只用于**轻量的控制面通信**：同步评估指标、检查点保存前协调状态，或者用 `dist.new_group(backend="gloo")` 建一个独立的监控组——比如 `monitored_barrier`（只有 Gloo 后端支持）可以报告到底是哪个 rank 没到，是排查 hang 的好工具。**[文档]**

### 2. GPU DDP、NCCL 与物理链路

三者的分工：

- **PyTorch DDP：** 分桶、注册 hook、触发异步通信请求。
- **NCCL（`backend="nccl"`）：** 探测硬件拓扑，选择算法（Ring / Tree）和协议，调度 GPU 上的 kernel 做归约和显存搬运。
- **物理硬件（NVLink / PCIe / 网卡）：** 真正承载数据的总线与网络。

### 3. GPU DDP 执行的物理链路

 NCCL 初始化时会自动探测拓扑，按带宽从高到低选路，因此训练代码不用改：

| 场景          | 典型硬件 | 实际走的路径 | 单卡互联带宽（单向 / 双向） |
| :--- | :--- | :--- | :--- |
| **高配单机多卡**  | 数据中心级显卡：V100 / A100 / H100 / B200 服务器 | **NVLink / NVSwitch**（显存直连，不经 PCIe） | V100 150 / 300 GB/s，A100 300 / 600，H100 450 / 900，B200 900 / 1,800 |
| **普通单机多卡**  | 没有 NVLink 的工作站（如多张 RTX 4090） | **自动降级到 PCIe**（经 PCIe Switch 或 CPU Root Complex 做 P2P） | PCIe 4.0 x16 约 32 / 64 GB/s；PCIe 5.0 x16 约 64 / 128 GB/s |
| **跨机器多机多卡** | 多节点 GPU 集群 | 机内走 NVLink / PCIe，机间走 **IB / RoCE + GPUDirect RDMA**（没有就退回 TCP） | 单网口 200–400 Gb/s，即 25–50 GB/s；多卡常配多网口 |
| **实测**      | 每台 4×V100-SXM2，NVLink 两两直连；两台之间只有以太网 | 机内 `P2P/CUMEM`（NVLink）；跨机 `NET/Socket`（TCP） | 机内 NCCL busbw 实测 121 GB/s（峰值 150）；跨机 1.98 GB/s |

规格列里的数字是理论线速率；各代带宽的对照见 <a href="https://trin9.github.io/communication/ai-cluster-communication/#%E5%9B%9B%E5%B8%A6%E5%AE%BD%E9%98%B6%E6%A2%AF%E6%8A%8A%E5%90%84%E5%B1%82%E7%9A%84%E6%95%B0%E5%AD%97%E6%94%BE%E5%9C%A8%E4%B8%80%E8%B5%B7">AI 集群通信全景 的带宽阶梯图</a>。

---

## 五、工程实践：最小模板与排查

### 1. 兼容 GPU（NCCL）与 CPU（Gloo）的 DDP 模板

用 `torchrun` 启动多进程，它会给每个进程注入 `RANK`、`WORLD_SIZE`、`LOCAL_RANK`。下面的模板在 GPU 与 CPU 上通用：有 GPU 就用 NCCL，没有就用 Gloo；训练结束后检查各 rank 的参数确实一致。

```python
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.data.distributed import DistributedSampler


def setup_ddp():
    # torchrun 会给每个进程注入 RANK / WORLD_SIZE / LOCAL_RANK 等环境变量
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"          # GPU 用 nccl，CPU 用 gloo
    local_rank = int(os.environ["LOCAL_RANK"])
    if use_cuda:
        torch.cuda.set_device(local_rank)             # 先绑卡，再建进程组
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    dist.init_process_group(backend=backend)
    return local_rank, device, use_cuda


def main():
    local_rank, device, use_cuda = setup_ddp()
    torch.manual_seed(0)                              # 各 rank 初始参数相同（DDP 构造时也会再从 rank 0 广播一次）

    # 1. 构建模型并包装为 DDP
    model = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 10)).to(device)
    # GPU 场景传入 device_ids=[local_rank]；CPU 场景不传
    ddp_model = DDP(model, device_ids=[local_rank] if use_cuda else None)

    # 2. 构建分布式数据采样器：每个 rank 只取自己那 1/N
    dataset = TensorDataset(torch.randn(1000, 128), torch.randint(0, 10, (1000,)))
    sampler = DistributedSampler(dataset, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)

    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # 3. 训练循环
    for epoch in range(2):
        sampler.set_epoch(epoch)                      # 每个 epoch 必须调用，否则每轮的打乱顺序都一样
        for step, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(ddp_model(x), y)
            loss.backward()                           # 反向传播期间自动触发分桶的异步 All-Reduce
            optimizer.step()                          # 各 rank 用相同的全局平均梯度独立更新
            if dist.get_rank() == 0 and step % 10 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}")

    # 4. 可选：检查各 rank 的参数确实一致（DDP 的核心保证）
    w = ddp_model.module[0].weight.detach().flatten()[:4].clone()
    gathered = [torch.zeros_like(w) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, w)
    assert all(torch.equal(gathered[0], g) for g in gathered), "各 rank 的参数已经分叉"
    if dist.get_rank() == 0:
        print("OK：训练结束，各 rank 的参数一致")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

启动命令：

```bash
# GPU 多卡（同时开 NCCL 调试日志）
NCCL_DEBUG=INFO torchrun --standalone --nproc_per_node=4 train_ddp.py

# 纯 CPU 多进程（屏蔽 GPU；务必限制每进程的线程数，防止互相争核）
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 torchrun --standalone --nproc_per_node=4 train_ddp.py
```

> GPU（NCCL）路径与 CPU 路径只在 `backend` 和 `device` 上不同。

### 2. 通过NCCL日志确认实际通信链路

设 `NCCL_DEBUG=INFO` 后，看日志里的 `… via …` 行：
- `via P2P/CUMEM` 是 GPU 之间直连；
- `via SHM` 是退回了主机共享内存（通常慢很多，要排查 ACS / IOMMU / 驱动）；
- `via NET/IB` 是 InfiniBand / RoCE；`via NET/Socket` 是 TCP。

一个常见的误解：日志里**没有** `Via NVLink` 这样的字样，NVLink 与 PCIe 的区别要看 `Pattern … type NVL/PIX` 或者 `nvidia-smi topo -m`。

### 3. 常见故障速查

| 现象                                                              | 可能原因                                                                                                                                                                                                                                                                       | 处理                                                  |
| :-------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------- |
| 没有 NVLink 的消费级多卡（如 RTX 4090）上训练卡死                               | PCIe P2P 与主板或驱动不兼容（常见于消费级硬件）**[文档]**                                                                                                                                                                                                                                       | 设 `NCCL_P2P_DISABLE=1` 验证；代价是退回主机内存中转，带宽明显下降        |
| 跨机建连超时                                                          | 多网卡机器上 NCCL 选错了网口（如管理网口、docker 网桥）                                                                                                                                                                                                                                         | `NCCL_SOCKET_IFNAME=eth0`（换成实际的高速网口）显式指定            |
| 报 “Expected to have finished reduction in the prior iteration…” | 有参数没参与 loss                                                                                                                                                                                                                                                                | 检查模型的条件分支；必要时 `find_unused_parameters=True`         |
| 全体卡住、没有报错                                                       | 某个 rank 少跑了一次集合操作、崩溃或被冻结                                                                                                                                                                                                                                                   | 见第三章 §2（3）；设超时与外部守护；用 Gloo 的 `monitored_barrier` 定位 |
| CPU DDP 越加进程越慢 | 各进程的算子线程合计超过 CPU 预算 | 按第五章 §4 限制每进程的算子线程数 |
| 跨机比单机还慢                                                         | 梯度大、跨机带宽小，通信藏不住（见 <a href="https://trin9.github.io/communication/collective-communication/#%E4%BA%8C%E4%BB%A3%E4%BB%B7%E6%A8%A1%E5%9E%8B%E6%90%AC%E4%B8%80%E6%AC%A1%E8%A6%81%E5%A4%9A%E4%B9%85busbw-%E6%80%8E%E4%B9%88%E8%AF%BB">集合通信笔记 §二</a>） | 梯度累积、fp16 压缩，或者不要跨机                                 |

### 4. CPU DDP 的线程超订

CPU DDP 的每个进程都有自己的算子线程设置。如果各进程都按整台机器的核数开线程，同时可运行的 CPU 线程总数就可能超过可用核数或容器的 CPU 配额，这叫**线程超订**（oversubscription）。即使各进程已能各自执行 Python 代码，算子线程仍会竞争同一份 CPU 预算。

**为什么有时会慢几十倍**

1. **CPU 配额可能在周期内提前用光。** 以 100 ms 周期、20 核配额为例，一周期可用 2,000 ms 的 CPU 时间。如果亲和性和宿主机都允许 80 个线程同时持续运行，约 25 ms 就会耗尽配额，之后线程可能被限流到下个周期。可在 cgroup 的 `cpu.stat` 中查看 `nr_throttled` 和累计限流时间。[Linux 内核的 CFS 配额说明](https://www.kernel.org/doc/html/v5.15/scheduler/sched-bwc.html)
2. **算子要等最慢的线程。** 并行算子要等各线程的子任务完成。某个线程被调度出去时，其他线程也可能在同步点等它。OpenMP 运行时如果让等待线程先自旋，这段等待还会消耗 CPU 配额。
3. **线程切换增加开销。** 线程越多，调度开销越大，线程恢复运行时也可能需要重新把数据读进缓存。

**怎么配置**

- 把 `本机训练进程数 × 每进程算子线程数 ≤ 可用 CPU 预算` 当作初始配置，预算取 CPU 亲和性允许的核数和容器配额中的较小值，并给数据加载等其他并发工作留出余量。每进程从 1 个算子线程开始，再按端到端耗时调大。[PyTorch 多进程指南](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html)
- 用 `mp.Process` 或 `mp.spawn` 时，可以在启动前同时设 `OMP_NUM_THREADS=1` 和 `MKL_NUM_THREADS=1`，也可以在每个 worker 开始计算前调用 `torch.set_num_threads(1)`。对 PyTorch 算子内并行，`torch.set_num_threads` 优先于环境变量，`MKL_NUM_THREADS` 优先于 `OMP_NUM_THREADS`。自建的 C++ 仿真线程池需要单独配置。[PyTorch 线程设置说明](https://android.googlesource.com/platform/external/pytorch/%2B/HEAD/docs/source/notes/cpu_threading_torchscript_inference.rst)
- PyTorch 2.2 的 `torchrun` 在每节点启动多个进程、且未设 `OMP_NUM_THREADS` 时，会把它设为 1 并输出提示。启动后仍要核对实际的线程数，例如在每个 worker 里查看 `torch.get_num_threads()`。[PyTorch 2.2 启动器源码](https://github.com/pytorch/pytorch/blob/v2.2.0/torch/distributed/run.py)



---

## 附录 A：缩写速查

| 缩写                | 全称与含义                                                                                            |
| :---------------- | :----------------------------------------------------------------------------------------------- |
| DDP               | DistributedDataParallel，分布式数据并行                                                                  |
| DP                | DataParallel，早期的单进程多线程数据并行                                                                       |
| rank / world size | 进程编号 / 进程总数                                                                                      |
| NCCL              | NVIDIA Collective Communications Library                                                         |
| Gloo              | Meta 开源的集合通信库，PyTorch 的 CPU 后端                                                                   |
| SHM               | Shared Memory，共享内存                                                                               |
| P2P               | Peer-to-Peer，GPU 之间直接读写显存                                                                        |
| CUMEM             | NCCL 日志里 `P2P/CUMEM` 的后缀，表示用 CUDA 的 cuMem 系列接口分配 P2P 缓冲                                          |
| NVL / PIX         | `Pattern` 行里的链路类型：NVLink / 至多经过一个 PCIe 桥                                                         |
| NV2               | `nvidia-smi topo -m` 里“两条 NVLink 绑定”                                                             |
| GIL               | Global Interpreter Lock，Python 全局解释器锁                                                            |
| AMP               | Automatic Mixed Precision，自动混合精度                                                                 |
| PowerSGD          | 一种低秩梯度压缩算法，PyTorch 提供对应的通信钩子                                                                     |
| busbw / algbw     | 总线带宽 / 算法带宽，见 <a href="https://trin9.github.io/communication/collective-communication/">集合通信笔记</a> |

---

## 参考与延伸阅读

- **DDP 设计说明：** PyTorch 官方 [DDP Design Notes](https://pytorch.org/docs/stable/notes/ddp.html)（分桶、重叠、`find_unused_parameters` 的机制）。
- **DDP 教程：** [Getting Started with Distributed Data Parallel](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)。
- **论文：** Li 等，*PyTorch Distributed: Experiences on Accelerating Data Parallel Training*，VLDB 2020（[arXiv 2006.15704](https://arxiv.org/abs/2006.15704)）：DDP 的设计与分桶、重叠的实验。
- **通信钩子：** [DDP Communication Hooks](https://pytorch.org/docs/stable/ddp_comm_hooks.html)（`fp16_compress_hook`、`powerSGD_hook`）。
- **启动器：** [torchrun (Elastic Launch)](https://pytorch.org/docs/stable/elastic/run.html)。
- **后端与原语支持：** [torch.distributed](https://docs.pytorch.org/docs/2.2/distributed.html)（“Backends that come with PyTorch” 表、`monitored_barrier`）。
- **NCCL：** [NCCL 用户指南](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html)（环境变量、调试）。
- **相关笔记：** <a href="https://trin9.github.io/communication/collective-communication/">集合通信</a>、<a href="https://trin9.github.io/communication/ai-cluster-communication/">AI 集群通信全景</a>。
