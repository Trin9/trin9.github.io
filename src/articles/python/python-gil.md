---
title: Python 的 GIL：原理、影响，以及在机器学习与强化学习里的应用
date: 2026-10-14
description: 用线程、进程和 ctypes 实验说明 GIL 如何影响并行，并讨论机器学习与在线推理中的取舍。
tags:
  - Python
  - GIL
  - Concurrency
sourceId: 4050395f57b6569e1a8cd7858ac2b5f70945f35f89fdcf24d0bdb45d84b9ea24
---

---

## 全景：GIL 在一个 Python 程序里管什么

<figure><img src="../../media/python/python-gil/8ec98b85df3c38ef7429.svg" alt="GIL 时间线：谁在执行 Python 字节码" loading="lazy"><figcaption>GIL 时间线：谁在执行 Python 字节码</figcaption></figure>

*图 1　两个线程 A、B 抢同一把 GIL。同一时刻只有一个线程在执行 Python 字节码；到切换点、或持有者进入原生代码、I/O 等待时，GIL 会换手；原生代码和 I/O 等待本身不需要 GIL，可以和别的线程真正并行。示意图，时间不按比例。*

**GIL 只管“执行 Python 字节码”。** 一段代码的时间花在哪里，决定了多线程对它有没有用：花在执行字节码上，线程只能排队；花在不需要 GIL 的地方（I/O 等待、释放 GIL 的原生代码），线程才能并行。

---



## 一、GIL 是什么，为什么存在

### 1. 定义

GIL（Global Interpreter Lock，全局解释器锁）是 CPython 里的一把互斥锁。官方描述：

> “The mechanism used by the CPython interpreter to assure that only one thread executes Python bytecode at a time. This simplifies the CPython implementation by making the object model (including critical built-in types such as `dict`) implicitly safe against concurrent access. Locking the entire interpreter makes it easier for the interpreter to be multi-threaded, at the expense of much of the parallelism afforded by multi-processor machines.”

换句话说，**一把锁罩住整个解释器**：解释器内部（字典、列表、引用计数）不用到处加细粒度的锁；代价是即使有 16 个核，只要线程都在跑 Python 字节码，就得轮流用这一张“通行证”。它是 CPython 的实现细节，不是 Python 语言的要求。

### 2. Python 字节码

CPython 运行一个 `.py` 文件分两步：先把源码**编译成字节码**——给 CPython 虚拟机用的底层指令，存在函数的 code 对象里，也会缓存成 `.pyc`；再由解释器的主循环（C 代码 `ceval.c`）**一条一条取出来执行**。GIL 管的就是“执行这个主循环”的资格。

用标准库 `dis` 能看到字节码。`counter += 1` 这一行是 4 条指令：

```text
LOAD_GLOBAL    counter     # 读出 counter
LOAD_CONST     1
INPLACE_ADD                # 加一（3.11 以后叫 BINARY_OP，道理相同）
STORE_GLOBAL   counter     # 写回 counter
```

再看 `np.sort(a)`：在字节码层面它只是一次函数调用，真正的排序在 NumPy 的 C 函数里，而这个 C 函数排序期间会把 GIL 放掉。所以判断一段代码会不会被 GIL 卡住，要问的是：**时间花在执行字节码上，还是花在一段释放了 GIL 的 C 代码里？** 前者线程只能轮流，后者线程可以真正并行。

### 3. 为什么要有它

CPython 用**引用计数**管理内存：每个对象有一个计数，被引用或释放时加一减一。多个线程同时改同一个计数而没有保护，计数就会错，对象可能被提前释放或永远不释放。给每个对象加锁太贵，所以 CPython 选了一把粗粒度的全局锁。C 扩展也因此好写：只要持有 GIL，就可以放心地操作 Python 对象。

### 4. GIL的保护范围

GIL 保护的是**解释器内部的一致性**（对象模型不会被并发破坏），不是保证代码的线程安全。线程可以在**两条字节码之间**被换下去，而 `counter += 1` 是读、加、写好几条指令。4 个线程各做 200 万次 `counter += 1` **[实测]**：

```python
import threading
N, T = 2_000_000, 4
counter = 0
def work():
    global counter
    for _ in range(N):
        counter += 1                      # 读取、加一、写回：线程可能在中间被切走
ts = [threading.Thread(target=work) for _ in range(T)]
[t.start() for t in ts]; [t.join() for t in ts]
print(f"期望 {N*T:,}  实际 {counter:,}")
```

```text
期望 8,000,000  实际 3,558,534
期望 8,000,000  实际 3,583,517
期望 8,000,000  实际 3,688,275
```

丢了约一半的更新（多次运行在 50%–56% 之间）。所以有 GIL 也要加锁：**需要多个步骤保持一致的操作，仍然要用 `threading.Lock` 或线程安全的队列。**

三个常见的误解：

| 误解              | 事实                                   |
| :-------------- | :----------------------------------- |
| 有 GIL，所以不用加锁    | 不对，复合操作不是原子的（上面丢了约一半）                |
| 有 GIL，所以多线程一定没用 | 不对，I/O 等待和释放 GIL 的原生计算期间，线程可以并行（第三章） |
| 多线程一定比单线程快      | 不对，纯 Python 计算开 8 个线程仍在 1 倍上下（第三章）   |

---

## 二、GIL 工作原理

### 1. 获取与释放

- **按时间片轮换：** 持有 GIL 的线程跑满一个时间片（`sys.getswitchinterval()`，默认 5 ms，实际可能更长）后会被要求让出；让给谁由操作系统决定，解释器没有自己的调度器。
- **主动释放：** **做 I/O 时一定释放**；一部分扩展模块在做计算密集的工作时也会释放。C 扩展用 `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS` 包住“不碰 Python 对象的长时间原生代码”来释放它。
- **重新获取：** 原生线程（不是 Python 创建的线程）想调用 Python，必须先拿到 GIL(（`PyGILState_Ensure()`）。ctypes 的回调就是这样：如果回调在外部 C 代码创建的线程里被调用，ctypes 每次都要为它准备一个临时的 Python 线程状态。

### 2. 需要 GIL的场景

| 代码在做什么                                   | 需要 GIL？   | 8 个线程的吞吐加速比       |
| :--------------------------------------- | :-------- | :---------------- |
| 执行 Python 字节码、访问 list / dict 等 Python 对象 | 需要        | 纯 Python 计算：1.0×  |
| `time.sleep`、读写文件、网络 I/O 的等待             | 等待时释放     | sleep：7.9×        |
| NumPy 大数组的排序                             | 计算期间释放    | 6.3×              |
| ONNX Runtime 的 `session.run`             | 计算期间释放    | 6.4×              |
| `ctypes.CDLL` 调用的 C 函数                   | 调用期间释放    | 5.9×              |
| `ctypes.PyDLL` 调用的 C 函数                  | **不**释放   | 0.9×              |
| 原生线程里回调 Python 函数                        | 每次回调都要重新拿 | 0.07–0.32×（越并发越慢） |

### 3. ctypes 的 `CDLL` 与 `PyDLL`

`ctypes` 是标准库里“不写 C 扩展、直接调用动态库（`.so` / `.dylib` / `.dll`）里的 C 函数”的工具。加载动态库时最常用两个类，区别只在 GIL：

| | 调用 C 函数期间 | 调用结束后 | 用在什么地方 |
| :--- | :--- | :--- | :--- |
| `CDLL` | **释放** GIL | 重新拿回 GIL | 普通 C 函数：只做计算、不碰 Python 对象 |
| `PyDLL` | **不释放** GIL | 检查 Python 的错误标志 | C 函数内部要直接调用 Python C API |

同一个纯计算的 C 函数，用 `CDLL` 加载，多个 Python 线程能真正并行；用 `PyDLL` 加载，线程只能轮流。

---

## 三、GIL 对性能的影响：实测

> **本章要点：** 同样的工作量，纯 Python 计算用线程几乎不扩展，用进程明显扩展；释放 GIL 的操作（NumPy、ONNX Runtime、sleep）线程也能扩展；C 线程反复回调 Python 是最糟的情况。

### 1. 实验设计

“弱扩展”设计：

**每个线程或进程各做一份同样大小的工作**，量总耗时 T(n)。完全并行时 T(n) = T(1)，吞吐加速比 n × T(1) / T(n) = n；被 GIL 串行化时 T(n) ≈ n × T(1)，加速比约为 1。并发数取 1、2、4、8，每个点取 5 次的中位数；整套跑了 4 遍，结果取 4 遍的中位数，括号里是最小到最大。

### 2. 线程与进程

<figure><img src="../../media/python/python-gil/3c1e79f48ca634a6f486.svg" alt="GIL 实验：线程与进程的扩展性" loading="lazy"><figcaption>GIL 实验：线程与进程的扩展性</figcaption></figure>

*图 2　四种工作量在 1、2、4、8 个线程（蓝）或进程（橙）下的吞吐加速比：点是 4 遍实验的中位数，竖线是最小到最大，虚线是理想值。*

| 工作量 | 线程（n = 8） | 进程（n = 8） | 读法 |
| :--- | :--- | :--- | :--- |
| ① 纯 Python 计算 | 1.0×（0.95–1.14） | 5.4×（3.9–6.4） | 线程不扩展，1 到 8 个线程都在 1 倍上下；进程明显扩展 |
| ② NumPy 排序 | 6.3×（5.8–7.5） | 5.0×（4.6–5.8） | 排序在 C 里释放 GIL，线程也能扩展 |
| ③ ONNX Runtime 推理 | 6.4×（6.1–7.3） | 5.2×（2.5–5.4） | 线程共用 1 个会话，扩展良好 |
| ④ sleep（I/O 等待） | 7.9×（7.85–7.93） | 8.0×（7.8–8.1） | 等待期间 GIL 被释放，几乎线性 |

注意 n = 8 时，数字还受机器的核数结构（8 个性能核 + 2 个能效核）以及机器上其他进程的影响，所以低于理想值，而且并发数越高波动越大（见括号里的范围）。

### 3. ctypes 与原生线程

<figure><img src="../../media/python/python-gil/0201cc57b76e27b57470.svg" alt="GIL 实验：谁拿着 GIL，扩展性就差在哪" loading="lazy"><figcaption>GIL 实验：谁拿着 GIL，扩展性就差在哪</figcaption></figure>

*图 3　蓝是“这段代码不需要 GIL”，橙是“需要 GIL”。左：Python 线程调用同一个 C 函数，`CDLL` 释放 GIL，`PyDLL` 不释放。右：C 里起的线程，纯计算可以扩展；每次迭代都回调一个 Python 函数则越并发越慢。*

- **⑤ `CDLL` 与 `PyDLL`：** 同一个 C 函数、同样 8 个 Python 线程，`CDLL` 5.9×，`PyDLL` 0.9×，与文档的描述一致。
- **⑥ 回调陷阱：** C 里起 8 个线程，纯计算 5.9×；每次迭代都**回调一个 Python 函数**，吞吐只剩单线程的 7%–32%。同样每个线程做 100 万次回调：单线程折算下来每次约 0.22–0.27 µs；8 个线程并发时，按“总耗时 ÷ 总回调数”折算，每次回调要 0.83–3.1 µs，也就是每次回调慢了 3–14 倍。机制上，回调进入 Python 要先拿到 GIL，而 ctypes 会为外来线程里的每次回调创建临时的 Python 线程状态。

### 4. 经验法则

| 操作                                               | 多线程有用吗 | 办法                |
| :----------------------------------------------- | :----- | :---------------- |
| 等 I/O（网络、磁盘、sleep）                               | 有用     | 线程或 asyncio       |
| 释放 GIL 的原生库（NumPy、ONNX Runtime、PyTorch 算子等）的大块计算 | 有用     | 线程；注意库自己的线程数      |
| 纯 Python 逻辑                                      | 几乎没用   | 多进程、向量化、搬进原生代码    |
| 原生线程里反复回调 Python                                 | 很糟     | 先准备好数据，再一次性进入原生代码 |

---

## 四、遇到 GIL 瓶颈时的绕开办法

<figure><img src="../../media/python/python-gil/85bbd22d9fba911a6e12.svg" alt="遇到 GIL 瓶颈怎么选" loading="lazy"><figcaption>遇到 GIL 瓶颈怎么选</figcaption></figure>

*图 4　场景决定：时间花在等 I/O、释放 GIL 的原生计算、纯 Python 逻辑还是原生线程回调 Python，决定办法。*

### 1. 多进程

`multiprocessing` 或 `concurrent.futures.ProcessPoolExecutor`：每个进程有自己的解释器和 GIL，真正并行（图 2 的橙线）。代价：
- **序列化：** 进程间传参和返回值要 pickle，大数据会很贵；可以用共享内存（`multiprocessing.shared_memory`）或让各进程自己读数据。
- **内存：** 每个进程一份（模型权重也是一份）。
- **启动方式：** 官方文档说明默认启动方式因平台而异——Windows 与 macOS 默认 `spawn`（macOS 自 3.8 起），除 macOS 外的 POSIX 平台在 3.14 起默认 `forkserver`；`fork` 速度快但 `fork` 一个已经有线程的进程是不安全的。

### 2. 把热点搬进原生代码，并释放 GIL

规则只有一条：**在释放 GIL 的区间里，不能碰 Python 对象，也不能调用 Python 的 C API。** 实现方式有：
- C 扩展里用 `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS` 包住长时间的原生代码；
- `ctypes.CDLL` 调用 C 函数时自动释放；

**最大的陷阱是回调。** 如果原生代码的多个线程在计算中途要“回头问一下 Python”（比如回调一个 Python 函数取参数），每次都要重新拿 GIL，并行就退化成排队（图 3 右）。正确的做法是**数据准备与核心计算分离**：先在 Python 里把原生代码需要的输入全部准备成数组，再**一次性**进入原生代码，让原生线程只做数值计算、不再回头。

```python
# 示意的伪代码：lib、callback、compute_all_params 都没有定义
# 反例：C++ 多线程里，每个对象都回调 Python 取参数 → 每次都要抢 GIL
lib.run(n_objects, callback)               # callback 是 Python 函数

# 正例：Python 先把参数算成数组，一次性传指针进去，调用期间释放 GIL
params = compute_all_params(states)        # numpy 数组，在 Python 里（持有 GIL）算好
lib.run(n_objects, params.ctypes.data_as(ctypes.c_void_p))   # CDLL：C++ 线程只读数组
```

### 3. 其他方式

- **异步 I/O（asyncio）：** 单线程里用协程处理大量 I/O 等待，没有线程切换和 GIL 争用；但它不能让 CPU 计算并行，一个协程里的长计算会卡住整个事件循环。
- **子解释器：** 每个子解释器有自己的 GIL（PEP 684，Python 3.12 起有 C API；3.14 加入 Python 层的 `concurrent.interpreters`），适合相互独立的子任务，生态还很新。
- **自由线程 Python（没有 GIL 的构建）：** 3.13 起提供，3.14 起官方宣布正式支持，但仍是可选的构建。单线程有额外开销（3.14 的说明是约 5%–10%）；没有声明支持自由线程的 C 扩展，导入时会让 GIL 自动重新打开。依赖大量 C 扩展的机器学习生态要等扩展逐个适配。

### 4. 怎么选

| 情况 | 优先考虑 |
| :--- | :--- |
| I/O 等待为主 | 线程或 asyncio |
| 数值计算在释放 GIL 的库里 | 线程（并管好库的线程数） |
| 纯 Python 逻辑，并行度高、数据量不大 | 多进程 |
| 纯 Python 热点，函数小而固定 | 搬进原生代码（C / C++ / Rust / Cython / Numba） |
| 原生线程要用 Python 的结果 | 先准备数据，再进原生；不要回调 |
| 新项目、依赖都支持 | 评估自由线程构建 |

---

## 五、GIL 在机器学习里的使用

> **本章要点：** 深度学习框架的计算大多在 C++ 里。GIL 主要影响多线程驱动多卡训练，以及用 Python 执行的数据加载和推理前处理。

### 1. 训练：多进程与数据加载

- **DDP 而不是 DataParallel：** `DataParallel` 用多线程驱动多卡，DDP 每卡一个进程；PyTorch 文档推荐 DDP，理由之一就是避开 GIL 的开销 。
- **数据加载用多进程：**  `DataLoader` 把 `num_workers` 设为正整数就打开多进程加载；文档给出的理由是：**在一个 Python 进程内，GIL 阻止在线程间真正并行地执行 Python 代码**，用多进程是为了避免数据加载阻塞计算。
- 改用 CPU 多进程训练后，按 CPU 预算设置各进程的算子线程数，避免超订（见 <a href="https://trin9.github.io/pytorch/pytorch-ddp/#4-cpu-ddp-%E7%9A%84%E7%BA%BF%E7%A8%8B%E8%B6%85%E8%AE%A2">DDP 笔记</a>）。

### 2. 推理服务：进程、线程与健康检查

Python 推理服务通常由 Gunicorn 这样的服务器托管，有两个配置：`workers`（进程数）和 `threads`（每个进程的线程数）。官方设计文档的要点 ：

- 同步 worker 一次处理一个请求；`gthread` 是“每个 worker 进程里一个线程池”的线程化 worker；
- 线程共享内存（占用比多开 worker 更小），而 worker 之间**隔离故障**；
- worker 数不要按客户端数量来配，通常 4–12 个 worker 就能应付很大的流量，经验公式是 `(2 × CPU 核数) + 1`，太多反而浪费资源、降低吞吐。

把这套配置放到 GIL 下理解：**进程数决定能同时执行多少份 Python 代码**；线程数只在请求有大量等待（I/O）时有用。一个请求里，Python 前处理持有 GIL，模型计算（ONNX Runtime、PyTorch 等）释放 GIL：前处理占大头时，线程再多也只是排队；模型计算占大头时，线程才能并行。配置思路：

1. **先分段计时**：前处理、模型计算、后处理各占多少。
2. **进程数按核预算配**，线程数给 I/O 并发留余量，不要追求大。
3. **显式设置推理引擎的线程数**（如 ONNX Runtime 的 `intra_op_num_threads`），别让它默认开满核。
4. **前处理批量化、向量化**：逐样本的 Python 循环（比如每条样本单独建一次 DataFrame）既慢，又一直占着 GIL，把别的线程挡在外面。
5. **健康检查与推理共用线程和进程时，忙的时候检查也可能排队。** 健康检查（如 Kubernetes 的 readiness 探针请求 `/ping`）和推理由同一个线程池处理时，服务一忙，它会遇到两层等待：线程全被推理占满时，它在**线程池队列**里等，可以等到秒级；拿到线程后，执行它的 Python 代码还要**抢 GIL**，通常只有毫秒到几十毫秒。实测中正是出现了这样一种情况：线程池没满时，即使 CPU 已经用满，健康检查也只要几毫秒；线程池满了，就要等 3 秒左右，远超探针常见的 1 秒超时。办法是让健康检查不走推理的线程池（例如由单独的进程应答），同时限制每个实例接收的在途请求数，让多余的请求在实例外面排队。

### 3. 排查工具方法

| 工具 / 方法 | 看什么 |
| :--- | :--- |
| 分段计时 | 前处理 / 模型计算 / 后处理各占多少；原生库那一段占比小，就别指望换更快的模型来提速 |
| `py-spy dump --pid <PID>` | 每个线程当前的调用栈；多个线程都停在 Python 代码里（不是在 I/O 等待里），往往是在等 GIL |
| `py-spy record --gil` | 只统计持有 GIL 的线程，看 GIL 被谁占着 |
| CPU 利用率 | 多线程执行 Python 代码时，进程整体只用到约 1 个核，可以结合调用栈检查是否受 GIL 限制 |

py-spy 可以在不重启、不改代码的情况下观察运行中的 Python 程序。

---

## 六、GIL 在强化学习里的使用

<figure><img src="../../media/python/python-gil/c827943918e62fcc7803.svg" alt="强化学习里的 GIL：环境交互的四种组织方式" loading="lazy"><figcaption>强化学习里的 GIL：环境交互的四种组织方式</figcaption></figure>

*图 5　（a）单进程串行；（b）向量化子进程环境；（c）actor–learner 分离；（d）环境本身是原生代码。*

### 1. 环境瓶颈

PPO 这类算法每轮先收集一批轨迹（反复调用 `env.step`），再用这批数据更新策略。策略网络的前向在原生库里，能释放 GIL；但如果 `env.step` 是 Python 代码，它就只能一次执行一个，环境越慢，学习越要等。奖励计算、状态预处理如果是 Python 逐步执行，也一样。

这里要分清一点：**受不受 GIL 限制，取决于环境的代码是什么，而不是“单进程还是多进程”。** 环境是 Python 写的，在一个进程里开 N 个线程各跑一个环境，`env.step` 都要拿 GIL，只能轮流；环境是原生代码、调用期间释放 GIL，同样一个进程，多个线程就能真正并行。

### 2. 四种组织方式

| 架构 | 做法 | 代表实现 | 代价 |
| :--- | :--- | :--- | :--- |
| （a）单进程串行 | 环境与策略在同一个进程，交替执行 | 最简单的实现 | 环境慢就拖累整体；环境是 Python 时，多开线程跑环境也只能轮流 |
| （b）向量化子进程环境 | 每个环境一个子进程，主进程批量地发动作、收观测 | Gymnasium `AsyncVectorEnv`、SB3 `SubprocVecEnv` | 进程间通信；环境很简单时开销大于收益 |
| （c）actor–learner 分离 | 多个 actor 各自采样，learner 集中学习，定期同步权重 | IMPALA、SEED RL | 策略有滞后，要做 off-policy 修正 |
| （d）环境用原生代码 | 环境本身是 C++，线程在原生层并行，Python 只做批量接口 | EnvPool；自研 C++ 仿真内核 | 要写原生代码；回调 Python 会重新引入 GIL 争用 |

### 3. 选择方法

- **`env.step` 耗时很短，采样时间主要花在策略网络的前向计算上**：可以先用（a）。拆出环境子进程能省下的时间有限，还会增加进程间通信开销。
- **环境是 Python 写的、计算较重**：（b）最直接。
- **规模大、环境要上千个、多机**：（c）。
- **环境可以原生化**：（d）收益最大；自己写原生内核时务必遵守“数据准备与计算分离、不在原生线程里回调 Python”（第四章）。

---

## 七、实测场景与经验

> **本章要点：** 仿真内核在设计时避开了原生线程回调 Python 的 GIL 争用，在线推理则通过批量编码减少了持有 GIL 的前处理耗时。

### 1. 场景 A：强化学习的仿真内核——把计算搬进 C++，但不让 C++ 回调 Python

- **问题：** 每个训练步要对上万个对象各向前推演若干天，纯 Python 一步约 10 秒，是训练里最大的一块。改写成多线程 C++ 内核时，推演要用的“决策参数”由 Python 里的策略算出来，怎么交给 C++？
- **原因：** 最直接的做法是让 C++ 线程回调 Python 取参数，但每次回调都要拿 GIL，多核并行会退化成排队（第三章 ⑥）。
- **做法：** 数据准备与核心计算分离：Python 先把所有对象的参数算好写进数组，再用 `ctypes.CDLL` 一次性调用 C++，C++ 线程只做数值计算。
- **效果：** 一个推演步快了约 95 倍：约 12.8 倍来自“用 C++ 重写”本身，多线程再约 7.5 倍。

### 2. 场景 B：在线模型推理服务——时间花在持有 GIL 的 Python 前处理上

- **问题：** 一个 Python 推理服务（每个实例 3 个进程 × 每进程 10 个线程，3 核），模型计算用 ONNX Runtime。延迟偏高；一次流量高峰里，实例的健康检查接连超时，实例被一个个摘掉，网关找不到可用实例，返回 503。
- **原因：** 分段计时发现，模型计算只占一次请求的约 7.5%，约 92% 是 Python 前处理（每条样本单独建 pandas DataFrame、逐列映射），执行时持有 GIL。健康检查和推理共用一个线程池。测试中，线程全被推理占满时，健康检查要在队列里等几秒，远超 1 秒的探针超时；事故里的探针超时与这个机制一致。
- **做法与效果：** 把一个批里逐样本的类别编码合并成一次（输出逐元素不变），单实例 p95 降到原来的约六分之一到四分之一，可承接的请求速率从 5.5 提到 9 req/s。

### 3. 检查清单

- **先量再改。** 分段计时，确认持有 GIL 的那一段到底占多少。
- **线程数是要管的资源。** 推理引擎线程、数值库线程、HTTP 线程、进程数，要放在同一个 CPU 预算里一起配。
- **不要在原生线程里回调 Python。**
- **健康检查不要和业务请求排同一个队。**
- **说“GIL 排队”之前要有证据**：用分段计时、线程池埋点或 `py-spy` 看一眼，否则只能写成推断。

---

## 参考与延伸阅读

- **Python 文档：** [术语表：global interpreter lock](https://docs.python.org/3/glossary.html)；[threading](https://docs.python.org/3/library/threading.html)；[sys.setswitchinterval](https://docs.python.org/3/library/sys.html#sys.setswitchinterval)；[ctypes](https://docs.python.org/3/library/ctypes.html)；[C API：线程状态与 GIL](https://docs.python.org/3/c-api/threads.html)；[multiprocessing](https://docs.python.org/3/library/multiprocessing.html)；[dis](https://docs.python.org/3/library/dis.html)。
- **子解释器与自由线程：** [PEP 684](https://peps.python.org/pep-0684/)；[PEP 734](https://peps.python.org/pep-0734/)；[PEP 703](https://peps.python.org/pep-0703/)；[PEP 779](https://peps.python.org/pep-0779/)；[自由线程 HOWTO](https://docs.python.org/3/howto/free-threading-python.html)；[Python 3.14 新特性](https://docs.python.org/3/whatsnew/3.14.html)。
- **PyTorch：** [CUDA semantics：DDP 与 DataParallel](https://docs.pytorch.org/docs/2.2/notes/cuda.html)；[torch.utils.data：多进程加载](https://docs.pytorch.org/docs/2.2/data.html)。
- **服务、探针与网关：** [Gunicorn 设计说明](https://gunicorn.org/design/)；[Kubernetes：配置存活、就绪和启动探针](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/)；[Envoy 访问日志的响应标志](https://www.envoyproxy.io/docs/envoy/latest/configuration/observability/access_log/usage)。
- **强化学习：** [Gymnasium 向量化环境](https://gymnasium.farama.org/api/vector/)；[Stable-Baselines3 向量化环境](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html)；[EnvPool](https://github.com/sail-sg/envpool)；[IMPALA](https://arxiv.org/abs/1802.01561)；[SEED RL](https://arxiv.org/abs/1910.06591)。
- **排查工具：** [py-spy](https://github.com/benfred/py-spy)。
- **相关笔记：** <a href="https://trin9.github.io/inference/onnx-and-onnx-runtime/">ONNX 笔记</a>。
