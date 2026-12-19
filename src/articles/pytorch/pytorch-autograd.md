---
title: PyTorch 自动求导机制：从 loss.backward() 到参数梯度
date: 2026-08-09
description: 从一个可以手算的线性模型出发，理解自动微分、动态计算图、链式法则与反向传播，深入 Autograd 的梯度管理和执行机制，并辨析
  PyTorch 训练图与 ONNX 模型图的关系。
tags:
  - PyTorch
  - Autograd
  - 计算图
  - ONNX
sourceId: 07a4060ac970a12c6f880daa3761f365ddcb9f85e96ea0783f620580aa487a09
---

在 PyTorch 中，训练一个神经网络时，反向传播通常只需要一行代码：

```python
loss.backward()
```

这行代码执行完之后，模型参数原本为空的 `.grad` 属性就可能有了数值。即使 `forward()` 中没有写任何求导公式，PyTorch 也能根据损失函数计算出每个参与训练的参数的梯度。

它是如何做到的？

这个问题背后涉及两个相互关联的概念：**自动微分（Automatic Differentiation，AD）** 与**计算图（Computational Graph）**。自动微分提供计算导数的方法，计算图则组织运算及其依赖关系，使框架能够沿着这些关系完成反向传播。

本文从一个可以手算的线性模型出发，逐步理解 PyTorch 如何记录前向计算中的求导依赖、如何利用链式法则计算梯度，以及 Autograd Engine 如何执行反向传播。最后，再从训练和推理的角度，讨论 PyTorch Autograd 图与 ONNX 计算图之间的关系。

下文主要讨论 PyTorch 2.x 的 **eager 执行模式及反向模式自动微分**，不展开 `torch.compile` 等编译执行机制。示例均以实数张量为主；内部反向节点名称和源码组织可能随版本与算子实现变化。

> PyTorch 的 **Eager 模式（即时执行模式 / 动态图模式）** 是 PyTorch 的默认运行方式。它的核心特点是：**写一行代码，立刻执行一行计算，并马上返回结果。** 这种模式对模型开发调试来说非常方便。与之相对的是Graph 模式（静态图 / 如 `torch.compile`），会先把代码编译成完整的计算图，再统一执行。


## 1. 从一次完整的模型训练说起

### 1.1 模型定义、前向计算与训练循环

使用 PyTorch 搭建模型，通常需要完成三个层面的工作：

| 层面   | 对应代码         | 职责                                                                   |
| ---- | ------------ | -------------------------------------------------------------------- |
| 模型定义 | `__init__()` | 定义和注册子模块、参数及必要的缓冲区（buffer），例如 `nn.Linear`、`nn.Embedding`             |
| 前向计算 | `forward()`  | 描述输入`x`如何经过各个层、激活函数及张量运算（比如维度变换`.view`），最终得到模型输出                     |
| 模型训练 | 训练循环         | 根据模型输出计算损失，执行反向传播，用 `loss.backward()` 算梯度，再用 `optimizer.step()` 更新参数 |

`__init__()` 中注册的模块和参数是模型相对持久的状态，而 `forward()` 描述的是一次实际计算。激活函数、张量的形状变换、四则运算等没有独立可训练参数的操作，也可以直接写在 `forward()` 中。

通常使用 `model(x)` 调用模型，而不是直接调用 `model.forward(x)`。前者通过 `nn.Module` 的调用机制执行 `forward()`，并处理相关的 hook 等逻辑。

在 eager 模式下，定义好模型并不意味着已经构建好了一张固定的 Autograd 反向图。随后真正运行模型时，Autograd 才会根据实际执行的可微运算建立求导依赖。

一次常规训练迭代的流程如下。

<figure><img src="../../media/pytorch/pytorch-autograd/765b795683656ab98bbd.svg" alt="PyTorch 模型定义与一次完整的训练迭代" loading="lazy" style="max-width:min(100%, 610px)"><figcaption>PyTorch 模型定义与一次完整的训练迭代</figcaption></figure>

这里需要区分几个操作：

- `model(x)` 计算预测结果，并在需要时记录求导依赖。
- `loss.backward()` 根据损失与参数之间的依赖关系计算梯度，通常将结果累积到相关叶子张量的 `.grad` 中。
- `optimizer.step()` 根据梯度和具体优化算法更新参数。
- `optimizer.zero_grad()` 清理该优化器管理的参数中已有的梯度，为新的梯度累积阶段做准备。

**反向传播负责计算梯度，优化器负责更新参数。** 这两件事在 PyTorch 中可以独立进行。

### 1.2 用一个线性模型跑通训练过程

为了把注意力集中在自动求导机制上，先不考虑复杂的网络结构，而是使用一个只有权重 $w$ 和偏置 $b$ 的线性模型：

$$
y=wx+b
$$

采用均方误差（Mean Squared Error，MSE）作为损失函数。设初始权重为 $2$，偏置为 $1$，输入为 $3$，目标值为 $5$，学习率为 $0.1$。

```python
import torch
from torch import nn

model = nn.Linear(1, 1)

# 初始化参数，不把初始化操作记录到反向图中
with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

x = torch.tensor([[3.0]])
target = torch.tensor([[5.0]])
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 1. 清理梯度
optimizer.zero_grad(set_to_none=True)

# 2. 前向计算
prediction = model(x)
loss = (prediction - target).square().mean()

assert model.weight.grad is None
assert prediction.item() == 7.0
assert loss.item() == 4.0

# 3. 反向传播
loss.backward()

assert model.weight.grad.item() == 12.0
assert model.bias.grad.item() == 4.0
assert x.grad is None

# 4. 更新参数
optimizer.step()

torch.testing.assert_close(model.weight, torch.tensor([[0.8]]))
torch.testing.assert_close(model.bias, torch.tensor([0.6]))
```

`nn.Linear` 持有的 `weight` 和 `bias` 都是注册在模块中的 `nn.Parameter`，默认设置了 `requires_grad=True`。因此，在普通梯度模式下执行前向计算时，PyTorch 会跟踪与这些参数有关的可微运算。

这一步训练中，预测值为 $7$，损失为 $4$，最终得到的权重梯度和偏置梯度分别为 $12$ 和 $4$。随后 SGD 执行更新：

$$
\begin{aligned}
w_{\text{new}} &= 2 - 0.1\times12=0.8\\
b_{\text{new}} &= 1 - 0.1\times4=0.6
\end{aligned}
$$

现在的问题变成了：PyTorch 是怎样从损失 $4$ 得到两个参数梯度的？

## 2. 自动微分与反向传播的基本原理

### 2.1 什么是自动微分

在计算机程序中，常见的求导方法有三类。

| 方法 | 基本思想 | 特点 |
| --- | --- | --- |
| 数值微分（Numerical Differentiation） | 通过输入扰动与输出变化近似计算导数，例如有限差分 | 易于实现，但涉及截断误差和浮点舍入误差 |
| 符号微分（Symbolic Differentiation） | 利用数学规则推导导数表达式 | 可以得到解析表达式，但复杂问题中表达式可能迅速膨胀 |
| 自动微分（Automatic Differentiation） | 将程序中的计算拆分为基本运算，组合各运算的局部导数 | 无需手工求出完整导数表达式；在浮点精度范围内按链式法则计算导数 |

自动微分的关键并不是让框架直接推导出整个神经网络的求导公式，而是为基本运算提供局部求导规则。当这些运算组合成复杂函数时，再通过链式法则组合这些规则。

自动微分有两种基本模式：

- **前向模式（Forward-mode AD）**：从输入沿前向计算方向传播切向量，适合输入维度较小、需要计算相应方向导数的情况。
- **反向模式（Reverse-mode AD）**：从输出沿反向依赖传播梯度，适合输入或参数维度很大，而输出维度很小的情况。

一个神经网络可能包含数百万甚至数十亿个参数，但训练时需要优化的通常是一个标量损失。反向模式可以从这个标量出发，通过一次反向传播得到大量参数的梯度。因此，现代神经网络训练普遍采用反向模式自动微分。

PyTorch 中常用的 `loss.backward()` 就是这种计算方式。PyTorch 也支持前向模式自动微分，不过它不是本文讨论的重点。

### 2.2 计算图与链式法则 

所谓计算图，本质上是将计算过程及其依赖关系表示为图结构。以刚才的线性模型为例，将损失计算拆分成三个步骤：

$$
\begin{aligned}
y &= wx+b\\
r &= y-t\\
L &= r^2
\end{aligned}
$$

其中 $t$ 为目标值。本例只有一个误差元素，因此代码中的 `mean()` 不改变这里的数值与梯度。对于一般的多元素 MSE，均值运算还需要将梯度按参与求平均的元素数进行缩放。

前向传播根据已知输入和参数计算数值；反向传播则利用链式法则计算损失对各个中间量和参数的导数。

<figure><img src="../../media/pytorch/pytorch-autograd/b90fae7e4bfeb903e381.svg" alt="同一个线性模型的前向数值计算与反向梯度传播" loading="lazy" style="max-width:min(100%, 610px)"><figcaption>同一个线性模型的前向数值计算与反向梯度传播</figcaption></figure>

上面的图把前向和反向放在一起看。如果想跟着每一步运算走，可以把同一个例子再展开。在下面两张图里，`y_pred` 就是 $y$，`y_true` 就是目标值 $t$，`diff` 就是误差 $r$。图里的 `grad=True/False` 指的是 `requires_grad`。



**前向传播：数值从上往下流。** 权重 `w` 和输入 `x` 先做乘法，再加上偏置 `b` 得到预测值。预测值减去真实标签，最后对误差求平方。

```text
  [w] (权重参数, grad=True)      [x] (输入数据, grad=False)
    \                            /
     \                          /
      -----> ( * 乘法操作 ) <-----
                  |
                  v
             [w*x] (中间张量1)       [b] (偏置参数, grad=True)
                  \                  /
                   \                /
                    -> ( + 加法操作) <-
                             |
                             v
                        [y_pred] (预测值张量)     [y_true] (真实标签, grad=False)
                             \                    /
                              \                  /
                               -> ( - 减法操作) <-
                                        |
                                        v
                               [y_pred - y_true] (中间张量2: 误差diff)
                                        |
                                        v
                                 ( ^2 平方操作 )
                                        |
                                        v
                                     [ Loss ] (最终的标量张量)
```

**反向传播：梯度从下往上传。** 从 `Loss` 的初始梯度 `1.0` 出发，遇到平方就乘以 `2 * diff`。回到加法时，传给 `b` 的梯度累积到 `b.grad`。沿着 `w*x` 继续往回走，还要乘一次输入 `x`，才得到 `w.grad`。

```text
【目标：把底部的梯度 1.0 传给顶部的 w 和 b】

  [w的梯度: 最终累积]            (不需要算x的梯度)
    ^                            ^
    | (链式法则: 乘以x的值)        |
     ----- ( * 乘法的反向传播 ) -----
                  ^
                  |
            [传给 w*x 的梯度]          [b的梯度: 最终累积]
                  ^                  ^
                  | (链式法则: 乘以1)  | (链式法则: 乘以1)
                   --- ( + 加法的反向传播) ---
                             ^
                             |
                      [传给 y_pred 的梯度]       (不需要算y_true梯度)
                             ^                    ^
                             |                    |
                              --- ( - 减法的反向传播) ---
                                        ^
                                        |
                            [传给 diff 的梯度]
                                        ^
                                        | (链式法则: 2 * diff)
                                 ( ^2 平方的反向传播 )
                                        ^
                                        |
                   【起点】[ Loss 的初始梯度: 1.0 ]
```

### 2.3 手动推导参数梯度

将前向计算结果代入公式：

$$
y=2\times3+1=7,\qquad r=7-5=2,\qquad L=2^2=4
$$

反向传播从损失本身出发。

**第一步：确定反向传播的起点。**

$$
\frac{\partial L}{\partial L}=1
$$

**第二步：将梯度传播到误差 $r$ 和预测值 $y$。**

$$
\frac{\partial L}{\partial r}=2r=4
$$

由于 $r=y-t$，有 $\partial r/\partial y=1$，因此：

$$
\frac{\partial L}{\partial y}
=\frac{\partial L}{\partial r}\frac{\partial r}{\partial y}=4
$$

**第三步：继续计算权重和偏置的梯度。**

$$
\begin{aligned}
\frac{\partial L}{\partial w}
&=\frac{\partial L}{\partial y}\frac{\partial y}{\partial w}=4\times x=12\\[6pt]
\frac{\partial L}{\partial b}
&=\frac{\partial L}{\partial y}\frac{\partial y}{\partial b}=4\times1=4
\end{aligned}
$$

偏置可以这样理解。如果把输入想象成多了一维，这一维固定为 $1$，它的系数就是偏置 $b$。于是 $wx+b$ 可以看成 $wx+b\times1$。回到上面的反向计算，$b$ 收到预测值传回来的梯度 $4$，再乘以这一个固定的 $1$。

这与第一节中 `model.weight.grad` 和 `model.bias.grad` 的结果完全一致。

可以看到，整个反向传播过程并不需要事先展开 $L=(wx+b-t)^2$ 对参数的完整求导表达式。每个运算只需要知道自己的局部求导规则，以及后续计算传回来的梯度。

在深度神经网络中，虽然模型规模和计算路径复杂得多，但基本原理并没有改变。

## 3. PyTorch 实际记录了什么

### 3.1 前向计算图与 Autograd 反向图

上一节使用的是为了理解数学关系而画出的计算图：它描述了乘法、加法、减法和平方运算之间的依赖。

在 PyTorch eager 模式的具体实现中，Autograd 在前向执行可微运算时，会按需建立由反向计算节点（`Node`）组成的依赖图。它不仅需要知道某个运算的输出值，还需要记录今后如何对该运算求导、梯度应当传递给哪些节点，以及求导时需要使用哪些前向信息。

因此，PyTorch Autograd 图并不是简单地保存一份前向算子执行日志，而是服务于反向传播的运行时结构。相关张量上的 `grad_fn` 属性可以作为访问这些反向节点的入口。

例如：

```python
import torch

w = torch.tensor(2.0, requires_grad=True)
x = torch.tensor(3.0)

z = w * x
y = z + 1

print(z.grad_fn)  # 通常为 MulBackward0
print(y.grad_fn)  # 通常为 AddBackward0
```

`z` 是乘法的结果，因此关联一个能够执行乘法反向规则的节点；`y` 关联加法的反向节点，并通过反向边与 `z` 关联的节点相连。

当某个运算有多个输入时，反向节点可以连接多个求导依赖；当同一个输入参与多条计算路径时，反向传播还需要处理梯度的汇合。

在普通梯度模式下，对于具有自动求导支持的可微运算，如果至少有一个相关输入需要梯度，Autograd 就可以为输出建立求导历史。比较、取整为整数类型等不可微操作则不能简单地按这一规则推断其输出一定存在 `grad_fn`。

### 3.2 如何观察实际的反向计算图

回到第一节的 `nn.Linear` 示例。`loss.grad_fn` 指向损失张量对应的反向节点，节点的 `next_functions` 提供反向传播所连接的后续节点及其输入槽位。我们可以在执行 `loss.backward()` **之前**遍历这些连接。

```python
def show_backward_graph(node, indent="", seen=None):
    if seen is None:
        seen = set()
    if node is None:
        return

    print(indent + type(node).__name__)
    if node in seen:
        return
    seen.add(node)

    for next_node, input_nr in node.next_functions:
        if next_node is not None:
            show_backward_graph(next_node, indent + "  ", seen)


# 使用第一节中完成前向计算、尚未反向传播的 loss
show_backward_graph(loss.grad_fn)
```

对于二维输入的 `nn.Linear` 和本文的损失表达式，一种典型的节点关系如下。`MeanBackward0`、`PowBackward0` 等名称用于说明实现结构，并不是稳定的公共 API。

<figure><img src="../../media/pytorch/pytorch-autograd/7ec5cd5d3be112d1c24a.svg" alt="nn.Linear 示例中的典型 Autograd 反向节点关系" loading="lazy" style="max-width:min(100%, 510px)"><figcaption>nn.Linear 示例中的典型 Autograd 反向节点关系</figcaption></figure>

这张图可以分成三部分理解：

- 从 `loss.grad_fn` 开始，沿着 `next_functions` 可以找到反向计算涉及的节点。
- `MeanBackward0`、`PowBackward0` 等节点分别负责执行自身对应的局部反向规则。
- 图的末端存在与需要梯度的叶子张量关联的 `AccumulateGrad` 节点，它负责将梯度贡献累积到这些张量的 `.grad` 中。

图中省略了不需要继续求导的连接。实际 `next_functions` 中也可能出现 `None`，例如指向不需要梯度的输入的空边；这并不意味着该输入的数值在梯度计算中一定用不到。

### 3.3 为什么称它为动态计算图

PyTorch eager 模式下的 Autograd 图，是随着实际运算的执行而建立的。例如：

```python
import torch


def f(x, use_square):
    if use_square:
        return x.square()
    return x * 3


x = torch.tensor(2.0, requires_grad=True)

for flag in (True, False):
    x.grad = None
    y = f(x, flag)
    print(type(y.grad_fn).__name__)
    y.backward()
    print(x.grad.item())  # 分别为 4.0 和 3.0
```

第一次执行 `f()` 时，实际发生的是平方运算；第二次执行则只有乘法。Autograd 依据当次运行路径建立不同的反向依赖图，而不需要在定义 `f()` 时把两个分支预先组合成一张固定的反向图。

这种编程方式允许使用普通的 Python 控制流。这里的“动态”主要指**计算依赖是在运行时形成的**，而不是指输入张量的 Shape 能否变化。

### 3.4 叶子张量、非叶子张量与梯度存储

`requires_grad`、`grad_fn`、`is_leaf` 和 `.grad` 都与自动求导有关，但它们回答的是不同的问题。

| 属性 | 含义 |
| --- | --- |
| `requires_grad` | 张量是否参与反向模式求导的跟踪 |
| `grad_fn` | 对于由受跟踪运算产生的张量，指向产生它的反向节点 |
| `is_leaf` | 张量是否为叶子张量；需要梯度的用户创建张量通常是叶子 |
| `.grad` | 已累积或显式保留的梯度；它不是求导关系本身 |

对于需要梯度的张量，通常将用户创建的 `nn.Parameter` 或 `torch.tensor(..., requires_grad=True)` 称为叶子张量。由这些张量通过可微运算产生、且具有求导历史的结果通常是非叶子张量。不需要梯度的张量按 PyTorch 的约定也属于叶子张量，但默认不会被自动累积梯度。

```python
import torch

w = torch.tensor(2.0, requires_grad=True)
y = w * 3.0
loss = (y - 4.0).square()

assert w.is_leaf and w.grad_fn is None
assert not y.is_leaf and y.grad_fn is not None

# 调试时显式保留非叶子张量的梯度
y.retain_grad()
loss.backward()

assert w.grad.item() == 12.0
assert y.grad.item() == 4.0
```

反向传播必须计算中间张量对应的梯度，才能把梯度逐步传到参数。但是，普通训练通常只需要保留叶子参数的梯度，因此默认不将每一个非叶子张量的梯度持久化到 `.grad` 中。

如果需要分析某一层输出的梯度，可以在反向传播之前调用 `retain_grad()`，或使用相应的梯度 hook。

### 3.5 保存反向传播所需的张量

再看一下线性模型的反向公式：

$$
\frac{\partial L}{\partial w}=\frac{\partial L}{\partial y}\cdot x
$$

这里有一个容易忽略的细节：即使输入 `x.requires_grad=False`，也仍然需要知道输入的数值，才能计算权重的梯度。

同样，对于平方运算 $z=r^2$，反向规则需要 $r$ 的数值来计算局部导数 $2r$。

因此，Autograd 通常会在前向执行期间按需保存反向传播所使用的张量或其他信息（saved tensors）。它不是无条件保存所有前向输出，而是根据算子的反向规则决定需要保留什么。

这也解释了训练与纯推理之间的一项重要差异：**训练必须为后续反向传播保留必要的中间状态，而纯推理通常不必维护这些求导状态。** 对于层数较多、序列较长的神经网络，这些被保存的激活可能占据大量显存。

除了激活，训练显存通常还包括模型参数、梯度、优化器状态及运行时临时缓冲区。激活检查点（activation checkpointing）等技术正是利用重新执行部分前向计算的方式，减少所需保存的激活，以计算开销换取内存空间。

## 4. 梯度究竟如何计算与累积

### 4.1 同一次反向传播：多条路径汇合

神经网络不一定是简单的串行结构。同一个张量可能被多个运算使用，例如残差连接、共享参数以及分支计算等。

考虑函数：

$$
f(w)=w^2+w,\qquad w=2
$$

权重 $w$ 通过两个分支参与输出计算。按照链式法则，最终梯度为各条路径贡献的总和：

$$
\frac{\partial f}{\partial w}=2w+1=5
$$

<figure><img src="../../media/pytorch/pytorch-autograd/151d4809373a8333f8b0.svg" alt="同一个参数经过多条计算路径时，梯度贡献在反向传播中汇合" loading="lazy" style="max-width:min(100%, 530px)"><figcaption>同一个参数经过多条计算路径时，梯度贡献在反向传播中汇合</figcaption></figure>

```python
import torch

w = torch.tensor(2.0, requires_grad=True)
loss = w.square() + w
loss.backward()

assert w.grad.item() == 5.0
```

这里的梯度相加是计算图中的数学要求：由于参数参与了多条前向计算路径，必须把各路径的梯度贡献全部计入。

### 4.2 多次反向传播：`.grad` 中的累积

除了同一张计算图中的梯度汇合，PyTorch 默认还会将不同次反向调用产生的参数梯度累积到已有的 `.grad` 中。

```python
import torch

w = torch.tensor(2.0, requires_grad=True)

w.square().backward()
assert w.grad.item() == 4.0

# 重新执行前向，构建新的反向图；不清理原有梯度
w.square().backward()
assert w.grad.item() == 8.0

# 清理梯度后再进行一次前向和反向
w.grad = None
w.square().backward()
assert w.grad.item() == 4.0
```

这个例子与前一节的多路径汇合不同：这里执行了多次独立的反向传播，只是没有在每次反向之前清除旧梯度。

通常在一次优化迭代开始时调用 `optimizer.zero_grad(set_to_none=True)`。它将优化器管理的参数梯度置为 `None`，与填入全零张量略有区别。例如，某个参数在本轮未收到梯度时，`None` 可以让常见优化器跳过对应参数的更新。

不过，这种累积行为有时正是我们想要的。在梯度累积（Gradient Accumulation）训练中，可以把一个较大的 batch 拆分成多个 micro-batch，进行多次前向和反向传播，最后再统一执行 `optimizer.step()`。若各 micro-batch 大小相同且损失使用均值归约，可以将每个 micro-batch 的损失除以累积步数；大小不同时则需要根据有效样本或损失元素数正确加权，才能与整体 batch 的平均损失保持一致。

### 4.3 非标量输出与向量–雅可比积（VJP）

此前的 `loss` 都是只有一个实数元素的张量，可以省略 `backward()` 的 `gradient` 参数，由 PyTorch 隐式提供初始梯度 $1$：

$$
\frac{\partial L}{\partial L}=1
$$

但如果输出含有多个元素，应当从什么梯度开始反向传播？

例如：

$$
x=\begin{bmatrix}2\\3\end{bmatrix},\qquad
y=f(x)=x^2=\begin{bmatrix}4\\9\end{bmatrix}
$$

这里 $y$ 有两个输出分量。为了从多维输出反向传播，需要提供上游梯度 $v$，其形状与 $y$ 一致。设：

$$
v=\begin{bmatrix}1\\2\end{bmatrix}
$$

这等价于构造一个标量目标 $L=y_1+2y_2$，再对 $x$ 求导。

```python
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)
v = torch.tensor([1.0, 2.0])

x.square().backward(gradient=v)
torch.testing.assert_close(x.grad, torch.tensor([4.0, 12.0]))

# 验证它等价于对加权标量输出求导
x.grad = None
(x.square() * v).sum().backward()
torch.testing.assert_close(x.grad, torch.tensor([4.0, 12.0]))
```

从数学角度看，若 $y=f(x)$ 是一个从 $n$ 维输入到 $m$ 维输出的函数，其雅可比矩阵（Jacobian）定义为：

$$
J_{ij}=\frac{\partial y_i}{\partial x_j},\qquad J\in\mathbb{R}^{m\times n}
$$

若上游梯度写为列向量 $v=\nabla_y L$，根据链式法则有：

$$
\nabla_x L=J^{\mathsf T}v
$$

采用行向量表示则为 $v^{\mathsf T}J$，这就是向量–雅可比积（Vector-Jacobian Product，VJP）。两种写法只是向量排列约定不同。

在刚才的平方运算中，雅可比矩阵是：

$$
J=\begin{bmatrix}4 & 0\\0 & 6\end{bmatrix}
$$

因此：

$$
J^{\mathsf T}v=\begin{bmatrix}4 & 0\\0 & 6\end{bmatrix}\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}4\\12\end{bmatrix}
$$

然而，实际的平方反向规则只需计算 `2 * x * v`，无须构造完整的雅可比矩阵。对于更一般的网络，每个反向节点依次计算局部 VJP，并将结果传播给前面的节点。

这也是反向模式能够高效处理大量模型参数的原因之一。平常采用标量 MSE 或交叉熵损失时，损失自身的反向规则会产生模型输出所收到的梯度，训练代码只需从标量损失调用 `backward()`。

### 4.4 `backward()` 与 `torch.autograd.grad()`

PyTorch 除了提供 `Tensor.backward()`，还提供 `torch.autograd.grad()`，两者都能利用 Autograd 图计算梯度，但结果的处理方式不同。

| API                                 | 主要行为                                               | 典型场景             |
| ----------------------------------- | -------------------------------------------------- | ---------------- |
| `loss.backward()`                   | 默认将梯度累积到参与求导的叶子张量 `.grad` 中                        | 常规神经网络训练         |
| `torch.autograd.grad(loss, inputs)` | **返回**（而不是自动累加）损失相对于指定输入的梯度，普通用法不将结果累积到输入的 `.grad` | 按需取梯度、自定义优化及高阶求导 |

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x.square()

(gradient,) = torch.autograd.grad(y, x)
assert gradient.item() == 4.0
assert x.grad is None
```

它们使用的是同一套自动求导机制，并不是两种不同的求导算法。`backward()` 还可以使用 `inputs` 参数限定梯度累积目标。

## 5. 计算图的生命周期与梯度控制

### 5.1 反向图何时释放

在普通训练过程中，前向执行建立 Autograd 图并保留计算梯度所需的中间信息；反向传播执行节点并消费这些信息。在默认设置下，执行过的反向节点所保存的、通常不再需要的反向资源会被释放。

即使 Python 仍然持有 `loss`，并能访问某些 `grad_fn` 节点，也不意味着再次反向传播所需的 saved tensors 仍然存在。因此，不应简单地理解成调用 `backward()` 后所有图节点立即消失，而应当区分图对象的引用与其保存的反向计算资源。

参数张量及其 `.grad` 则具有不同的生命周期。只要参数仍然存在，梯度可以继续被优化器读取，或者被下一次反向传播累积。

<figure><img src="../../media/pytorch/pytorch-autograd/916c96d5ee1f4119efe9.svg" alt="反向计算图与参数梯度具有不同的生命周期" loading="lazy" style="max-width:min(100%, 610px)"><figcaption>反向计算图与参数梯度具有不同的生命周期</figcaption></figure>

例如，下面的平方计算需要保留用于反向的输入信息：

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x.square()

y.backward()

# 再次调用同一个 y.backward()，通常会报错：
# 已经释放了本次反向所需的 saved tensors。
# y.backward()

# 重新执行前向计算，就可以进行新的反向传播
x.grad = None
x.square().backward()
assert x.grad.item() == 4.0
```

有些简单运算的反向不需要保存张量，因此再次反向不一定报错，但不能依赖这一行为设计训练循环。常规做法仍然是每次执行新的前向计算，再对本次的损失反向传播。

### 5.2 `retain_grad`、`retain_graph` 与 `create_graph`

这三个名字相近，却作用于不同层面。

| 操作 | 作用 | 典型场景 |
| --- | --- | --- |
| `tensor.retain_grad()` | 为需要梯度的非叶子张量保留 `.grad` | 检查中间特征的梯度 |
| `backward(retain_graph=True)` | 保留再次使用当前反向图所需的计算资源 | 需要基于同一次前向多次反向求导 |
| `backward(create_graph=True)` 或 `autograd.grad(..., create_graph=True)` | 对导数的计算建立可继续求导的图 | 高阶微分、需要梯度的梯度 |

例如，当确实需要使用同一次前向计算结果执行两次反向时：

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x.square()

y.backward(retain_graph=True)
assert x.grad.item() == 4.0

x.grad = None
y.backward()  # 最后一次不再要求保留反向资源
assert x.grad.item() == 4.0
```

`retain_graph=True` 往往会延长中间资源的生命周期，增加内存或显存占用。在常规训练中，若重新前向即可满足需求，就不应无条件开启它。

而高阶微分需要的是对导数本身继续求导。例如 $f(x)=x^3$，其一阶和二阶导数分别为 $3x^2$ 与 $6x$：

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x.pow(3)

(first_order,) = torch.autograd.grad(y, x, create_graph=True)
(second_order,) = torch.autograd.grad(first_order, x)

assert first_order.item() == 12.0
assert second_order.item() == 12.0
```

这里选择 `autograd.grad()` 获取高阶梯度，避免使用 `backward(create_graph=True)` 时可能出现的参数与梯度之间的引用循环。保留原图与构建导数计算图是两个不同的需求；`retain_graph` 的默认值通常跟随 `create_graph`，不意味着两者的功能相同。

### 5.3 控制哪些运算需要被跟踪

并非所有 PyTorch 运算都需要自动求导。在参数冻结、数据预处理、模型验证和推理部署等场景中，可以按需控制梯度的记录。

| 方式 | 控制范围 | 作用 |
| --- | --- | --- |
| `requires_grad_(False)` | 张量或模块参数 | 使相关叶子张量不再作为需要梯度的目标；如果其他输入需要梯度，运算仍可能被记录 |
| `tensor.detach()` | 当前张量的求导关系 | 返回与原张量共享存储、但脱离当前求导历史的张量 |
| `torch.no_grad()` | 上下文代码块 | 禁止常规运算被记录到反向求导图中；输出通常仍可用于后续梯度模式下的计算 |
| `torch.inference_mode()` | 上下文代码块 | 在关闭反向记录之外，减少进一步的 Autograd 跟踪开销；该模式创建的推理张量具有更严格的后续使用限制 |
| `model.eval()` | 模块运行状态 | 切换 Dropout、BatchNorm 等具有训练/评估差异的模块行为；不负责关闭梯度计算 |

例如，使用预训练骨干网络进行微调时，可以将其参数冻结：

```python
backbone.requires_grad_(False)
```

需要注意的是，冻结参数与切断整个计算链路并不完全等价。如果穿过冻结模块的输入仍需要梯度，Autograd 可能继续跟踪相关运算，以便将梯度传播到更早的部分。

`detach()` 则可以主动切断某个张量与先前计算的求导关系。因为返回张量与原张量可能共享存储，不能将它视作独立副本；如需独立的数据副本，可以使用 `tensor.detach().clone()`。

`torch.no_grad()` 常用于验证、初始化和不需要对优化器更新过程求导的常规参数更新。它不修改进入上下文前已有参数的 `requires_grad` 标志。对于纯推理场景，还可以考虑更严格的 `torch.inference_mode()`。

最容易混淆的是 `model.eval()`：它只改变模块的运行模式，**不会自动关闭 Autograd**。因此，典型的 PyTorch 推理方式是：

```python
model.eval()

with torch.inference_mode():
    output = model(x)
```

当推理结果随后还要参与受 Autograd 跟踪的计算时，通常应优先评估使用 `torch.no_grad()` 的方案，避免推理模式张量的使用限制。

### 5.4 原地操作为什么可能破坏反向传播

一些反向规则需要读取前向期间保存的张量。如果在前向和反向之间修改了这些张量的内容，那么原本要使用的前向数值可能已经不再正确。

例如：

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x.square()

with torch.no_grad():
    x.add_(1.0)

# 取消注释会触发与原地修改有关的 Autograd 错误：
# y.backward()
```

PyTorch 通过版本计数等机制检查被保存的张量是否在反向前发生了不允许的原地修改。`no_grad()` 虽然禁止记录这次常规更新，却不会使已经存在的反向依赖自动失效或改用新的数学关系。

这也解释了为什么常规训练一般在所需的反向传播全部完成之后，再通过 `optimizer.step()` 更新参数。原地操作并非一律禁止，只是必须符合 Autograd 的正确性约束。

上述内容可以结合官方文档 [Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) 进一步理解。

## 6. 深入 Autograd 的内部实现

前面已经理解了反向传播的数学过程，也看到了 PyTorch 运行时的反向节点。接下来要解决两个实现问题：每个节点如何知道自己的求导规则？大量彼此依赖的反向节点又由谁来调度？

### 6.1 自定义反向规则：`autograd.Function`

对于 PyTorch 内置算子，其反向规则已经由框架实现。对于需要显式定义梯度计算逻辑的自定义算子，PyTorch 提供了 `torch.autograd.Function`。

以实数、同形状的逐元素乘法为例：

$$
z=xy
$$

如果收到上游梯度 $g=\partial L/\partial z$，根据链式法则：

$$
\begin{aligned}
\frac{\partial L}{\partial x}&=g\cdot y\\
\frac{\partial L}{\partial y}&=g\cdot x
\end{aligned}
$$

将这种反向规则接入 PyTorch，可以这样实现：

```python
import torch


class Multiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return x * y

    @staticmethod
    def backward(ctx, grad_output):
        x, y = ctx.saved_tensors
        grad_x = grad_output * y
        grad_y = grad_output * x
        return grad_x, grad_y


a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)

result = Multiply.apply(a, b)
result.backward()

assert a.grad.item() == 3.0
assert b.grad.item() == 2.0
```

上述实现的关键点是：

1. `forward()` 执行该算子的前向运算。
2. `ctx.save_for_backward()` 保存后续反向计算需要的张量。
3. `backward()` 接收输出对应的上游梯度，返回与各前向输入对应的梯度（不需要或无法计算梯度的输入可返回 `None`）。
4. `Multiply.apply()` 将自定义函数接入 Autograd，生成与该函数对应的反向求导关系。

这里仅演示实数、同形状的逐元素乘法。真正完整的通用乘法反向实现还需要考虑广播后的梯度归约、复数求导等情况。

自定义算子的梯度规则可以使用 `torch.autograd.gradcheck()` 进行验证。它通过数值扰动检查解析（自动求导）梯度，并与给定容差内的数值梯度比较，通常使用双精度输入以提高数值检查的可靠性。

```python
# 与上面的 Multiply 放在同一脚本中运行
inputs = (
    torch.randn(3, dtype=torch.double, requires_grad=True),
    torch.randn(3, dtype=torch.double, requires_grad=True),
)
assert torch.autograd.gradcheck(Multiply.apply, inputs)
```

### 6.2 PyTorch 原生算子的求导规则

自定义 `autograd.Function` 只是帮助理解框架如何将局部反向规则接入 Autograd。PyTorch 内置的 `mul`、`add`、`linear` 等原生算子，并不是通过逐个调用上述 Python 自定义函数来实现反向的。

PyTorch 的许多内置算子反向规则由源码中的 `tools/autograd/derivatives.yaml` 声明，并结合自动生成的 C++ 代码及手写实现完成求导。例如，可以在该文件中查找 `mul.Tensor` 对应的导数定义。

从逻辑上看，一次受 Autograd 跟踪的算子调用包括以下工作：

- 检查当前梯度模式及相关输入是否需要求导。
- 建立对应反向节点，将其与输入所对应的反向边或梯度累积节点连接起来。
- 执行实际的前向运算，按需保存反向所需信息，并为输出建立求导历史。

许多原生算子的反向节点结构由代码生成机制产生，而不是在 Python 层展开应用链式法则。感兴趣可以阅读官方文章 [How Computational Graphs are Constructed in PyTorch](https://pytorch.org/blog/computational-graphs-constructed-in-pytorch/)，以及 [PyTorch v2.9.0 求导规则源码](https://github.com/pytorch/pytorch/blob/v2.9.0/tools/autograd/derivatives.yaml)（此链接固定到一个源码版本，便于定位；具体代码以正在使用的版本为准）。

### 6.3 Autograd Engine 如何执行反向传播

当调用 `loss.backward()` 时，Python 层的自动求导 API 会进入 PyTorch 的 C++ Autograd Engine。引擎从给定的输出和初始梯度出发，组织反向任务，并根据节点之间的依赖关系调度计算。

<figure><img src="../../media/pytorch/pytorch-autograd/30e1ea6ce39bbae3ab37.svg" alt="PyTorch Autograd Engine 的反向计算调度与梯度累积" loading="lazy" style="max-width:min(100%, 600px)"><figcaption>PyTorch Autograd Engine 的反向计算调度与梯度累积</figcaption></figure>

以反向图上的某个节点为例，引擎需要完成的事情可以概括为：

1. 确定本次反向计算涉及哪些节点及其依赖关系。
2. 准备从输出传入的梯度，并在需要时汇合来自不同路径的贡献。
3. 调度已经满足依赖条件的节点，执行相应的局部求导规则。
4. 将计算结果沿反向边传播给后续节点。
5. 对于默认反向传播中的叶子张量，通过 `AccumulateGrad` 等机制累积梯度。

因此，反向传播在概念上与按依赖顺序反向遍历计算关系有关，但真实引擎并不是使用一个简单的 Python 递归函数遍历所有节点。它需要处理分支汇合、任务调度、设备执行等细节。具体实现中涉及 `GraphTask`、`NodeTask`、`ReadyQueue` 等数据结构。

这里不必将每个 C++ 类型全部展开。更重要的是理解三者的分工：**算子的反向规则负责局部求导，Autograd 图组织依赖，Autograd Engine 调度这些规则，最终得到所需的梯度。** 可以结合官方文章 [How Computational Graphs are Executed in PyTorch](https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/) 继续深入。

在分布式数据并行（DDP）中，这个执行过程也具有重要意义。DDP 可以在参数梯度就绪时触发相应的通信逻辑，从而使梯度同步与剩余反向计算发生重叠。具体机制可以接着阅读 <a href="https://trin9.github.io/pytorch/pytorch-ddp/">PyTorch DDP 的梯度分桶与通信重叠</a>。

## 7. PyTorch Autograd 图与 ONNX 计算图

如果已经了解过 ONNX，可能会有一个疑问：PyTorch 自动求导机制中的计算图，与 ONNX 文件中的计算图，究竟是不是同一个概念？

从抽象意义上来说，二者都在利用图结构表达计算之间的依赖。但在具体的表示方式、构建机制和执行目的上，它们并不是同一张图。

### 7.1 从不同层次理解计算图

以 $y=wx+b$ 为例，可以从三个层次理解同一个模型的计算关系：

| 层次 | 计算图 | 主要关注点 |
| --- | --- | --- |
| 数学抽象层 | 前向计算图 | 如何将函数拆分为基本运算，以及这些运算之间的数据依赖 |
| 运行时求导层 | PyTorch eager 的 Autograd 反向图 | 如何根据本次前向计算中形成的求导关系，执行反向传播 |
| 模型表示层 | ONNX Graph | 如何使用标准化、可交换的表示描述模型计算 |

我们手算时画出的乘法和加法计算图属于第一层；通过 `loss.grad_fn` 访问的 PyTorch 反向节点属于第二层；ONNX 文件中定义的前向算子图属于第三层。

这三种表示共享某些计算语义，但不能简单地将它们等同。

### 7.2 ONNX 是如何表示计算的

ONNX（Open Neural Network Exchange）是一种开放、标准化的模型中间表示（Intermediate Representation，IR）。它将模型的计算结构、参数及相关类型信息组织成可以保存和交换的表示，使支持 ONNX 的工具与运行时能够对模型进行分析、优化和执行。

常见 ONNX 图的核心组成包括：

- **Node**：节点，使用算子类型、属性及输入输出名称描述运算。
- **Input / Output / ValueInfo**：图的输入输出以及有关中间值的类型、Shape 等信息。
- **Initializer**：保存命名张量（或稀疏张量），常用于提供模型权重、偏置和常量等初始值。
- **Opset（算子集版本）**：模型中的算子集导入信息限定了所使用的算子语义与版本。

ONNX 是模型表示规范；ONNX Runtime 则是能够优化和执行符合相应规范的模型的运行时之一。两者也不是同一个概念。

假设将线性模型 $y=wx+b$ 的乘加运算显式表示为 ONNX 算子，其前向数据流可以画成如下形式。

<figure><img src="../../media/pytorch/pytorch-autograd/37f042fafb935b9a9a80.svg" alt="线性模型导出为 ONNX 后的一种等价前向数据流" loading="lazy" style="max-width:min(100%, 550px)"><figcaption>线性模型导出为 ONNX 后的一种等价前向数据流</figcaption></figure>

这是同一个标量线性模型的一种等价表示，不代表 `nn.Linear` 一定会导出为 `Mul` 和 `Add`。常见的矩阵形式线性层还可能被表示为 `Gemm`、`MatMul` 和 `Add` 等算子组合。实际算子结构取决于导出器、算子集以及图优化方式。

在常规推理部署中，ONNX 图提供的是输入到输出的计算描述，不要求保存 PyTorch 运行时用于反向传播的 `grad_fn`、saved tensors 等信息。

### 7.3 ONNX 图是从 Autograd 图转换过来的吗

并不是。

PyTorch 的模型导出与 eager Autograd 的反向建图是两个不同的过程。以 PyTorch 2.x 中基于 `torch.export` 的 ONNX 导出路径为例（`torch.onnx.export(..., dynamo=True)`），导出器通过图捕获获得 `ExportedProgram` 等中间表示，再将相应算子转换为 ONNX 表示，并进行必要的处理与优化。

捕获面向的是模型的可导出计算语义，而不是直接将 `loss.grad_fn` 指向的反向节点图序列化。所以，导出前向推理模型时通常不需要先训练一次，也不需要先调用 `loss.backward()`。

<figure><img src="../../media/pytorch/pytorch-autograd/600ce03449b31b513b7b.svg" alt="从同一个 PyTorch 模型出发的训练路径与模型导出、推理路径" loading="lazy" style="max-width:min(100%, 650px)"><figcaption>从同一个 PyTorch 模型出发的训练路径与模型导出、推理路径</figcaption></figure>

当需要独立部署已经训练好的模型时，下面是一种基于现代导出器的调用形式：

```python
import torch

# model 为已经准备好的 nn.Module
# example_input 为与模型接口匹配的示例输入
model.eval()

torch.onnx.export(
    model,
    (example_input,),
    "model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamo=True,
)
```

此处假设模型只有一个输入和一个输出，需要安装相应版本导出器所依赖的 ONNX 相关 Python 包。导出方式和依赖随 PyTorch 版本演进，实际使用时还应明确模型目标运行时支持的 Opset、动态 Shape 约束等，并验证导出模型与原模型输出的一致性。详见 [PyTorch ONNX 导出文档](https://docs.pytorch.org/docs/stable/onnx.html)。

### 7.4 两类图的详细对比

| 对比维度 | PyTorch eager Autograd 图 | 常规 ONNX 前向推理图 |
| --- | --- | --- |
| 主要用途 | 自动求导、反向传播 | 模型表示、推理部署 |
| 构建时机 | 在实际执行前向可微运算时建立求导依赖 | 经模型导出、转换或直接构建产生 |
| 节点类型 | 反向计算节点及梯度累积节点 | ONNX 算子节点 |
| 边的含义 | 反向计算中的梯度依赖 | 算子之间的数据流依赖 |
| 模型参数 | 运行时 Tensor / Parameter | 通常作为 Initializer 等图中数值表示 |
| 中间状态 | 可能保存反向计算所需的张量 | 主要描述前向计算中的中间值及相关信息 |
| 生命周期 | 与对应的运行时计算、反向资源及对象引用相关 | 可以序列化、加载和重复执行 |
| 执行机制 | PyTorch Autograd Engine | ONNX Runtime 等兼容运行时 |

这里说的 ONNX 图特指常见的前向推理模型。ONNX IR 规范还包含与训练相关的表示能力，因此不能将 ONNX 本身绝对定义为只能执行推理的格式。

### 7.5 动态计算图、动态 Shape 与动态控制流

在比较 PyTorch 与 ONNX 时，常见的一种说法是“PyTorch 使用动态计算图，而 ONNX 使用静态计算图”。这种说法在一定上下文中有助于快速理解差异，但容易混淆三个具有独立含义的概念。

| 概念 | 含义 | 示例 |
| --- | --- | --- |
| 动态建图 | 随实际程序执行建立求导依赖 | PyTorch eager 中执行不同 Python 分支时形成不同的 Autograd 图 |
| 动态 Shape | 同一模型支持一定范围或约束下的可变输入维度 | batch size、序列长度随输入变化 |
| 动态控制流 | 运行时根据条件选择计算分支或进行循环 | ONNX `If`、`Loop` 及其子图 |

ONNX 推理模型的计算结构通常在执行前已经用 IR 表示出来，但它可以使用符号维度描述动态 Shape，也可以通过控制流算子表达依赖输入的运行时行为。另一方面，支持控制流的 ONNX 表示并不意味着导出器可以无条件捕获任意 Python 动态逻辑。

因此，更准确的理解是：PyTorch eager Autograd 的动态性主要体现在运行时建立求导依赖；ONNX 的规范化图表示则服务于模型计算的描述、交换和执行。两者解决的是不同层面的问题。

有关 ONNX IR、算子集、导出和推理验证等更完整的内容，可以继续阅读 <a href="https://trin9.github.io/inference/onnx-and-onnx-runtime/">ONNX 与 ONNX Runtime</a>。

## 8. 总结

回到文章最初的问题：一行 `loss.backward()` 是如何计算出模型参数梯度的？

整个过程可以概括为：

1. **前向计算**：模型执行各个可微运算，Autograd 按需建立反向节点及求导依赖，并保存必要的前向信息。
2. **反向规则**：各个节点依据链式法则，将接收到的上游梯度转换为对自身输入的梯度。
3. **引擎调度**：Autograd Engine 根据依赖关系执行这些反向节点，处理多条路径上的梯度汇合。
4. **梯度累积**：默认将所需的梯度贡献累积到相关叶子张量的 `.grad` 中。
5. **参数更新**：优化器读取参数梯度，按其优化算法更新参数。

理解这套机制，不仅能够解释模型训练中的梯度清理、显存占用、梯度冻结与高阶求导，也能够为进一步理解分布式训练中的梯度通信，以及模型从 PyTorch 导出到 ONNX、再由推理运行时执行的过程打下基础。

## 参考资料与延伸阅读

- [PyTorch 官方教程：Deep Learning with PyTorch — A 60 Minute Blitz](https://docs.pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
- [PyTorch 官方教程：A Gentle Introduction to torch.autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)
- [PyTorch 文档：Autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)
- [PyTorch 文档：Tensor.backward](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.backward.html)
- [PyTorch 文档：torch.autograd.grad](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html)
- [PyTorch 文档：Extending torch.autograd](https://docs.pytorch.org/docs/stable/notes/extending.html)
- [PyTorch 文档：gradcheck](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html)
- [PyTorch 官方技术文章：How Computational Graphs are Constructed in PyTorch](https://pytorch.org/blog/computational-graphs-constructed-in-pytorch/)
- [PyTorch 官方技术文章：How Computational Graphs are Executed in PyTorch](https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/)
- [PyTorch v2.9.0 源码：derivatives.yaml](https://github.com/pytorch/pytorch/blob/v2.9.0/tools/autograd/derivatives.yaml)
- [PyTorch v2.9.0 源码：Autograd Engine](https://github.com/pytorch/pytorch/blob/v2.9.0/torch/csrc/autograd/engine.cpp)
- [PyTorch 文档：torch.onnx](https://docs.pytorch.org/docs/stable/onnx.html)
- [ONNX IR 官方规范](https://onnx.ai/onnx/repo-docs/IR.html)
- <a href="https://trin9.github.io/inference/onnx-and-onnx-runtime/">ONNX 与 ONNX Runtime</a>
- <a href="https://trin9.github.io/pytorch/pytorch-ddp/">PyTorch 分布式数据并行核心原理与通信架构</a>
