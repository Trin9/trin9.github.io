---
title: PyTorch 自动求导机制：从 loss.backward() 到参数梯度
date: 2026-12-18
description: 用一个可以手算的线性回归例子讲清 PyTorch 怎样记录计算、执行反向传播，以及 autograd 图和 ONNX 推理图的关系。
tags:
  - PyTorch
  - Autograd
  - ONNX
sourceId: a1564965fe6325984c13b5523a8659eef111d688f8079f6cd1c33c84819d9329
---

写 PyTorch 训练代码时，反向传播往往就一行 `loss.backward()`。这行执行完，原来是 `None` 的 `model.weight.grad` 就有了值。这个值是怎么算出来的？明明 `forward()` 里只写了乘法和加法，PyTorch 又是在哪里知道该对谁求导的？

## 先跑通一个训练步

写一个 `nn.Module`，通常在 `__init__` 里声明有状态的层和参数，在 `forward` 里把它们串成实际计算。训练循环把这件事接起来：运行模型得到预测值，算损失，再让优化器根据梯度更新参数。

从只有一个权重和一个偏置的 `nn.Linear` 开始。把权重设为 2、偏置设为 1，输入是 3，目标是 5。这样每一步都可以拿纸笔算一遍。

```python
import torch
from torch import nn

model = nn.Linear(1, 1)
with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

x = torch.tensor([[3.0]])
target = torch.tensor([[5.0]])
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

optimizer.zero_grad(set_to_none=True)
y = model(x)
loss = (y - target).square().mean()

assert model.weight.grad is None
assert y.item() == 7.0 and loss.item() == 4.0

loss.backward()

assert model.weight.grad.item() == 12.0
assert model.bias.grad.item() == 4.0
assert x.grad is None

optimizer.step()
torch.testing.assert_close(model.weight, torch.tensor([[0.8]]))
torch.testing.assert_close(model.bias, torch.tensor([0.6]))
```

`nn.Linear` 的 `weight` 和 `bias` 是注册在模块里的 `nn.Parameter`，默认开启 `requires_grad`。`model(x)` 计算预测值，`loss.backward()` 把梯度累积到参数的 `.grad`，最后 `optimizer.step()` 才把权重从 $2$ 更新到 $2-0.1\times12=0.8$。下一次训练步开始时，`zero_grad()` 会清掉上一步的梯度，避免把两个训练步的结果意外加在一起。

## 前向算数值，反向算梯度

先把上面的例子用标量写一遍。这里只有一个误差项，所以 `mean()` 不改变数值或梯度。

$$
y=wx+b=7,\qquad r=y-t=2,\qquad L=r^2=4
$$

前向知道了预测和损失，反向则从 $\partial L/\partial L=1$ 出发。平方那一步给出 $\partial L/\partial r=2r=4$。误差是预测减去目标，因此传给预测 $y$ 的梯度也是 $4$。接下来，加法给偏置 $b$ 一份 $4$，乘法给权重 $w$ 一份 $4\times x=12$。

<figure><img src="../../media/pytorch/pytorch-autograd/914cfc18a252f7c0cfda.svg" alt="同一次训练中，前向传数值，反向传梯度" loading="lazy" style="width:640px"><figcaption>同一次训练中，前向传数值，反向传梯度</figcaption></figure>

有一个细节很容易漏掉。`x.requires_grad` 是 `False`，它的 `.grad` 还是 `None`，可算 `w.grad` 时照样需要知道 `x=3`。前向会保存哪些张量，取决于反向公式需要哪些值。平方需要知道当时的误差，乘法对权重求导需要输入值。这也是训练时一部分激活要留到反向的原因。

## PyTorch 实际记录了什么

上图把公式拆开，方便手算。PyTorch eager 模式下，前向执行可微运算时，autograd 同时建立由反向节点组成的依赖图。`loss.grad_fn` 是进入这张图的入口，`next_functions` 列出相连的下一批反向节点。对于上面的例子，可以在 `loss.backward()` 之前打印两行看看。

```python
print(type(loss.grad_fn).__name__)  # 通常能看到 MeanBackward0
print([type(node).__name__ for node, _ in loss.grad_fn.next_functions])
```

第一步对应 `mean()` 的反向，再往下就是平方、减法和线性层相关的反向节点。具体节点名可以随算子实现和版本变化。前向执行了哪个 Python 分支，这一次求导就沿哪个分支建立的依赖走。下一次运行前向，autograd 会按当次实际执行的运算重新记录。这里的「动态」说的是建图时机和运行路径。

`requires_grad=True` 和 `.grad` 里有没有值，也是两件事。参数这样的叶子张量通常会累积梯度。像预测 `y` 这样的中间张量也参与链式法则，默认 `.grad` 不保留这份结果。调试时可以在反向前调用 `y.retain_grad()`，这时本例会看到 `y.grad` 的值是 `[[4.0]]`。

还可以用 `loss = w*w + w` 看一下分支汇合。两条依赖都用到了同一个 `w`，它的梯度是 $2w+1$。当 $w=2$ 时，两条路径的贡献加起来是 $5$。这里是**同一次反向中**汇总各条路径的贡献，训练循环里 `zero_grad()` 处理的是**不同次反向调用之间**留在 `.grad` 里的累积。

## 输出是向量时，`backward` 要从哪里开始

上面的损失只有一个实数元素，PyTorch 可以省略起点，用 $1$ 表示 $\partial L/\partial L$。如果直接对多个输出分量调用 `backward()`，就要提供一个同形状的 `gradient`，告诉 autograd 每个输出分量收到多少梯度。

用 $y=x^2$ 举个例子。取 $x=[2,3]$，则 $y=[4,9]$。现在让 $y_1$ 的权重为 $1$，$y_2$ 的权重为 $2$，等价于对 $y_1+2y_2$ 求导。

```python
x = torch.tensor([2.0, 3.0], requires_grad=True)
v = torch.tensor([1.0, 2.0])

x.square().backward(gradient=v)
torch.testing.assert_close(x.grad, torch.tensor([4.0, 12.0]))

x.grad = None
(x.square() * v).sum().backward()
torch.testing.assert_close(x.grad, torch.tensor([4.0, 12.0]))
```

把 `v` 换成全 `1`，就相当于对 `y.sum()` 求导，结果变成 `[4, 6]`。平常写 `loss.backward()` 时，MSE 等损失函数已经在图里了。它的反向规则会算出预测各分量收到的梯度，训练代码只需从损失出发。

用雅可比矩阵可以把这个过程写得更紧凑。设 $y=f(x)$ 有 $m$ 个输出和 $n$ 个输入，$J_{ij}=\partial y_i/\partial x_j$，于是 $J$ 是 $m\times n$ 矩阵。上游梯度 $v=\nabla_y L$ 写成列向量，那么链式法则给出

$$
\nabla_x L = J^\mathsf{T}v.
$$

这就是向量–雅可比积（VJP）的列向量写法。用行向量写则是 $v^\mathsf{T}J$。平方的反向规则只需要算 `2 * x * v`，就能得到这里的 VJP。多层网络也是一样，每层消费上游梯度、算出给上一层和本层参数的梯度。普通 `backward()` 逐步计算这些乘积，无需先构造完整的雅可比矩阵。

## 这张图和 ONNX 的计算图有什么关系

两者都用图表达**计算之间的依赖**。同一个模型里确实能看到相似的乘法和加法，区别在于图要回答的问题。

| | PyTorch eager 的 autograd 图 | 常规导出的 ONNX 推理图 |
| --- | --- | --- |
| 图用来做什么 | 根据这一次前向的求导依赖计算梯度 | 描述给定输入后怎样计算模型输出 |
| 图里有什么 | 反向节点、节点之间的梯度依赖，以及反向需要保存的张量 | 前向算子、命名的输入输出和中间值，以及权重等 initializer |
| 线性回归例子 | 从损失出发，把梯度传给 `w` 和 `b` | 只导出模型的 `forward` 时，从 `x` 算出预测 `y` |

假设把同一个 $y=wx+b$ 写成显式乘加，再导出推理模型，数据流可以画成下面这样。这是算子关系的示意。直接导出 `nn.Linear` 时，具体节点也可能是 `Gemm`，取决于导出器和优化方式。

<figure><img src="../../media/pytorch/pytorch-autograd/770b5e69a97274b1b199.svg" alt="同一个线性模型的 ONNX 前向数据流" loading="lazy" style="width:520px"><figcaption>同一个线性模型的 ONNX 前向数据流</figcaption></figure>

「autograd 动态建图」和「ONNX 支持动态 batch」里的动态说的是两件事。前者说这次执行走过哪些运算，后者说同一份模型允许 batch 维用不同大小运行。一份 ONNX 图也可以用 `If` 或 `Loop` 和嵌套子图表达运行时控制流。具体怎么导出、怎么验证两边算出一样的结果，可以接着看 <a href="https://trin9.github.io/inference/onnx-and-onnx-runtime/">ONNX 与 ONNX Runtime</a>。

## 再往下一层，反向规则在哪里

以实数同形状的逐元素乘法为例，`z = x * y` 收到 `grad_output` 后，传给 `x` 的梯度是 `grad_output * y`，传给 `y` 的是 `grad_output * x`。下面用一个自定义 `autograd.Function` 演示怎样把这条规则接进 autograd。

```python
class Multiply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return x * y

    @staticmethod
    def backward(ctx, grad_output):
        x, y = ctx.saved_tensors
        return grad_output * y, grad_output * x


a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)
Multiply.apply(a, b).backward()
assert (a.grad.item(), b.grad.item()) == (3.0, 2.0)
```

这段自定义规则通过 `Multiply.apply(...)` 接入反向图。PyTorch 自带乘法则有自己的实现。源码的 `tools/autograd/derivatives.yaml` 中，`mul.Tensor` 的规则把 `self` 的梯度交给 `mul_tensor_backward(grad, other, self.scalar_type())`。许多原生算子的规则通过这类声明生成 C++ 反向代码，实际执行反向时，引擎调度的是前向已经建立的节点。

理解了单个训练步里梯度何时产生，就可以顺着读 <a href="https://trin9.github.io/pytorch/pytorch-ddp/">PyTorch DDP 的梯度分桶与通信重叠</a>，看看各个进程怎样在反向还在进行时开始同步梯度。

## 参考资料

- [PyTorch 官方教程 A Gentle Introduction to torch.autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)
- [PyTorch Autograd mechanics](https://docs.pytorch.org/docs/2.16/notes/autograd.html)
- [PyTorch Tensor.backward](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.backward.html)
- [PyTorch 原生算子的求导规则](https://github.com/pytorch/pytorch/blob/v2.9.0/tools/autograd/derivatives.yaml)
- [ONNX IR 规范中的计算图](https://onnx.ai/onnx/repo-docs/IR.html#graphs)
