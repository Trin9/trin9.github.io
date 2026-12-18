---
title: ONNX 与 ONNX Runtime：格式、原理与在 Go 进程内推理
date: 2026-12-11
description: 从模型格式、导出和数值校验讲到 ONNX Runtime 会话，以及在 Go 进程内做推理的几条路线。
tags:
  - ONNX
  - ONNX Runtime
  - Go
sourceId: ae70bdfd0e13a9a744fc89451d25abcdc6c1b54083ec10261db577b7897dafe3
---

这篇笔记讲一个问题：**模型在 Python 里训练好之后，怎样用一个中立的文件交给别的语言、别的运行时去推理。** 它分两部分：

- **上篇（通用知识）**：ONNX 是什么、文件里有什么、怎么导出和验证、ONNX Runtime 怎么把它跑起来、在 Go 进程里推理有哪几条路，以及项目里踩过的坑。
- **下篇（项目实践）**：我们自己的两条 ONNX 使用线的细节、数字、问题与解决、没做完的事，以及常见追问的回答。读下篇之前，先读完上篇的第六章会更顺。

> **阅读路径：** 只想建立概念，读上篇一、二；要自己导出和验证，读三、四；要在 Go 里用，读五；想知道实践里的取舍，读六和下篇。

> **版本与证据说明：** 实验环境是 Apple M1 Pro（arm64）+ Python 3.9.6，装的是 `onnx 1.19.1`（最高 opset 24、IR 12）、`onnxruntime 1.19.2`、`numpy 2.0.2`；Go 示例用 Go 1.24.4、`onnxruntime_go v1.38.0` 搭配 ONNX Runtime 1.31.0 的 C 库、`onnx-go v0.5.0`；PyTorch 导出在项目的训练机上做（torch 2.2.0a0，只用 CPU）。标记的含义：**[实测]**（上篇）是我在上面的环境里真的跑出来的；**[实测，非项目环境]** 同样是我跑的，但环境是临时搭的，不是项目线上环境；**[文档]** 来自官方文档、源码注释或项目 README，没有在项目环境里验证；**[通行经验]** 是业界通行的做法或说法，没有逐项验证；**[推算]** 由实测数据算出；**[推断]** 与证据一致但没有直接验证；**[设计]** 只有设计；**[本地]** 在本地环境验证、未上线；**[待核实]** 文档没有记录、需要核对；下篇里的 **[实测]** 指项目文档里记录的测量，本次没有重新运行。示例代码都实际运行过，运行结果就是文中贴出的输出（唯一的例外是第三章第 3 节的对拍片段：导出在训练机上做、对拍在本机做，是分开运行的）。

---

## 全景：一个模型从训练到推理要经过哪些环节

<figure><img src="../../media/inference/onnx-and-onnx-runtime/b0f54edb0aecc14feaca.svg" alt="ONNX 全景：从训练框架到运行时再到硬件" loading="lazy"><figcaption>ONNX 全景：从训练框架到运行时再到硬件</figcaption></figure>

*图 1　格式是中立的：训练框架导出（或转换）成一个 `.onnx` 文件，文件里只有计算图、权重和输入输出的类型信息；运行时加载它，按执行后端把计算交给 CPU、GPU 等硬件；调用方通过各语言的绑定使用运行时。*

图 1 里有三件事要分清：**文件**（ONNX，只描述模型）、**运行时**（ONNX Runtime 等，负责执行）、**调用方**（你的 Python / Go / C++ 程序，负责准备输入、解释输出）。后面各章分别讲这三层：

| 章节 | 回答的问题 |
| :--- | :--- |
| 一、ONNX 是什么 | 为什么需要它，它做什么、不做什么 |
| 二、格式与原理 | 文件里有什么，算子集（opset）怎么管版本，形状与大模型怎么表示 |
| 三、导出与验证 | 怎样从 PyTorch 得到 ONNX，有哪几个常见坑，导出后必须验证什么 |
| 四、ONNX Runtime | 会话内部做了什么，图优化、执行后端、线程与并发怎么用 |
| 五、在 Go 进程里推理 | 三条路线怎么选，最小示例，纯 Go 实现的坑，工程清单 |
| 六、项目经验 | 真实项目里遇到的问题与解决方案 |
| 下篇 | 项目的两条使用线、数据、对照表、风险与追问 |

---

# 上篇：ONNX 与 ONNX Runtime（通用知识）

## 一、ONNX 是什么，为什么需要它

> **本章要点：** ONNX（Open Neural Network Exchange）是一种与框架无关的模型文件格式：把“计算图 + 权重 + 接口信息”存成一个文件，让训练和推理可以用不同的框架、语言和硬件。它只描述模型，不负责执行，也不包含预处理和业务逻辑。

训练框架（PyTorch、TensorFlow 等）和线上服务的需求常常对不上：训练要灵活，线上要稳定、快、好部署，而且服务端很可能不是 Python。ONNX 解决三件事：

1. **训练与部署解耦。** 训练用 PyTorch，线上不必带着整个 PyTorch；换训练框架也不影响线上。
2. **一个模型，多种运行时和硬件。** 同一个文件可以交给 ONNX Runtime、TensorRT、OpenVINO 等运行时，由它们针对 CPU、GPU 等硬件做优化。
3. **跨语言。** Python 训练，Go、Java、C++ 的服务进程里加载同一个文件推理（见第五章）。

它**不做**的事同样重要：不包含分词、特征工程、归一化这类预处理（除非你把它们也写进了图里），不包含后处理（比如把概率映射成业务动作），也不负责“在哪个硬件上怎么跑”——那是运行时的事。所以一个线上模型的完整契约，除了 `.onnx` 文件，还包括“输入怎么准备、输出怎么解释”，这一点在后面的工程清单里反复出现。

**和其他“模型文件”的区别：**

| 格式 | 绑定谁 | 典型用途 |
| :--- | :--- | :--- |
| TorchScript（`torch.jit`） | PyTorch，运行时需要 libtorch | 在 PyTorch 生态里脱离 Python 部署 |
| TensorFlow SavedModel | TensorFlow（TF Serving 等） | TensorFlow 生态的部署 |
| TensorRT engine | NVIDIA GPU，且绑定 GPU 型号和 TensorRT 版本 | 在特定 NVIDIA GPU 上追求极致速度，不可移植 |
| **ONNX** | 不绑框架，多个运行时可读 | 跨框架、跨语言、跨硬件的交换与部署 |

> 上表是各格式的通行定位，**[文档 / 通行说明]**，没有逐项验证。

本笔记只讲推理。

---

## 二、格式与原理

> **本章要点：** 一个 `.onnx` 文件就是一个 protobuf 序列化的 `ModelProto`。图由“节点（算子）+ 张量名”连接而成，权重是 `initializer`；模型声明自己需要的算子集版本（opset），运行时据此解释每个算子；形状里的符号维度让一个文件可以接受不同的 batch。

### 1. 文件里有什么

<figure><img src="../../media/inference/onnx-and-onnx-runtime/2968a528365814d227af.svg" alt="一个 .onnx 文件里有什么：以一个三层 MLP 为例" loading="lazy"><figcaption>一个 .onnx 文件里有什么：以一个三层 MLP 为例</figcaption></figure>

*图 2　左边是文件的 protobuf 层次，右边是例子的计算图。例子是手工构造的 MLP：16 → 32 → 32 → 4，最后接 Softmax；文件 7,300 字节，6 个节点、6 个权重张量、1,732 个参数。[实测]*

按 ONNX 的 IR 规范 **[文档]**，各层的主要字段是：

| 层级 | 主要字段 | 说明 |
| :--- | :--- | :--- |
| `ModelProto`（整个文件） | `ir_version`、`opset_import`、`producer_name`、`producer_version`、`graph`、`metadata_props`、`functions` 等 | `ir_version` 是“文件格式”的版本；`opset_import` 是“需要哪些算子集”的列表 |
| `GraphProto`（计算图） | `node`、`initializer`、`input`、`output`、`value_info` | `node` 必须按拓扑顺序排列；`value_info` 记录中间张量的类型和形状（可选） |
| `NodeProto`（一个节点） | `op_type`、`input`、`output`、`attribute`、`domain`、`name` | 输入输出靠**张量的名字**与别的节点相连，位置与算子定义一一对应 |

两条规则决定了图的样子：节点列表**必须按拓扑顺序**；所有节点输出的名字在图内**必须唯一**（单次赋值，SSA）。

动手读一个文件（对图 2 里的例子运行）：

```python
import onnx
m = onnx.load("mlp.onnx")
onnx.checker.check_model(m)                      # 结构检查，不通过会抛异常
print("IR 版本:", m.ir_version, "| 算子集:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
print("节点:", [n.op_type for n in m.graph.node])
for t in m.graph.initializer:
    print("权重", t.name, list(t.dims))
print("输入:", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print("输出:", [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])
```

输出 **[实测]**：

```text
IR 版本: 8 | 算子集: [('ai.onnx', 13)]
节点: ['Gemm', 'Relu', 'Gemm', 'Relu', 'Gemm', 'Softmax']
权重 W1 [16, 32]
权重 W2 [32, 32]
权重 W3 [32, 4]
权重 b1 [32]
权重 b2 [32]
权重 b3 [4]
输入: [('x', ['batch', 16])]
输出: [('output', ['batch', 4])]
```

想“看图”可以用可视化工具 [Netron](https://netron.app)，它能直接打开 `.onnx` 文件，查看节点、属性和权重形状。

这里的计算图描述模型怎样从输入算出输出。PyTorch eager 在一次前向执行时还会建立另一种依赖图，供 `backward()` 计算梯度。两张图都表达计算依赖，节点的用途不同。用同一个线性模型对照看，可以接着读 <a href="https://trin9.github.io/pytorch/pytorch-autograd/">PyTorch 自动求导机制</a>。

### 2. 算子与 opset：版本是怎么管的

每个算子由三元组 **（domain, op_type, since_version）** 标识 **[文档]**。同一个算子的语义如果变了，就会以新的 `since_version` 出现；模型通过 `opset_import` 声明“我要用某个域的第几版算子集”，运行时按这个版本解释每个节点。规范里的原则是：**算子的语义变化必须引入新的算子版本**，所以已经导出的老模型不会因为运行时升级而悄悄改变含义。

几点实用的理解：

- **IR 版本和 opset 版本是两回事。** IR 版本管文件格式（字段怎么存），opset 版本管算子的集合与语义。排查“模型加载不了”时要两个都看：运行时可能不支持太新的 IR，或者不支持模型要求的算子集。
- **`ai.onnx` 是标准域，`ai.onnx.ml` 放传统机器学习算子，厂商可以有自己的域。** 例子：我们在第四章会看到，ONNX Runtime 优化后的图里出现了 `com.microsoft::FusedGemm`，这是 ONNX Runtime 自己的融合算子，**不属于标准 ONNX**（图里出现 `FusedGemm` 是 **[实测]**）；优化后保存下来的模型，换一个运行时可能就读不了 **[推断：我们只验证了 `onnx.checker` 对它能通过]**。
- **导出时选的 opset 会被写进文件。** PyTorch 2.2 的导出器默认 opset 是 17，导出的文件是 IR 8、`producer_name` 为 `pytorch` **[实测：训练机 torch 2.2.0a0]**。老运行时可能不认太新的 opset，这是线上和训练环境版本不一致时的常见故障点。

### 3. 张量、类型与形状

- **数据类型**：浮点（`float16/32/64`、`bfloat16`，以及较新的 `float8` 系列）、有符号与无符号整数（`int8` 到 `int64`、`uint8` 到 `uint64`，较新的版本还有 4 位整数和 4 位浮点（IR 规范的主分支里还加了 2 位整数））、`bool`、`string`、复数 **[文档]**。
- **形状里的维度有三种写法**：固定值（`dim_value`，如 16）、符号名（`dim_param`，如 `"batch"`，表示“这一维不固定”），或者什么都不写（未知维度，且与别的未知维度无关）。**要让一个模型支持任意 batch，导出时必须把 batch 维标成符号维度**，否则它会被固定成示例输入的大小（第三章有实测）。

### 4. 子图与控制流

分支和循环用 `If`、`Loop`、`Scan` 这类算子表达，分支体和循环体是嵌套的子图 **[文档]**。旧版 tracing 可能只录下示例输入实际走过的分支（第三章有实测）。如果用现在的 `torch.export` 路径导出依赖张量数值的分支，可以用 `torch.cond` 显式表达，再确认导出的图和两条路径的输出。[PyTorch 控制流导出示例](https://docs.pytorch.org/tutorials/beginner/onnx/export_control_flow_model_to_onnx_tutorial.html)

### 5. 大模型与外部数据

protobuf 单个文件有大小上限（约 2 GB），所以大模型把权重放到**外部文件**里：`TensorProto` 的 `data_location` 设为 `EXTERNAL`，`external_data` 里用键值对写明 `location`（相对于模型文件所在目录的路径）、`offset`、`length`、`checksum`；规范要求 `location` 里的 `..` 要被去掉，防止路径逃逸 **[文档：ONNX 的 ExternalData 说明]**。搬运模型时别忘了把外部数据文件带上。

---

## 三、怎样得到 ONNX：导出与验证

> **本章要点：** 导出器用示例输入捕获前向计算，再转换成 ONNX 图。要检查三件事：batch 维有没有标成动态、输入相关的控制流是否按预期保留、模型是不是在推理模式。导出之后做结构检查、与原框架数值对拍，并用多个 batch 大小验证。下面的实测来自旧版导出路径。

### 1. PyTorch 的两种导出器

下面的实测在训练机（torch 2.2.0a0，CPU）上完成，用的是当时 `torch.onnx.export` 默认的 TorchScript 路径，动态维度用 `dynamic_axes` 指定。

从 PyTorch 2.9 开始，`torch.onnx.export` 默认 `dynamo=True`，使用基于 `torch.export` 的导出路径，动态尺寸优先用 `dynamic_shapes` 指定。在新版复刻下面的旧路径实验时，可以显式传 `dynamo=False`。[PyTorch ONNX 导出文档](https://docs.pytorch.org/docs/2.16/onnx.html#torch.onnx.export)

```python
import torch, torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                                 nn.Linear(32, 4), nn.Softmax(dim=-1))
    def forward(self, x):
        return self.net(x)

m = MLP().eval()                       # 导出前切到推理模式：Dropout 失效，BatchNorm 用统计量
x = torch.randn(2, 16)                 # 示例输入：它的形状和 dtype 决定导出的图
torch.onnx.export(m, x, "a_dynamic.onnx", input_names=["x"], output_names=["output"],
                  dynamic_axes={"x": {0: "batch"}, "output": {0: "batch"}})   # batch 维标成动态
torch.onnx.export(m, x, "b_fixed.onnx", input_names=["x"], output_names=["output"])  # 没有 dynamic_axes
```

导出的文件 **[实测]**：opset 17、IR 8、`producer_name` 为 `pytorch`、版本 2.2.0；三个 `nn.Linear` 变成 3 个 `Gemm`，两个 ReLU 变成 2 个 `Relu`，`Softmax` 保持不变，共 6 个权重张量。

### 2. 三个最常见的坑（前两个跑过，第三个是通行经验）

**（1）没标动态轴，batch 被固定。** `b_fixed.onnx` 导出时示例输入的 batch 是 2，于是输入形状就是固定的 `[2, 16]`；用 batch = 5 去跑，ONNX Runtime 直接报错 **[实测]**：

```text
[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: x for the following indices
 index: 0 Got: 5 Expected: 2
 Please fix either the inputs/outputs or the model.
```

而 `a_dynamic.onnx`（标了 `dynamic_axes`）batch = 2 和 5 都能跑。

**（2）Python 的控制流被固化。** 在这里的 TorchScript tracing 路径中，导出器只录下示例输入走过的那条路径。下面的模型用全正数输入导出，图里只剩一个“乘 2”的 `Mul`，PyTorch 还给出了 `TracerWarning`（“把张量转成 Python 布尔值可能让 trace 不正确”）。换一个负数输入再看 **[实测]**：

```python
class Branchy(nn.Module):
    def forward(self, x):
        if x.sum() > 0:        # 数据相关的分支
            return x * 2
        return x - 1
# 用全 1 的输入导出 → 图里只有 Mul(x, 2)
# 之后用 x = -3 推理：ONNX 输出 -6；而 Python 代码的真实结果是 x - 1 = -4
```

如果两边都能无条件计算，可以考虑用 `torch.where` 从两个张量里选结果。要保留条件执行，可以按当前导出路径的要求用 `torch.cond` 表达分支。导出后用**覆盖各个分支的输入**做对拍。

**（3）模型状态与输入签名。** 导出推理模型前先 `model.eval()`，生成 PyTorch 对拍输出时也用评估模式。这样 Dropout 会关闭，通常配置下的 BatchNorm 会使用已记录的统计量。导出器还可能裁掉没被用到的输入，所以接入运行时时以导出后的图签名为准，可以用第二章的代码打印 `graph.input`。

### 3. 导出后必做的三步验证

```python
import onnx, numpy as np, onnxruntime as ort
onnx.checker.check_model(onnx.load("a_dynamic.onnx"))                       # ① 结构检查
sess = ort.InferenceSession("a_dynamic.onnx", providers=["CPUExecutionProvider"])
for bs in (1, 5, 128):                                                      # ③ 多个 batch 都要跑
    x = np.random.randn(bs, 16).astype(np.float32)
    y_onnx = sess.run(None, {"x": x})[0]
    y_ref = m(torch.from_numpy(x)).detach().numpy()                         # ② 与 PyTorch 对拍
    print(bs, np.abs(y_onnx - y_ref).max())
```

我们的做法：在训练机上导出，同时保存 PyTorch 对一个固定输入（batch = 2）的输出；在本机用 ONNX Runtime 对同一个输入推理，最大绝对差是 **3e-8** **[实测]**。几点判断标准：

- **容差**：float32 下，逐元素的绝对差在 1e-6 量级以内通常是正常的（运算顺序、融合都会引入微小差异），**不要期望逐位相同**。
- **要对拍“最后会被用到的东西”**：如果下游取 `argmax`，两个最大概率很接近时，微小差异也会翻转结果；这类样本要单独处理（第五章的“数值一致性”和第六章 §3 的清单会讲）。
- **别只测一个 batch**，也别只测正常样本；边界样本（取值范围的两端）更容易暴露问题。

### 4. 其他框架

TensorFlow / Keras 用 `tf2onnx`，scikit-learn 用 `skl2onnx`，XGBoost、LightGBM 等用 `onnxmltools`。原则相同：转换、检查、对拍。

---

## 四、ONNX Runtime：怎样把图跑起来

> **本章要点：** ONNX Runtime（ORT）把 ONNX 图变成可执行的计划：先优化图，再按执行后端（Execution Provider）划分子图，最后用内核执行。创建会话时把前面几步做完，之后每次 `Run` 只做执行；同一个会话可以被多个线程并发调用。

### 1. 会话内部做了什么

图 3 把会话内部的五个步骤和线程模型画在一起：

<figure><img src="../../media/inference/onnx-and-onnx-runtime/0925a03e50bb8afc2cda.svg" alt="ONNX Runtime 会话内部：加载、优化、划分、执行" loading="lazy"><figcaption>ONNX Runtime 会话内部：加载、优化、划分、执行</figcaption></figure>

*图 3　创建 `InferenceSession` 时做前四步，之后每次 `Run` 只做第五步。左下是实测的优化效果，右下是线程模型。*

### 2. 图优化：同一个图，在不同级别下变成什么样

ORT 的图优化分级别 **[文档]**：

| 级别 | 做什么 | 适用 |
| :--- | :--- | :--- |
| `ORT_ENABLE_BASIC` | 常量折叠、删除冗余节点（Identity、Dropout 等）、保持语义的融合（如 Conv + BatchNorm） | 所有执行后端，在划分之前 |
| `ORT_ENABLE_EXTENDED` | 更复杂的融合：Gemm + 激活、注意力、LayerNorm、GELU 等（官方文档还把 MatMul + Add 列在这一级，但我们在 1.19.2 上实测，BASIC 就已经把它融合成了 Gemm；据审阅时核对的 1.19.2 源码，它注册在第一级） | 主要是 CPU、CUDA 等，在划分之后 |
| 布局优化（`ORT_ENABLE_ALL` 才包含） | 如 NCHWc 布局转换 | 只在 CPU 上 |
| `ORT_DISABLE_ALL` | 关闭所有优化 | 排障、对比 |

默认是**全部开启**。我们造了一个“没有融合”的图（导出器常见的写法：`MatMul` + `Add`，再加一个 `Identity` 和一个可常量折叠的 `Add`），让 ORT 在不同级别下把优化后的图存出来再数节点 **[实测]**：

```python
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC   # DISABLE_ALL / BASIC / EXTENDED / ALL
so.optimized_model_filepath = "opt_BASIC.onnx"                              # 把优化后的图存下来
ort.InferenceSession("mlp_unfused.onnx", so, providers=["CPUExecutionProvider"])
# 再用 onnx.load 读出来，数一数 n.op_type
```

| 级别 | 节点数 | 节点构成 |
| :--- | :--- | :--- |
| 原图 / `DISABLE_ALL` | 12 | Identity 1，MatMul 3，Add 4，Relu 2，Mul 1，Softmax 1 |
| `BASIC` | 7 | Gemm 3，Relu 2，Mul 1，Softmax 1 |
| `EXTENDED` / `ALL` | 5 | `com.microsoft::FusedGemm` 2，Gemm 1，Mul 1，Softmax 1 |

读法：`Identity` 被删，三组 `MatMul + Add` 融合成 `Gemm`，常量 `Add` 被折叠（基础级别）；`Gemm + Relu` 再融合成 ORT 自己的 `FusedGemm`（扩展级别）。四个级别下输出完全一致（最大差 0）。

**一个提醒：** 优化后的模型可以存下来离线复用，但它**绑定了做优化时的执行后端和硬件**（比如含 `FusedGemm` 的图只有 ORT 认识，GPU 上优化的图不能放到 CPU 机器上跑）**[文档]**。对外交付的仍应该是优化前的标准 ONNX。

### 3. 执行后端（Execution Provider）

ORT 用“执行后端”把子图交给不同硬件和库：CPU、CUDA、TensorRT、DirectML、OpenVINO、CoreML 等 **[文档]**。创建会话时传入一个按优先级排列的列表，ORT 先让优先级高的后端“认领”它支持的子图，剩下的回退到 CPU。我们这台 Mac 上 `onnxruntime 1.19.2` 的可用后端是 `CoreML`、`Azure`、`CPU` **[实测]**。

### 4. 线程与并发

| 选项 | 含义 | 默认 |
| :--- | :--- | :--- |
| `intra_op_num_threads` | 一个算子内部的并行线程数 | 0 = 物理核数 |
| `inter_op_num_threads` | 算子之间的并行线程数，只有 `ORT_PARALLEL` 模式才会创建 | 每个物理核一个 |
| `execution_mode` | `ORT_SEQUENTIAL`（顺序执行）或 `ORT_PARALLEL` | `ORT_SEQUENTIAL` |
| `allow_spinning` | 空闲线程是否自旋等待（更快，更费 CPU） | 开 |

以上来自官方的线程管理文档 **[文档]**。文档还建议一般不要手动设置线程亲和性，让操作系统调度；多个会话时可以用全局线程池避免各自的线程池互相抢核。

**并发调用：** ORT 源码里对 `InferenceSession::Run` 的注释写明 “Multiple threads are allowed to run this function; hence its thread-safe.” **[文档：源码注释]**。我们的实测也一致：Python 里 8 个线程共用一个会话并发 `run`，吞吐约为单线程的 6.4 倍（GIL 笔记里 4 遍重复的中位数，范围 6.1–7.3）；Go 里 8 个 goroutine 共用一个会话各跑 2000 次，结果与单线程完全一致 **[实测]**。

推荐的模式因此是：**一个进程里一个会话，多个线程共用；把 `intra_op_num_threads` 显式设成合适的值**。如果一台机器上有很多进程（比如多进程服务），默认的“物理核数”会让每个进程都开满线程，互相抢核（线程超订），所以要显式限制。

一个典型的会话创建（Python）：

```python
so = ort.SessionOptions()
so.intra_op_num_threads = 1                       # 每次 run 只用 1 个线程；并发靠调用方的多个线程
so.inter_op_num_threads = 1
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
sess = ort.InferenceSession("model.onnx", so, providers=["CPUExecutionProvider"])
print(sess.get_inputs()[0].name, sess.get_inputs()[0].shape, sess.get_inputs()[0].type)   # x ['batch', 16] tensor(float)
y = sess.run(None, {"x": x})[0]                   # None = 返回所有输出
```

### 5. 输入不对时会看到什么

我们故意给四种错误输入，ORT 的报错如下 **[实测]**，排查时可以对号入座：

| 错误 | 报错（节选） |
| :--- | :--- |
| dtype 不对（给了 float64） | `INVALID_ARGUMENT : Unexpected input data type. Actual: (tensor(double)) , expected: (tensor(float))` |
| 特征维不对（17 而不是 16） | `Got invalid dimensions for input: x ... index: 1 Got: 17 Expected: 16` |
| 输入名不对 | `ValueError: Required inputs (['x']) are missing from input feed (['input'])` |
| 秩不对（给了一维） | `Invalid rank for input: x Got: 1 Expected: 2` |

### 6. 性能调优的顺序

1. **先测再改**：用 `SessionOptions.enable_profiling` 或自己分段计时，先确认模型计算在整个请求里占多大比例（项目里常常只占很小一部分，见第六章）。
2. **批大小**：太小，固定开销摊不薄；太大，延迟和内存都涨。要用你自己的输入分布扫一遍。
3. **线程数**：见上一节；进程多时尤其要限制。
4. **执行后端与精度**：GPU / TensorRT、`float16` 或 `int8` 量化可以显著提速，但量化是有损的，要重新验证精度 **[通行说明]**。
5. **图优化级别**：默认就是全开，一般不用动。

---

## 五、在 Go 进程里做推理

> **本章要点：** Go 里跑 ONNX 有三条路：进程内通过 cgo 调 ONNX Runtime、进程内用纯 Go 的解释器、或者放在进程外的模型服务里。前两条省掉一次网络往返，但各有代价：cgo 要带共享库，纯 Go 的算子覆盖有限、并发要小心。无论走哪条，输入输出的契约和数值一致性都要自己守住。

### 1. 为什么要在进程内推理，以及它的代价

| | 进程内推理 | 进程外的模型服务 |
| :--- | :--- | :--- |
| 延迟 | 没有网络往返和序列化 | 多一跳 |
| 版本一致性 | 模型随服务一起加载和发布 | 模型与服务版本要另外对齐 |
| 资源 | 和业务共用进程的 CPU 与内存 | 隔离，可单独扩缩容 |
| 运维 | 部署多了共享库或运行时依赖 | 多一个服务要运维 |
| 批处理 | 只能在本进程的请求内合批 | 服务端可以跨请求合批 |

模型很小、请求里本来就有大量样本可以合成一批、对延迟敏感时，进程内推理更合适。

### 2. 三条路线

<figure><img src="../../media/inference/onnx-and-onnx-runtime/f008e0dab106011ba5af.svg" alt="Go 里做模型推理的三条路线" loading="lazy"><figcaption>Go 里做模型推理的三条路线</figcaption></figure>

*图 4　A：进程内 + ONNX Runtime（cgo）；B：进程内 + 纯 Go 解释器；C：进程外的模型服务。*

图 4 里三条路线的关键事实（来自各项目的 README，**[文档]**，版本以你实际使用的为准）：

| 路线 | 代表实现 | 关键事实 |
| :--- | :--- | :--- |
| A | `yalue/onnxruntime_go` | 需要 cgo；**不在编译期链接** ONNX Runtime，而是运行时加载共享库，用 `SetSharedLibraryPath` 指定路径（README 建议总是显式设置）；它的头文件对应某个 ORT 版本，README 说明“很可能只能配合那个版本的共享库使用”（v1.38.0 对应 ORT 1.31.0）；测试过 CUDA、TensorRT、CoreML 等后端；`AdvancedSession` 在创建时绑定输入输出张量，`DynamicAdvancedSession` 允许每次 `Run` 时再传 |
| B | `owulveryck/onnx-go`（`gorgonnx` 后端）、`AdvancedClimateSystems/gonnx` | 都是 Go 实现。`onnx-go` 的 README 说导入规范是“部分实现”，`gorgonnx` 基于 Gorgonia，“Gorgonia 没有实现 ONNX 的所有算子，所以模型库里的大多数模型都跑不起来”，API 标为实验性；原作者于 2024-05-31 归档了该仓库，后来仓库转给 Orama 组织恢复维护（原地址现在会跳转到 `oramasearch/onnx-go`；Go 模块路径没变，最新的 tag 仍是 2019 年发布的 v0.5.0）。`gonnx` 说明目前在实现 opset 13，覆盖不完整，只做推理 |
| C | Triton、ONNX Runtime 的服务封装、自建 Python 服务等 | 取决于服务里的运行时 |

### 3. 路线 A：最小示例（已编译运行）

步骤：下载 ORT 的 C 库（本例是 `onnxruntime-osx-arm64-1.31.0`），`go get github.com/yalue/onnxruntime_go@v1.38.0`，在**与共享库同一种 CPU 架构**下打开 cgo 编译。核心代码：

```go
ort.SetSharedLibraryPath(libPath)                 // 指向 libonnxruntime.1.31.0.dylib（Linux 上是 .so）
if err := ort.InitializeEnvironment(); err != nil { panic(err) }
defer ort.DestroyEnvironment()

opts, _ := ort.NewSessionOptions()
opts.SetIntraOpNumThreads(1)
sess, _ := ort.NewDynamicAdvancedSession("mlp.onnx", []string{"x"}, []string{"output"}, opts)
defer sess.Destroy()

in, _ := ort.NewTensor(ort.NewShape(int64(batch), 16), data)   // data 是 []float32，长度 batch*16
outs := []ort.Value{nil}                                        // nil：由 ORT 分配输出张量
if err := sess.Run([]ort.Value{in}, outs); err != nil { panic(err) }
out := outs[0].(*ort.Tensor[float32])                           // out.GetShape() == [batch 4]
in.Destroy(); out.Destroy()                                     // 张量要手动释放
```

结果 **[实测，非项目环境]**：

- 同一个会话分别用 batch = 1、3、5 运行，输出形状分别是 `[1 4]`、`[3 4]`、`[5 4]`；第一行输出是 `[0.813576 0.013428 0.066050 0.106946]`，与 Python 里 ONNX Runtime 1.19.2 对同一输入的结果**打印到 6 位小数时相同**（没有做逐位比较）。
- 8 个 goroutine 共用这**一个**会话，各跑 2000 次，与单线程结果逐元素比对，不一致的次数为 0；用 `go build -race` 编译运行，没有数据竞争报告。
- 注意事项：张量要手动 `Destroy`，否则泄漏（它们的内存在 C 侧）；共享库版本要与 `onnxruntime_go` 版本配套；输入的 `dtype`、形状、名字必须与模型一致，否则报错信息和第四章的表一样。

### 4. 路线 B：纯 Go 解释器（已运行，并复现了三个问题）

最小用法（`onnx-go v0.5.0` + `gorgonnx`）：

```go
backend := gorgonnx.NewGraph()
model := onnx.NewModel(backend)
if err := model.UnmarshalBinary(modelBytes); err != nil { panic(err) }   // 加载并建图
model.SetInput(0, tensor.New(tensor.WithShape(batch, 16), tensor.WithBacking(data)))
backend.Run()                                                            // 执行
outs, _ := model.GetOutputTensors()                                      // outs[0].Data().([]float32)
```

用同一个模型（opset 13、IR 8）运行，第一行输出与路线 A、Python 完全一致，说明对简单的 `Gemm / Relu / Softmax` 网络它是可用的。但在最小示例里**复现了三个需要警惕的现象** **[实测，非项目环境]**：

1. **第一次运行之后，输入形状被锁死。** 同一个实例先跑 batch = 3，再跑 batch = 5 或 1，直接报错：

   ```text
   Failed to execute instruction Reshape(3, 4) ... Shape mismatch. Input shape is (5, 4). Expected (3, 4)
   ```

   所以每个实例只能处理它第一次见到的形状；变长的批要补零到固定形状（并且只取真实的行）。

2. **同一个实例不能被多个 goroutine 同时用。** 8 个 goroutine 共用一个实例，`go build -race` 立刻报数据竞争（在设置输入的路径上，写同一块节点状态）。不加 `-race` 时也不安全：共用一个实例的 6 次运行**全部失败**，报错五花八门——`Cannot compile an empty graph`、`root node is nil`、`root node is not a tensor`、`index out of range`、`nil pointer dereference`，有一次直接崩溃：`fatal error: concurrent map read and map write`。

3. **即使每个 goroutine 一个实例，并发运行仍有数据竞争。** 竞争点在一个**包级的计数器**：库里为表达式图的节点生成唯一名字，写的是 `var uniq int` 和 `uniq++`（读—改—写，没有加锁，也不是原子操作）。这还不是唯一的竞争点：`-race` 的报告同样指向 gorgonnx 的建图与运行路径（`graph.go`、`graph_walk.go`）和 Gorgonia 内部（`node.go`、`op.go`）。我们把 8 个实例**依次加载完**，再让 8 个 goroutine 各跑各的实例，`-race` 仍然报告竞争。不加 `-race` 时程序能正常跑完，但这是未定义行为，**不应当作“没问题”**。

对策（对第 2、3 点）：要么把调用串行化（用互斥锁，失去并行），要么换成路线 A；只把计数器改成原子操作是不够的：`-race` 的报告还指向 Gorgonia 内部的其他共享状态，要彻底解决得改上游，或者把实例隔离到不同的进程里 **[推断]**。再加上上游已归档、算子覆盖有限，**选这条路线要把它当成“有已知限制的实现”，并配套测试（形状、并发、数值对拍）**。

### 5. 工程清单：无论走哪条路线都要守住的几件事

| 事项 | 要做什么 | 为什么 |
| :--- | :--- | :--- |
| **输入输出契约** | 把“输入名、列的顺序、dtype、形状、归一化由谁做、输出是什么含义、输出类别映射表的顺序”写成清单，随模型一起版本化 | 契约一旦漂移，模型即使能加载也会给出错误结果，而且不会报错 |
| **数值一致性** | 训练侧固定一批参考输入，导出参考输出；加载时在运行时里重跑一遍，与参考对比（给定容差） | 防止“能加载但结果不对” |
| **批处理与形状** | 选定批大小；变长批补零到固定形状并只读真实行；先确认计算图“逐行独立”（补零不影响真实行） | 纯 Go 实现需要固定形状；补零只对逐行独立的图成立（Gemm、Relu、逐行的 Softmax 等） |
| **实例与并发** | 了解所用实现的并发语义：ORT 会话可共用；纯 Go 实例要独占（用池） | 见上一节 |
| **加载与切换** | 新模型先校验（校验和、契约）、预热，成功后再原子切换；失败就保持旧版本；旧版本等在途请求结束再释放 | 避免“一次坏发布拖垮线上” |
| **观测** | 记录推理耗时、批大小、池的占用和等待、成功/重试/失败计数、当前模型版本，并把“实际生效的配置”也打出来 | 没有指标就无法区分“模型慢、池耗尽、重建慢、输出异常” |
| **版本** | 把模型版本、数据口径版本、后处理规则版本等分开记，并在加载时互相校验 | 版本错配往往是静默的 |

---

## 六、项目中的使用场景、注意事项、遇到的问题与解决方案

> **本章要点：** 两个真实项目里，同一个“ONNX”落在了两种不同的位置：一个是小型策略网络在 Go 服务进程内批量推理，一个是 Transformer 类的预测模型在 Python 推理服务里用 ONNX Runtime。共同的经验是：**先用数据确认瓶颈，再动手；契约和版本要当成模型的一部分来管理。**

### 1. 两个使用场景

- **场景 A：一个离散决策类的强化学习项目。** 策略网络很小（几层全连接，输出离散动作的概率），在 Python 里训练、导出 ONNX；线上任务由 Go 服务执行，一个任务要为大量对象各做一次决策，所以在 Go 进程内**批量推理**。
- **场景 B：一个时间序列预测服务。** Transformer 类的预测模型，在 Python 里训练、导出 ONNX，在一个独立的 Python 推理服务里用 ONNX Runtime 提供在线预测，由上游任务按批请求。

### 2. 问题与解决方案

| # | 现象 / 问题 | 原因 | 解决方案 |
| :--- | :--- | :--- | :--- |
| 1 | 批大小变化时推理报形状错误 | 所用的纯 Go 运行时，实例第一次运行后输入形状被固定 | 每个实例固定形状；不足一批时补零，只读取真实行；先确认计算图逐行独立 |
| 2 | 并发使用时出现数据竞争 | 实例内部有共享状态；库里还有一个包级的计数器 | 每个实例独占，用池管理，并发度由池大小决定；把这个上游问题记录在案（尚未根治） |
| 3 | 吞吐上不去，GC 压力大 | 实例用完就丢，再异步重建一个，每个 batch 都要重新解析、建图 | 改成复用实例（先验证补零不改变结果）；在测试环境实测吞吐约 1.5× |
| 4 | 批大小和池大小凭经验定 | 没有成本模型 | 用指标 + 扫描得到“每批固定开销 + 每行开销”的成本模型；最优批大小与输入的行数相关，输入变了要重扫；在复用的基础上又提高约 29% |
| 5 | 担心“模型能加载但结果不对” | 训练和线上是两套实现，输入列顺序、输出类别映射、归一化口径一旦漂移不会报错 | 契约清单 + 校验和 + 运行时指纹（制品校验和 + 输入列 + 输出类别映射）；训练侧导出一批固定的参考输入输出，加载时重算对拍；对拍的容差由消费方决定 |
| 6 | 新模型发布有风险 | 直接替换，坏模型会影响全部请求 | 候选模型先校验、预热，成功后才原子切换；失败保持旧版本；旧版本等在途请求释放后再关闭 |
| 7 | 配置改了却没有生效，没人发现 | 没有“实际生效配置”的指标 | 增加配置回显指标，改完先看回显 |
| 8 | 想优化推理，却发现不值得 | 推理只占一次任务总耗时的约 0.15% | **先量再改**；这次优化的价值在于发现了“池没有复用”并建立了观测，而不是推理本身 |
| 9 | 预测服务慢，怀疑模型 | 在服务里分段计时：模型计算只占一次请求的约 7.5%，其余约 92% 是 Python 前处理 | 优化前处理（合并逐样本的预处理调用），而不是换运行时或换硬件（详见 GIL 笔记） |
| 10 | 导出的版本号不一致时无声失败 | 存在三个互不相同的版本号，错配时服务返回空结果而不报错 | 把版本当成契约的一部分，加载与调用时互相校验 |
| 11 | 依赖的开源运行时有风险 | 纯 Go 的实现算子有限、上游曾归档 | 评估换成 ONNX Runtime 的绑定：用适配层隔离，做可回退的对照 PoC **[设计]** |

### 3. 注意事项（可以直接当检查清单用）

- 导出后立刻检查图签名（输入名、形状、dtype、opset、IR 版本）并**记录下来**，随模型一起交付。
- 数值对拍要覆盖边界输入，并用 `argmax` 的“最大概率差距”判断哪些样本不该断言动作是否一致。
- 同一个模型文件，不同的运行时、不同的版本，行为可能不同；升级运行时当作一次模型变更来验证。
- 观测先于优化；任何性能数字都要写清楚测量环境（是线上、测试环境还是微基准）。
- 失败时的默认行为要明确：是静默回退，还是显式失败？静默回退会掩盖问题。

---

# 下篇：项目实践要点总结

> 下篇用实际案例和测量数据说明项目里的做法，术语和机制的解释见上篇。证据标记的含义同上篇。**下篇的 [实测] 指已有项目记录中的测量，本次没有重新运行**。

## 七、项目里 ONNX 的位置：两条使用线

图 5 是两条使用线的整体流程：

<figure><img src="../../media/inference/onnx-and-onnx-runtime/faa5ca22ab6569d4a76d.svg" alt="项目里 ONNX 的两条使用线" loading="lazy"><figcaption>项目里 ONNX 的两条使用线</figcaption></figure>

*图 5　线一是强化学习（RL）策略模型：导出 → bundle → 门禁 → registry → Go 任务服务进程内加载并推理；线二是 TFT（Temporal Fusion Transformer，时间序列预测）模型：导出 → 模型仓库 → Python 推理服务用 ONNX Runtime 推理。*

| | 线一：强化学习策略模型 | 线二：TFT 预测模型 |
| :--- | :--- | :--- |
| 模型 | 策略网络 25 → 64 → 64 → 21（Gemm → Relu → Gemm → Relu → Gemm → Softmax），离散动作分类 | Transformer 类，约 95 万参数 |
| 训练 | PyTorch，CPU 上多进程 DDP（Gloo） | PyTorch，单机 4×V100 DDP（NCCL） |
| 运行时 | Go 任务服务进程内，`onnx-go v0.5.0` 的 `gorgonnx`（纯 Go 实现，不需要带 C 共享库） | 独立推理服务，Python 3.8 + ONNX Runtime 1.19.2 |
| 调用 | 一个任务里对每个对象做批量决策，批大小默认 128 | 上游按批请求（每批 16–64 条） |

## 八、线一：强化学习策略模型

### 1. 导出与契约

- **导出**：只导出策略网络（Actor），`torch.onnx.export(policy_model, torch.randn(1, state_dim), path, input_names=["x"], output_names=["output"], dynamic_axes={"x": {0: "batch"}})`；输出是 `[batch, 动作数]` 的 float32，对每行取 argmax，再映射为动作。导出代码没有传 `opset_version`，取导出时 torch 的默认值。我们读了两个实际的 RL 制品：IR 8、opset 17、producer 是 pytorch 2.2.0 / 2.2.2，输入 `x [batch, 25]`，输出 `output [Softmaxoutput_dim_0, 21]` **[实测：读制品]**；输出的批维度没有和输入共用 `batch` 这个名字，因为 `dynamic_axes` 里只写了 `x`。
- **bundle（模型发布单元）里的契约**：`manifest.json` 记录制品校验和、输入列（25 列）、动作表（21 个动作）、ONNX 输入名 `x` 和输出名 `output`、输出语义（动作概率）、归一化责任方（归一化由消费方做，均值与方差记在 manifest 里）、版本（模型、特征、公式、仿真器四个版本，必须分开，否则“能加载但一行都不会被服务”）和制品血缘。
- **运行时指纹**：制品校验和 + 列 + 动作表。同样的 ONNX 字节，只要列顺序或动作表不同，就算不同的运行时模型。

### 2. 门禁与参考输出

- **8 项契约检查**：模型能否解析、是否只有一个名为 `x` 的输入和一个名为 `output` 的输出、输入维度、输出类别数（用 batch = 2 预热）、输出是否为有限值、归一化兼容性、输入列是否合法。带参考输出时，第 9 项是对拍。它只看结构与契约，**塌缩成常数输出的模型也能通过**，所以才需要参考输出和对拍。
- **参考输出 `reference.json`**：16 个状态（水库抽样的 8 个 + 均值 ± 3σ 的 8 个边界状态）。容差由消费方决定：概率绝对差 1e-6，归一化后的状态绝对 1e-6 加相对 1e-5；最大概率与次大概率之差 ≤ 2e-6 的状态不断言 argmax。真实训练机上（3 个 episode 的冒烟模型）16 个状态的最大概率差是 **6.71e-8**，容差的 1/15；负例：换一个形状相同的模型 16 个全对不上，概率改 +5e-6 门禁失败，+4e-7 通过 **[本地]**。
- **环境一致性**：C++ 训练环境对 Go 线上规则的 8 个构造用例逐日逐字段对拍，全部一致 **[实测]**。

### 3. Go 本地推理的实现（图 6）

<figure><img src="../../media/inference/onnx-and-onnx-runtime/37aec581768520f13471.svg" alt="进程内推理：实例池与 generation 切换" loading="lazy"><figcaption>进程内推理：实例池与 generation 切换</figcaption></figure>

*图 6　左：一批请求从实例池里取一个独占实例，补零到固定形状推理后归还；旧实现归还时丢弃并重建，新实现复用。右：加载新模型的步骤（正文里的八步在图中合并成了五步），失败就保持旧 generation。*

- **一个实例** = 一个 `gorgonnx.Graph` + `onnx.Model`；用存放实例指针的 `chan` 保证独占；取实例最长等 30 秒；批大小默认 128，池大小默认 100。
- **旧的归还行为**：归还时丢弃已用实例，并通过 `ants` 协程池异步解析、反序列化出一个新的；所以“不是复用池”，吞吐与重建、GC、补位强耦合。
- **复用路径**（通过配置开关启用，默认关闭）：每个 batch（含尾批）都构造 `batchSize × stateDim` 的缓冲区，空余行补零，只读取真实行的输出；用完归还；出错的实例丢弃并重建。单测覆盖了形状锁死的行为，报错是 `Node's expected shape is (128, 9). Got (37, 9) instead`。
- **加载与切换**：读 manifest（同一份字节算 sha256）→ 回放发布日志确认它是 champion 且哈希一致 → 校验 ONNX 与运行时配置的校验和、契约、列、归一化、动作表 → 检查线上能否提供全部输入列 →（bundle 带参考输出时）读并校验参考输出 → 指纹与当前 generation 相同则跳过 → 建候选池（先零张量热身；带参考输出时再在专用实例上跑 16 个参考状态）→ 原子切换；任一步失败，有健康的旧 generation 就继续用，没有才报错。旧 generation 等所有租约释放后才关闭池。参考输出这部分的代码是本地提交、未推送，Go 任务服务也没有“必须带参考输出”的开关 **[本地]**。

### 4. 性能数据（带测量条件）

| 事项 | 数据 | 条件与证据 |
| :--- | :--- | :--- |
| 实例创建 vs 热运行（微基准） | 创建实例 58,329 ns；冷运行 668,947 ns；热运行 424,498 ns，差 244,449 ns（冷运行的 36.5%）；分配次数少约 74% | Apple M1 Pro，`9→64→64→20` 的 fixture，合成数据 **[实测]** |
| 池复用（测试环境里的真实服务路径） | 平均 batch 耗时 2.844 → 1.881 ms（−33.9%，1.51×）；吞吐 29,201 → 44,185 样本/s（+51.3%）；失败与重试均为 0 | 测试环境、外部特征是 mock，各取前约 46 万样本等量归一化 **[实测]** |
| 批大小与池大小调优 | batch = 128 / pool = 100 基线 51,057 样本/s；batch = 192 + pool = 16 为 65,870 样本/s（+29.0%）；取实例耗时全部 ≤ 0.2 ms，池从未排队 | 测试环境，5 万个对象（共 75,120 行）、500 次推理调用、平均每次输入 150.2 行，复用开启 **[实测]** |
| 成本模型 | 总耗时 ≈ 0.366 ms × 批数 + 0.0104 ms/行 × 填充后的总行数；重复运行噪声 0.4%，拟合的预测误差约 ±4% | 五点拟合；早期两点拟合曾得到 0.47 ms，取 0.366 ms **[推算]** |
| 推理占任务比例 | 一次 243 分钟的任务里约 0.37 分钟，约 0.15% | 线上任务 **[实测]** |
| 离线仿真里的占比 | 约 4%–5%（ONNX 约 4%），复用后约 2%–4% | 合成负载、9 列旧式模型 **[实测]** |

**怎么读这些数字：** 1.51× 和 +29% 的基线不同，**不能相乘**；最优 batch 绑定约 150 行输入，输入变了要重扫；pool 从 100 降到 16 约 10% 的原因没有深究（猜测与 GC 或缓存有关，未验证）。

### 5. 观测

指标：推理耗时（按批推理、等待实例两个阶段统计）、推理批大小、实例池大小（空闲 / 总数）、推理结果计数（成功 / 重试 / 失败）、模型版本，以及实例池生效配置的回显。这些观测发现了两件事：一是批大小扫描里耗时单调下降、没有拐点，同时 Go 微基准（`-benchmem`）里 `allocs/op` 随批数下降约 8 倍，说明池没有复用；二是配置回显抓到过一次：192 那一轮生效的其实仍是上一轮的 160，该轮作废后重跑。

## 九、线二：TFT 模型

- **导出与交付**：rank 0 用样例输入导出 ONNX，输入为三组张量，输出名 `output`，batch 维动态（导出器可能裁掉未使用的输入，要查实际图签名）。一个版本包含模型、元数据、三类编码器和线上指标文件，由脚本打包并登记。**三个版本号**分别用于推理服务、模型仓库和业务模型。预测请求携带业务模型版本和输入。
- **数值检查**：批次 2（五个开关全开）与批次 1（三个开关）各自训练导出的两个 ONNX，在 5 组输入上最大差 8.2e-8 – 7.2e-7，阈值 1e-6，不逐位相同；这是两个 ONNX 之间的差，不是 PyTorch 对 ONNX 的对照，**没有自动的 PyTorch ↔ ONNX 校验** **[实测]**。
- **运行时**：ONNX Runtime 1.19.2；`intra_op_num_threads` 取自服务配置里单独设置的线程数，实际是 1，与命令行里 10 个 HTTP 线程无关 **[代码，已在测试 Pod 上核实]**。一次 `predict` 平均 549 ms，ONNX Runtime 只有 41 ms（约 7.5%），其余是 Python 前处理 **[实测]**（详见 <a href="https://trin9.github.io/python/python-gil/#%E4%B8%8B%E7%AF%87%E9%A1%B9%E7%9B%AE%E5%AE%9E%E8%B7%B5%E8%A6%81%E7%82%B9%E6%80%BB%E7%BB%93">GIL 笔记下篇</a>）。
- **版本错配静默失败**：一次线上故障中，四个分片近 30 分钟收到表示成功的状态码和空数据 **[文档：项目文档记录]**。
- **opset**：这条线导出的 opset 版本，文档里没有记录 **[待核实]**。

## 十、问题 — 原因 — 方案对照表（项目版）

| 问题 | 原因 | 方案 | 效果 / 证据 | 出处 |
| :--- | :--- | :--- | :--- | :--- |
| 批大小变了就报形状错误 | gorgonnx 实例第一次 `Run` 后输入形状锁死 | 复用路径：固定 `batchSize × stateDim`，补零，只读真实行 | 单测钉住；本次最小示例复现了同类报错 **[实测]** | 实现记录 |
| 并发出现数据竞争 | 实例不可并发共用；`uniq` 是包级变量，`uniq++` 无锁 | 每实例独占（`chan` 池）；上游问题记录在设计文档 | `-race` 下 workers = 8 起稳定复现，处理方式未定；本次最小示例也复现 **[实测]** | 设计文档；本笔记第五章 §4 |
| 吞吐低、GC 重 | 归还时丢弃实例并异步重建 | 复用路径 + 配置开关 | 1.51×、+51.3% 吞吐（测试环境、mock 特征） | 池复用实验 |
| 批大小、池大小凭经验 | 缺少成本模型 | 指标 + 扫描 + 成本模型 | batch = 192 + pool = 16 → +29.0% | 参数调优实验 |
| “配置没生效”没人发现 | 没有生效配置的回显 | 回显生效配置 | 抓到一次：192 那轮生效的仍是上一轮的 160，该轮作废重跑 | 参数调优实验 |
| 模型能加载但结果不对 | 契约漂移（列顺序、动作表、归一化） | manifest + 校验和 + 指纹 + 参考输出对拍 | 16 个状态最大概率差 6.71e-8；负例能被拒绝 | 模型注册与契约记录 |
| 新模型加载失败影响线上 | 直接替换 | 候选池先校验预热，原子切换，失败保持旧 generation | 测试环境的对象存储上新模型被拒后旧 generation 继续推理、任务成功 | 模型发布验证记录 |
| 推理优化“不值得” | 推理只占任务约 0.15% | 先量再改；价值在发现方法与建立观测 | — | 推理耗时测量 |
| TFT 预测服务慢 | Python 前处理占约 92%，模型只占 7.5% | 合并类别编码（通过配置开关启用） | HTTP p95 795–1,225 → 206–207 ms | 推理服务性能记录 |
| 版本错配静默返回空 | 三个版本号，缺少互相校验 | 后续可把版本校验加入加载与调用 | 线上故障 | 故障记录 |

## 十一、待验证的问题与风险

- **纯 Go 运行时的风险**：实例不可并发共用、第一次运行后形状锁死、包级变量的数据竞争（处理方式未定）；上游 `owulveryck/onnx-go` 于 2024-05-31 被作者归档，后来转给 Orama 组织恢复维护（模块路径没变，最新的 tag 仍是 v0.5.0，项目用的就是这个版本）**[文档]**。
- **`onnxruntime-go` 只有设计和 PoC 方案，没有做** **[设计]**；若做，要通过适配层接入，保证可回退、可对照。
- **opset 版本**：强化学习策略线已经读制品确认是 opset 17 / IR 8（见第八章）；TFT 线导出的 opset 文档没有记录 **[待核实]**。建议导出后把 opset、IR 版本、producer 写进 manifest。
- **特征与数值对拍**：真实的外部特征与 特征服务 之间的数值一致性没有验收；线上最终的乘数还会再乘品类倍率和需求频次倍率，结果可能不在动作表内。
- **发布与回滚**：registry 生产尚未启用；测试环境没做回滚演练（只有手册）；`canary` 只是状态标签；没有 last-known-good 与自动回滚 **[设计]**。
- **TFT 线**：没有自动的 PyTorch ↔ ONNX 校验；后续可用线上真实权重与真实请求做对照。

## 十二、常见追问与回答

**Q1：为什么要把策略模型导出成 ONNX，而不是在 Go 里直接调 Python？**
训练在 Python，线上任务是 Go；一个任务里要对大量对象批量决策，进程内推理省掉网络往返和序列化，也让模型版本跟着服务一起发布。ONNX 是一个中立的、可以被校验的交付物（可以算校验和、可以对拍）。代价是要自己管契约和数值一致性。

**Q2：为什么选纯 Go 的实现，而不是 ONNX Runtime 的 cgo 绑定？**
项目文档只描述了这个选择（纯 Go 实现），没有专门记录当初的理由；从事实看，它不需要带 `libonnxruntime` 共享库（文档里记录的主要障碍正是这条依赖链），而且策略网络只有 `Gemm / Relu / Softmax` 这几种算子，纯 Go 实现够用 **[推断]**。代价是上篇第五章第 4 节那三个问题，所以才有实例池、固定形状和后续的 ORT 评估。注意：ORT 方案目前只有设计，没有做 **[设计]**。

**Q3：怎么保证 Go 里的推理结果和 PyTorch 一致？**
三层：① 门禁检查结构与契约；② 训练侧导出 16 个固定的参考状态及 PyTorch 的输出，加载时在 Go 运行时里重算，容差由消费方决定（概率 1e-6，状态 1e-6 + 1e-5 相对）；③ 另外，“环境一致性对拍”（C++ 训练环境对 Go 线上规则）是另一件事：它验证的是仿真规则，不是推理数值。真实运行的最大概率差是 6.71e-8，但这个数字来自一个只训了 3 个 episode 的冒烟模型，真实产物只验证过结构门禁（8/8）。参考输出只覆盖 16 个状态，不覆盖线上特征的提供方；这部分代码目前是本地提交、未推送 **[本地]**。

**Q4：归一化为什么放在消费方，而不是写进 ONNX 图？**
项目的约定是 由消费方负责归一化：ONNX 图保持最简，均值与方差记录在 manifest 里，随模型一起版本化，由 Go 侧做 z-score。好处是图简单、算子少；代价是这份均值方差成了契约的一部分，必须用参考输出验证。这是设计取舍，文档没有记录更早的决策原因 **[设计]**。

**Q5：推理只占 0.15%，为什么还花力气做池复用？**
因为价值不在推理本身：它让我们发现池根本没有复用、建立了延迟 / 批大小 / 池占用 / 结果计数的观测，也找到了“批大小与输入行数绑定”的规律。仿真里推理占 4%–5%，这些经验在那里更有用。

**Q6：批大小怎么定？**
不要猜。用成本模型：总耗时 ≈ 固定开销 × 批数 + 单行开销 × 填充后的总行数。扫描一遍批大小得到拐点；最优值和输入的行数分布绑定，输入变了要重扫；池大小要和并发度一起看。

**Q7：模型加载失败怎么办？**
fail-closed：候选模型先校验、预热、跑参考状态，任一步失败都保持旧 generation；没有旧 generation（比如刚启动）才报错。旧 generation 等所有在途请求释放后才关闭。测试环境验证过“新模型被拒后旧版本继续推理、任务成功”。

**Q8：怎么回滚？**
通过 registry 的状态机和只追加的哈希链日志：回滚到一个曾经是 champion 的旧版本，并重新校验制品。但 测试环境没有做过回滚演练，只有手册，`canary` 也只是标签，生产也未启用 **[设计]**。

**Q9：ONNX 导出时最容易出什么错？**
batch 维没标成动态、数据相关的分支被固化、拿训练模式的输出当参考、导出器裁掉了未使用的输入、opset 版本与线上运行时不匹配（见上篇第三章：动态轴和控制流有实测，其余是通行经验）。

**Q10：TFT 服务为什么不换更快的运行时或 GPU？**
因为一次请求里模型计算只占约 7.5%，约 92% 在 Python 前处理（前处理是 Python 代码，执行时持有 GIL，这是依据代码的 **[推断]**，GIL 等待本身没有单独测）。换运行时或硬件只加速那一小块，还要多搬数据。实际做的是合并类别编码（HTTP p95 约降到原来的四分之一）。详见 GIL 笔记。

**Q11：线上 ONNX 版本错配怎么发现？**
目前发现不了：服务返回成功状态码和空数据，不报错。建议把三个版本号（服务、模型仓库、业务）当作契约，在加载与调用时互相校验，并对“返回空”设告警。

**Q12：如果要换成 ONNX Runtime，怎么做？**
用适配层把“加载、预热、`Run`”封装起来，保持输入输出契约不变；先做对照 PoC：数值对拍（参考输出）、批大小与吞吐、并发行为、内存；再决定是否切换。要额外评估共享库的部署（CGO、版本配套）。**[设计]**

---

# 附录与参考

## 附录 A：缩写与术语速查

| 缩写 / 术语 | 含义 |
| :--- | :--- |
| ONNX | Open Neural Network Exchange，开放神经网络交换格式 |
| ORT | ONNX Runtime，微软开源的 ONNX 推理运行时 |
| IR | Intermediate Representation，中间表示；`ir_version` 指文件格式版本 |
| opset | operator set，算子集；`opset_import` 声明模型需要的版本 |
| initializer | 图里的常量张量，一般是权重 |
| EP | Execution Provider，执行后端（CPU、CUDA、TensorRT 等） |
| 动态轴 / 符号维度 | 形状里写成名字（`dim_param`）而不是固定数值的维度，如 `batch` |
| protobuf | Protocol Buffers，Google 的序列化格式，ONNX 文件的底层格式 |
| cgo | Go 调用 C 代码的机制；使用时要 `CGO_ENABLED=1` 并有 C 编译器 |
| Gemm | 通用矩阵乘加算子（`Y = A·B + C`），全连接层导出后的常见形态 |
| trace | 导出时用示例输入把前向执行一遍，把经过的算子录成静态图 |
| 参考输出 | 训练侧导出的一批固定输入与对应输出，用来在加载时验证运行时的数值 |
| *以下只在下篇用到* | |
| TFT | Temporal Fusion Transformer，时序融合变换器，用于时间序列预测 |
| RL | Reinforcement Learning，强化学习 |
| Go 任务服务 / 在线推理服务 | 在自身进程内运行策略模型的任务服务 / 独立提供在线预测的服务 |
| bundle / registry | 一个模型版本的全部制品 / 记录模型发布状态的注册表（项目里的自研组件） |
| champion / candidate / canary | registry 状态机里的“当前线上版本 / 候选版本 / 灰度版本”（canary 目前只是状态标签） |
| 配置中心 / 测试环境 | 发布配置开关的组件 / 验证改动的环境 |
| 特征服务 | 项目里为线上特征与模型预测提供数据的服务 |
| DDP / Gloo / NCCL | 分布式数据并行 / CPU 集合通信库 / GPU 集合通信库，见 <a href="https://trin9.github.io/pytorch/pytorch-ddp/">通信笔记</a> |
| generation | 一组正在服务的模型池与 bundle；切换模型就是切换 generation |

---

## 附录 B：本笔记里验证过的实验

| 实验 | 环境 | 结果 |
| :--- | :--- | :--- |
| 手工构造 MLP，检查结构，ORT 与 numpy 对拍 | 本机，`onnx 1.19.1`、`onnxruntime 1.19.2` | 7,300 B，6 节点、6 权重、1,732 参数；batch 1/5/128 的最大绝对差 3e-8 / 1.2e-7 / 1.2e-7 |
| 四种错误输入的报错 | 同上 | 见第四章 §5 |
| 图优化级别（12 → 7 → 5 个节点） | 同上 | 输出与未优化时完全一致 |
| PyTorch 导出（动态轴 / 固定 batch / 控制流） | 训练机，torch 2.2.0a0，CPU | 默认 opset 17、IR 8；固定 batch 在 batch = 5 时报错；控制流被固化（−6 与 −4） |
| Go + `onnxruntime_go v1.38.0` + ORT 1.31.0 | 本机，arm64，cgo | batch 1/3/5 正确；8 goroutine × 2000 次无不一致；`-race` 无报告 |
| Go + `onnx-go v0.5.0`（gorgonnx） | 本机，arm64 | 结果一致；形状锁死；共享实例与包级变量的数据竞争 |
| Python 线程共用一个 ORT 会话 | 本机，8 性能核 + 2 能效核 | 8 线程吞吐约为单线程的 6.4 倍（4 遍重复的中位数，范围 6.1–7.3；见 GIL 笔记） |

没有验证的：真实项目线上数据、GPU 执行后端、量化、大模型的外部数据、TensorRT 与 OpenVINO。

---

## 参考与延伸阅读

- **ONNX：** [ONNX Concepts](https://onnx.ai/onnx/intro/concepts.html)；[IR 规范](https://onnx.ai/onnx/repo-docs/IR.html)；[版本管理](https://github.com/onnx/onnx/blob/main/docs/Versioning.md)；[外部数据](https://github.com/onnx/onnx/blob/main/docs/ExternalData.md)。
- **ONNX Runtime：** [文档首页](https://onnxruntime.ai/docs/)；[图优化](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)；[线程管理](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)；[执行后端](https://onnxruntime.ai/docs/execution-providers/)；`InferenceSession::Run` 线程安全的源码注释见 [inference_session.h](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/session/inference_session.h)。
- **PyTorch 导出：** [torch.onnx（2.2）](https://docs.pytorch.org/docs/2.2/onnx.html)。
- **Go 实现：** [yalue/onnxruntime_go](https://github.com/yalue/onnxruntime_go)；[onnx-go](https://github.com/oramasearch/onnx-go)（原 `owulveryck/onnx-go`，2024-05-31 被作者归档，后转给 Orama 恢复维护；模块路径不变，最新 tag 仍是 v0.5.0）；[AdvancedClimateSystems/gonnx](https://github.com/AdvancedClimateSystems/gonnx)。
- **可视化：** [Netron](https://netron.app)。
- **相关笔记：** <a href="https://trin9.github.io/python/python-gil/">GIL 笔记</a>（ONNX Runtime 的 `run` 释放 GIL、推理服务里的线程与进程）；<a href="https://trin9.github.io/pytorch/pytorch-ddp/">DDP 与通信</a>。
