---
title: ONNX 与 ONNX Runtime：格式、原理与在 Go 进程内推理
date: 2026-12-11
description: 从模型格式、导出和数值校验讲到 ONNX Runtime 会话，以及在 Go 进程内做推理的几条路线。
tags:
  - ONNX
sourceId: ae70bdfd0e13a9a744fc89451d25abcdc6c1b54083ec10261db577b7897dafe3
---

---

## 全景：一个模型从训练到推理要经过哪些环节

<figure><img src="../../media/inference/onnx-and-onnx-runtime/b0f54edb0aecc14feaca.svg" alt="ONNX 全景：从训练框架到运行时再到硬件" loading="lazy"><figcaption>ONNX 全景：从训练框架到运行时再到硬件</figcaption></figure>

*图 1　格式是中立的：训练框架导出（或转换）成一个 `.onnx` 文件，文件里只有计算图、权重和输入输出的类型信息；运行时加载它，按执行后端把计算交给 CPU、GPU 等硬件；调用方通过各语言的绑定使用运行时。*

图 1 里有三件事要分清：**文件**（ONNX，只描述模型）、**运行时**（ONNX Runtime 等，负责执行）、**调用方**（Python / Go / C++ 程序，负责准备输入、解释输出）。后面各章分别讲这三层：

| 章节             | 回答的问题                                 |
| :------------- | :------------------------------------ |
| 一、ONNX 是什么     | 为什么需要它，它做什么、不做什么                      |
| 二、格式与原理        | 文件里有什么，算子集（opset）怎么管版本，形状与大模型怎么表示     |
| 三、导出与验证        | 怎样从 PyTorch 得到 ONNX，有哪几个常见坑，导出后必须验证什么 |
| 四、ONNX Runtime | 会话内部做了什么，图优化、执行后端、线程与并发怎么用            |
| 五、在 Go 进程里推理   | 三条路线怎么选，最小示例，纯 Go 实现的坑，工程清单           |
| 六、项目经验         | 真实项目里遇到的问题与解决方案                       |

---

# ONNX 与 ONNX Runtime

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

---

## 二、格式与原理

> **本章要点：** 一个 `.onnx` 文件就是一个 protobuf 序列化的 `ModelProto`。图由“节点（算子）+ 张量名”连接而成，权重是 `initializer`；模型声明自己需要的算子集版本（opset），运行时据此解释每个算子；形状里的符号维度让一个文件可以接受不同的 batch。

### 1. 文件里有什么

<figure><img src="../../media/inference/onnx-and-onnx-runtime/2968a528365814d227af.svg" alt="一个 .onnx 文件里有什么：以一个三层 MLP 为例" loading="lazy"><figcaption>一个 .onnx 文件里有什么：以一个三层 MLP 为例</figcaption></figure>

*图 2　左边是文件的 protobuf 层次，右边是例子的计算图。例子是手工构造的 MLP：16 → 32 → 32 → 4，最后接 Softmax；文件 7,300 字节，6 个节点、6 个权重张量、1,732 个参数。

按 ONNX 的 IR 规范，各层的主要字段是：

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

输出：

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

每个算子由三元组 **（domain, op_type, since_version）** 标识。同一个算子的语义如果变了，就会以新的 `since_version` 出现；模型通过 `opset_import` 声明“用某个域的第几版算子集”，运行时按这个版本解释每个节点。规范里的原则是：**算子的语义变化必须引入新的算子版本**，所以已经导出的老模型不会因为运行时升级而悄悄改变含义。

要点：

- **IR 版本和 opset 版本是两回事。** IR 版本管文件格式（字段怎么存），opset 版本管算子的集合与语义。排查“模型加载不了”时要两个都看：运行时可能不支持太新的 IR，或者不支持模型要求的算子集。
- **`ai.onnx` 是标准域，`ai.onnx.ml` 放传统机器学习算子，厂商可以有自己的域。** 例子：我们在第四章会看到，ONNX Runtime 优化后的图里出现了 `com.microsoft::FusedGemm`，这是 ONNX Runtime 自己的融合算子，**不属于标准 ONNX**（图里出现 `FusedGemm` 是 ）；优化后保存下来的模型，换一个运行时可能就读不了。
- **导出时选的 opset 会被写进文件。** PyTorch 2.2 的导出器默认 opset 是 17，导出的文件是 IR 8、`producer_name` 为 `pytorch` 。老运行时可能不认太新的 opset，这是线上和训练环境版本不一致时的常见故障点。

### 3. 张量、类型与形状

- **数据类型**：浮点（`float16/32/64`、`bfloat16`，以及较新的 `float8` 系列）、有符号与无符号整数（`int8` 到 `int64`、`uint8` 到 `uint64`，较新的版本还有 4 位整数和 4 位浮点（IR 规范的主分支里还加了 2 位整数））、`bool`、`string`、复数。
- **形状里的维度有三种写法**：固定值（`dim_value`，如 16）、符号名（`dim_param`，如 `"batch"`，表示“这一维不固定”），或者什么都不写（未知维度，且与别的未知维度无关）。**要让一个模型支持任意 batch，导出时必须把 batch 维标成符号维度**，否则它会被固定成示例输入的大小（第三章有实测）。

### 4. 子图与控制流

分支和循环用 `If`、`Loop`、`Scan` 这类算子表达，分支体和循环体是嵌套的子图 。旧版 tracing 可能只录下示例输入实际走过的分支。如果用现在的 `torch.export` 路径导出依赖张量数值的分支，可以用 `torch.cond` 显式表达，再确认导出的图和两条路径的输出。[PyTorch 控制流导出示例](https://docs.pytorch.org/tutorials/beginner/onnx/export_control_flow_model_to_onnx_tutorial.html)

### 5. 大模型与外部数据

protobuf 单个文件有大小上限（约 2 GB），所以大模型把权重放到**外部文件**里：`TensorProto` 的 `data_location` 设为 `EXTERNAL`，`external_data` 里用键值对写明 `location`（相对于模型文件所在目录的路径）、`offset`、`length`、`checksum`；规范要求 `location` 里的 `..` 要被去掉，防止路径逃逸。搬运模型时别忘了把外部数据文件带上。

---

## 三、怎样得到 ONNX：导出与验证

> **本章要点：** 导出器用示例输入捕获前向计算，再转换成 ONNX 图。要检查三件事：batch 维有没有标成动态、输入相关的控制流是否按预期保留、模型是不是在推理模式。导出之后做结构检查、与原框架数值对拍，并用多个 batch 大小验证。

### 1. PyTorch 的两种导出器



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

导出的文件中：opset 17、IR 8、`producer_name` 为 `pytorch`、版本 2.2.0；三个 `nn.Linear` 变成 3 个 `Gemm`，两个 ReLU 变成 2 个 `Relu`，`Softmax` 保持不变，共 6 个权重张量。

### 2. 三个最常见的坑

**（1）没标动态轴，batch 被固定。** `b_fixed.onnx` 导出时示例输入的 batch 是 2，于是输入形状就是固定的 `[2, 16]`；用 batch = 5 去跑，ONNX Runtime 直接报错 **[实测]**：

```text
[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: x for the following indices
 index: 0 Got: 5 Expected: 2
 Please fix either the inputs/outputs or the model.
```

而 `a_dynamic.onnx`（标了 `dynamic_axes`）batch = 2 和 5 都能跑。

**（2）Python 的控制流被固化。** 在这里的 TorchScript tracing 路径中，导出器只录下示例输入走过的那条路径。下面的模型用全正数输入导出，图里只剩一个“乘 2”的 `Mul`，PyTorch 还给出了 `TracerWarning`（“把张量转成 Python 布尔值可能让 trace 不正确”）。换一个负数输入时，结果不符合预期：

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


**（3）模型状态与输入签名。** 导出前先 `model.eval()`。导出器的 `training` 参数默认就是推理模式（`TrainingMode.EVAL`），所以导出本身一般不会因为没切 eval 而出错；真正的陷阱是**拿训练模式下的 PyTorch 输出当参考**去对拍（Dropout 还开着，永远对不上）。导出器还可能裁掉没被用到的输入，所以接入运行时时以**导出后的图签名**为准，可以打印 `graph.input`。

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

验证方法是：在训练机器上导出，同时保存 PyTorch 对一个固定输入（batch = 2）的输出；在本机用 ONNX Runtime 对同一个输入推理，最大绝对差是 **3e-8**。几点判断标准：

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

ORT 的图优化分级别：

| 级别 | 做什么 | 适用 |
| :--- | :--- | :--- |
| `ORT_ENABLE_BASIC` | 常量折叠、删除冗余节点（Identity、Dropout 等）、保持语义的融合（如 Conv + BatchNorm） | 所有执行后端，在划分之前 |
| `ORT_ENABLE_EXTENDED` | 更复杂的融合：Gemm + 激活、注意力、LayerNorm、GELU 等（官方文档还把 MatMul + Add 列在这一级，但我们在 1.19.2 上实测，BASIC 就已经把它融合成了 Gemm；据审阅时核对的 1.19.2 源码，它注册在第一级） | 主要是 CPU、CUDA 等，在划分之后 |
| 布局优化（`ORT_ENABLE_ALL` 才包含） | 如 NCHWc 布局转换 | 只在 CPU 上 |
| `ORT_DISABLE_ALL` | 关闭所有优化 | 排障、对比 |

默认是**全部开启**。我们造了一个“没有融合”的图（导出器常见的写法：`MatMul` + `Add`，再加一个 `Identity` 和一个可常量折叠的 `Add`），让 ORT 在不同级别下把优化后的图存出来再数节点：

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

优化后的模型可以存下来离线复用，但它**绑定了做优化时的执行后端和硬件**（比如含 `FusedGemm` 的图只有 ORT 认识，GPU 上优化的图不能放到 CPU 机器上跑）。对外交付的仍应该是优化前的标准 ONNX。

### 3. 执行后端（Execution Provider）

ORT 用“执行后端”把子图交给不同硬件和库：CPU、CUDA、TensorRT、DirectML、OpenVINO、CoreML 等。创建会话时传入一个按优先级排列的列表，ORT 先让优先级高的后端“认领”它支持的子图，剩下的回退到 CPU。

### 4. 线程与并发

<figure><img src="../../media/inference/onnx-and-onnx-runtime/e0125a8782314ca6e1a7.svg" alt="ONNX Runtime 里的三层并行：请求之间、算子之间、算子之内" loading="lazy"><figcaption>ONNX Runtime 里的三层并行：请求之间、算子之间、算子之内</figcaption></figure>

_图 4　三层并行互相独立。① 请求之间由调用方的线程决定；② 算子之间要求同一次 `Run` 里有互不依赖的节点；③ 算子之内是把一个算子的计算切成几块。底部三行是纯 CPU 推理上的取舍，各层的实测数字见本节后面的表。第③层图里的横条只是示意：实际按行切还是按列切，由矩阵的形状决定（见下）。_

| 层                    | 谁在并行                                   | 谁来控制                                                     | 在一个 MLP（`Gemm → Relu → Gemm → Relu → Gemm → Softmax`）上 |
| :------------------- | :------------------------------------- | :------------------------------------------------------- | :----------------------------------------------------- |
| **① 请求之间**           | 调用方的多个线程，各自调用 `Run`；**每次 `Run` 执行整张图** | 调用方自己（Python 线程、Go goroutine）；ORT 没有对应的参数                | 线程 A、B、C 各拿一批输入，各自把 6 个节点从头跑到尾，共用同一个会话                 |
| **② 算子之间**（inter-op） | **同一次 `Run` 里**互不依赖的节点同时执行             | `execution_mode = ORT_PARALLEL` 加 `inter_op_num_threads` | 这个 MLP 是一条链，每个节点都要等上一个节点的输出，**没有可并行的节点**               |
| **③ 算子之内**（intra-op） | **一个算子**的计算被切成几块，交给线程池里的几个线程           | `intra_op_num_threads`                                   | 每个 `Gemm` 的输出矩阵切成几块并行计算；`Relu` 这类逐元素算子也能切，太小的算子不值得切    |

**一个常见的误解**是把 inter-op 理解成“线程 A 调 `Gemm`、线程 B 调 `Gemm + Relu`、线程 C 调 `Relu`”。算子不会被单独拿来调用：调用的单位永远是**整张图的一次 `Run`**。如果 A、B、C 是你自己的三个线程，那是第①层（请求之间）；第②层要求**同一次 `Run`** 里有彼此独立的节点（比如两条并行的支路），节点之间只要有数据依赖（`Relu` 要等 `Gemm` 的输出）就必须先后执行。另外，两个线程池都**属于会话**：创建会话时建好，会话里所有并发的 `Run` 共用它们。

**第③层具体是怎么切的？** 就是把一次矩阵乘按**输出**切开，分给几个线程（以 1.19.2 的 CPU 矩阵乘内核 MLAS 为例）：

- 切的是输出矩阵 C（M×N），而且是**一维切**：N 比 M 大时按列切，否则按行切（源码注释里写的是 1D partition，对“瘦”矩阵够用）。每个线程读整个 A 和 B 里自己需要的部分，写 C 里属于自己的那一块。**归约维 K 不切**，所以线程之间不需要合并部分和，只在算子结束时汇合。
- 每个线程内部还有另一层“分块”（按 K、N 分块，并把 B 重排成适合缓存的形状），那是为了缓存效率，和并行无关。
- 逐元素算子（如 `Relu`）按元素区间切，同样由每个算子按自己的计算量决定拆不拆、拆几份。

这和 tensor parallel 是**同一类思路**（把权重矩阵切开），区别在于发生在一台机器的共享内存里：

| | intra-op 线程（一台机器内） | tensor parallel（多设备） |
| :--- | :--- | :--- |
| 怎么切 | 按 N 切相当于 column-parallel；按 M 切相当于对 batch 行做数据并行；没有按 K 切（row-parallel） | column-parallel 和 row-parallel 都有 |
| 数据在哪 | 同一块共享内存，线程直接读写 | 各设备显存里只有自己的权重分片 |
| 怎么汇合 | 不需要通信，等线程结束即可 | 要集合通信（all-gather / all-reduce） |
| 为什么切 | 让单个算子在多核上更快（降延迟） | 大权重放得下，多卡一起算 |

下表是 ORT 里和这三层有关的开关：

| 选项                     | 含义                                     | 默认               |     |
| :--------------------- | :------------------------------------- | :--------------- | --- |
| `intra_op_num_threads` | 一个算子内部的并行线程数                           | 0 = 物理核数         |     |
| `inter_op_num_threads` | 算子之间的并行线程数，只有 `ORT_PARALLEL` 模式才会创建    | 每个物理核一个          |     |
| `execution_mode`       | `ORT_SEQUENTIAL`（顺序执行）或 `ORT_PARALLEL` | `ORT_SEQUENTIAL` |     |
| `allow_spinning`       | 空闲线程是否自旋等待（更快，更费 CPU）                  | 开                |     |

以上来自官方的线程管理文档。文档还建议一般不要手动设置线程亲和性，让操作系统调度；多个会话时可以用全局线程池避免各自的线程池互相抢核。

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

### 5. 输入的错误类型

给不同的错误输入时，ORT 的报错如下，排查时可以对号入座：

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
4. **执行后端与精度**：GPU / TensorRT、`float16` 或 `int8` 量化可以显著提速，但量化是有损的，要重新验证精度。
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

图 4 里三条路线的关键事实（来自各项目的 README，版本以你实际使用的为准）：

| 路线 | 代表实现 | 关键事实 |
| :--- | :--- | :--- |
| A | `yalue/onnxruntime_go` | 需要 cgo；**不在编译期链接** ONNX Runtime，而是运行时加载共享库，用 `SetSharedLibraryPath` 指定路径（README 建议总是显式设置）；它的头文件对应某个 ORT 版本，README 说明“很可能只能配合那个版本的共享库使用”（v1.38.0 对应 ORT 1.31.0）；测试过 CUDA、TensorRT、CoreML 等后端；`AdvancedSession` 在创建时绑定输入输出张量，`DynamicAdvancedSession` 允许每次 `Run` 时再传 |
| B | `owulveryck/onnx-go`（`gorgonnx` 后端）、`AdvancedClimateSystems/gonnx` | 都是 Go 实现。`onnx-go` 的 README 说导入规范是“部分实现”，`gorgonnx` 基于 Gorgonia，“Gorgonia 没有实现 ONNX 的所有算子，所以模型库里的大多数模型都跑不起来”，API 标为实验性；原作者于 2024-05-31 归档了该仓库，后来仓库转给 Orama 组织恢复维护（原地址现在会跳转到 `oramasearch/onnx-go`；Go 模块路径没变，最新的 tag 仍是 2019 年发布的 v0.5.0）。`gonnx` 说明目前在实现 opset 13，覆盖不完整，只做推理 |
| C | Triton、ONNX Runtime 的服务封装、自建 Python 服务等 | 取决于服务里的运行时 |

### 3. 路线 A：最小示例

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

结果：

- 同一个会话分别用 batch = 1、3、5 运行，输出形状分别是 `[1 4]`、`[3 4]`、`[5 4]`；第一行输出是 `[0.813576 0.013428 0.066050 0.106946]`，与 Python 里 ONNX Runtime 1.19.2 对同一输入的结果**打印到 6 位小数时相同**。
- 8 个 goroutine 共用这**一个**会话，各跑 2000 次，与单线程结果逐元素比对，不一致的次数为 0；用 `go build -race` 编译运行，没有数据竞争报告。
- 注意事项：张量要手动 `Destroy`，否则泄漏（它们的内存在 C 侧）；共享库版本要与 `onnxruntime_go` 版本配套；输入的 `dtype`、形状、名字必须与模型一致，否则报错信息和第四章的表一样。

### 4. 路线 B：纯 Go 解释器

最小用法（`onnx-go v0.5.0` + `gorgonnx`）：

```go
backend := gorgonnx.NewGraph()
model := onnx.NewModel(backend)
if err := model.UnmarshalBinary(modelBytes); err != nil { panic(err) }   // 加载并建图
model.SetInput(0, tensor.New(tensor.WithShape(batch, 16), tensor.WithBacking(data)))
backend.Run()                                                            // 执行
outs, _ := model.GetOutputTensors()                                      // outs[0].Data().([]float32)
```

用同一个模型（opset 13、IR 8）运行，第一行输出与路线 A、Python 完全一致，说明对简单的 `Gemm / Relu / Softmax` 网络它是可用的。但在最小示例里**复现了三个需要警惕的现象**：

1. **第一次运行之后，输入形状被锁死。** 同一个实例先跑 batch = 3，再跑 batch = 5 或 1，直接报错：

   ```text
   Failed to execute instruction Reshape(3, 4) ... Shape mismatch. Input shape is (5, 4). Expected (3, 4)
   ```

   所以每个实例只能处理它第一次见到的形状；变长的批要补零到固定形状（并且只取真实的行）。

2. **同一个实例不能被多个 goroutine 同时用。** 8 个 goroutine 共用一个实例，`go build -race` 立刻报数据竞争（在设置输入的路径上，写同一块节点状态）。不加 `-race` 时也不安全：共用一个实例的 6 次运行**全部失败**，报错五花八门——`Cannot compile an empty graph`、`root node is nil`、`root node is not a tensor`、`index out of range`、`nil pointer dereference`，有一次直接崩溃：`fatal error: concurrent map read and map write`。

3. **即使每个 goroutine 一个实例，并发运行仍有数据竞争。** 竞争点在一个**包级的计数器**：库里为表达式图的节点生成唯一名字，写的是 `var uniq int` 和 `uniq++`（读—改—写，没有加锁，也不是原子操作）。这还不是唯一的竞争点：`-race` 的报告同样指向 gorgonnx 的建图与运行路径（`graph.go`、`graph_walk.go`）和 Gorgonia 内部（`node.go`、`op.go`）。 这两个计数器只用来给节点起名字、编号（调试和画图用），不参与数值计算，其后果是**名字或编号重复**，而不是算错。

对策（对第 2、3 点）：要么把调用串行化（用互斥锁，失去并行），要么换成路线 A；只把计数器改成原子操作是不够的：`-race` 的报告还指向 Gorgonia 内部的其他共享状态，要彻底解决得改上游，或者把实例隔离到不同的进程里 **[推断]**。再加上上游已归档、算子覆盖有限，**选这条路线要把它当成“有已知限制的实现”，并配套测试（形状、并发、数值对拍）**。


**两条路线的对比**：
在一台 Linux x86_64 机器上，同一个三层全连接的小网络（几十个隐藏单元）、每次调用一百多行、多个 goroutine 并发：ONNX Runtime（一个共享会话，`intra = 1`）的吞吐是这个纯 Go 解释器（每个 goroutine 独占实例）的 8–21 倍，单次调用的 p50 从 1.2–3.3 ms 降到 0.08–0.18 ms，每百万行消耗的 CPU 低一到两个数量级；调用越小倍数越大（二十行一次调用时 27–32 倍），因为纯 Go 解释器要补零到固定形状。两者输出与 PyTorch 参考的最大概率差分别是 7.5e-9（ORT）和 5.2e-8（纯 Go），动作只在“前两名概率相等”的平局上可能不同；ORT 的结果与批怎么切、是否补零无关，并发下逐位不变。



## 参考与延伸阅读

- **ONNX：** [ONNX Concepts](https://onnx.ai/onnx/intro/concepts.html)；[IR 规范](https://onnx.ai/onnx/repo-docs/IR.html)；[版本管理](https://github.com/onnx/onnx/blob/main/docs/Versioning.md)；[外部数据](https://github.com/onnx/onnx/blob/main/docs/ExternalData.md)。
- **ONNX Runtime：** [文档首页](https://onnxruntime.ai/docs/)；[图优化](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html)；[线程管理](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)；[执行后端](https://onnxruntime.ai/docs/execution-providers/)；`InferenceSession::Run` 线程安全的源码注释见 [inference_session.h](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/session/inference_session.h)。
- **PyTorch 导出：** [torch.onnx（2.2）](https://docs.pytorch.org/docs/2.2/onnx.html)。
- **Go 实现：** [yalue/onnxruntime_go](https://github.com/yalue/onnxruntime_go)；[onnx-go](https://github.com/oramasearch/onnx-go)（原 `owulveryck/onnx-go`，2024-05-31 被作者归档，后转给 Orama 恢复维护；模块路径不变，最新 tag 仍是 v0.5.0）；[AdvancedClimateSystems/gonnx](https://github.com/AdvancedClimateSystems/gonnx)。
- **可视化：** [Netron](https://netron.app)。
- **相关笔记：** <a href="https://trin9.github.io/python/python-gil/">GIL 笔记</a>（ONNX Runtime 的 `run` 释放 GIL、推理服务里的线程与进程）；<a href="https://trin9.github.io/pytorch/pytorch-ddp/">DDP 与通信</a>。
