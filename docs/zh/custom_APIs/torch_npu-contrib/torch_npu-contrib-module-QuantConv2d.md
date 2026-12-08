# torch_npu.contrib.module.QuantConv2d

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id3 -->

## 功能说明

- API功能：为用户提供Conv2d算子量化相关功能。

- 计算公式：

  ![QuantConv2d量化卷积计算公式，说明量化参数参与卷积运算的数学表达](../../figures/zh-cn_formulaimage_0000001855947305.png)

## 函数原型

```python
torch_npu.contrib.module.QuantConv2d(in_channels, out_channels, kernel_size, output_dtype, stride=1, padding=0, dilation=1, groups=1, bias=True, offset=False, offset_x=0, round_mode="rint", input_dtype=None, weight_dtype=None, device=None, dtype=None)
```

## 参数说明

**计算参数**

- **in_channels**（`int`）：必选参数，Conv2d输入的通道值。
- **out_channels**（`int`）：必选参数，Conv2d输出的通道值。
- **kernel_size**（`int`/`tuple`）：必选参数，卷积核大小，支持单个数字输入或者2维tuple输入。当前仅支持kernel_size范围为[1, 255]。
- **output_dtype**（`torch.dtype`）：必选参数，输出数据类型，当前仅支持`torch.float16`。
- **stride**（`int`/`tuple`）：可选参数，默认值为1，Conv2d的stride，支持单个数字输入或者2维tuple输入。当前仅支持stride范围为[1, 63]。
- **padding**（`int`/`tuple`）：可选参数，默认值为0，Conv2d的padding，支持单个数字输入或者2维tuple输入。当前仅支持padding范围为[0, 255]。
- **dilation**（`int`/`tuple`）：可选参数，默认值为1，Conv2d的dilation，支持单个数字输入或者2维tuple输入。当前仅支持dilation范围为[1, 255]。
- **groups**（`int`）：可选参数，默认值为1，Conv2d的groups。当前仅支持取1。
- **bias**（`bool`）：可选参数，默认值为True，代表是否需要bias计算参数。如果设置成False，则bias不会加入QuantConv2d计算。
- **offset**（`bool`）：可选参数，默认值为False，**预留参数，暂未使用**。
- **offset_x**（`int`）：可选参数，默认值为0，补的pad中填入的实际值。

     示例：如果`padding`为[1,1]，`offset_x`为1，fmap变化如图所示：

    ![padding取1且offset_x为1时fmap在补pad边界填入实际值的示意图](../../figures/zh-cn_image_0000001809304238.png)

- **round_mode**（`string`）：可选参数，默认值为"rint"。**预留参数，暂未使用**。
- **device**（`torch.device`）：可选参数，默认值为None。**预留参数，暂未使用**。
- **input_dtype**（`torch.dtype`）：可选参数，传给`torch_npu.npu_quant_conv2d`的输入数据类型。默认值为None，由算子根据输入张量类型处理。
- **weight_dtype**（`torch.dtype`）：可选参数，传给底层算子的权重数据类型。默认值为None，由算子根据权重张量类型处理。
- **dtype**（`torch.dtype`）：可选参数，默认值为None。**预留参数，暂未使用**。

**计算输入**

**quant_conv2d_input**（`Tensor`）：数据类型支持`torch.int8`，数据格式支持$NCHW$，shape为4维。

## 变量说明

- **weight**（`Tensor`）：数据类型支持`torch.int8`。数据格式支持$NCHW$，shape为4维。
- **scale**（`Tensor`）：数据类型支持`torch.float32`和`torch.int64`。数据格式支持$ND$，shape是1维(n,)，其中n与`weight`的`out_channels`一致。
- **bias**（`Tensor`）：可选参数。数据类型支持`torch.int32`，数据格式支持$ND$，shape支持1维(n,)，n与`weight`的`out_channels`一致。

## 输出说明

`Tensor`

代表QuantConv2d的计算结果：

- 如果output_dtype为`torch.float16`，输出的数据类型为`torch.float16`。
- 如果output_dtype非以上数据类型，则不支持。

## 约束说明

- 该接口支持推理场景下使用。
- 该接口仅支持PyTorch静态图模式在线推理。

<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：不支持输出中w轴为1的场景。
<!-- end id4 -->

## 调用示例

图模式调用：

示例使用TorchAir后端编译静态图，输入是一个64×64的单通道int8特征图。将3×3权重（`weight`）、量化系数（`scale`）和偏置（`bias`）绑定到模块后执行推理。

```python
import torch
import torch_npu
import torchair as tng

from torchair.configs.compiler_config import CompilerConfig
from torch_npu.contrib.module import QuantConv2d


torch_npu.npu.set_device(0)
config = CompilerConfig()
npu_backend = tng.get_npu_backend(compiler_config=config)

fmap = torch.randint(-1, 1, (1, 1, 64, 64), dtype=torch.int8).npu()
weight = torch.randint(-1, 1, (1, 1, 3, 3), dtype=torch.int8).npu()
scale = torch.rand((1,), dtype=torch.float32).npu()
bias = torch.randint(-1, 1, (1,), dtype=torch.int32).npu()

model = QuantConv2d(in_channels=1, out_channels=1, kernel_size=(3, 3), output_dtype=torch.float16).npu()
model.weight.data = weight
model.scale.data = scale
model.bias.data = bias

with torch.no_grad():
    static_graph_model = torch.compile(model, backend=npu_backend, dynamic=False)
    output = static_graph_model(fmap)
print("static graph result: ", output)
```

输出是形状为 `(1, 1, 62, 62)`的float16张量。
