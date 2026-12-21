# （beta）torch\_npu.fast\_gelu

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->

## 功能说明

快速高斯误差线性单元激活函数（Fast Gaussian Error Linear Units activation function），对输入的每个元素计算FastGelu。支持FakeTensor模式。

## 函数原型

```python
torch_npu.fast_gelu(self) -> Tensor
```

## 参数说明

**self**（`Tensor`）：必选参数，待进行FastGELU计算的输入张量，最多支持8维。各产品支持的数据类型见[torch_npu.npu_fast_gelu](torch_npu-npu_fast_gelu.md)的参数说明。输出形状和数据类型与输入一致。

## 调用示例

示例一：

```python
# 顺序打印随机输入以及FastGELU计算结果。
import torch
import torch_npu
x = torch.rand(2).npu()
print(x)
print(torch_npu.fast_gelu(x))
```

一次运行的输出：

```text
tensor([0.5991, 0.4094], device='npu:0')
tensor([0.4403, 0.2733], device='npu:0')
```

示例二：

```python
# 用FakeTensorMode检查算子输出的形状和设备等元信息，无需执行NPU数值计算。
import torch
import torch_npu
from torch._subclasses.fake_tensor import FakeTensorMode
with FakeTensorMode():
    x = torch.rand(2).npu()
    torch_npu.fast_gelu(x)
```

一次运行的输出：

```text
# FakeTensor模式
FakeTensor(..., device='npu:0', size=(2,))
```
