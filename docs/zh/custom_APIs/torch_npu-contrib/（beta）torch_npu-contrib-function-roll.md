# （beta）torch_npu.contrib.function.roll

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id4 -->

## 功能说明

使用NPU亲和写法替换Swin Transformer中的原生roll。

## 函数原型

```python
torch_npu.contrib.function.roll(x, shifts, dims)
```

## 参数说明

- **x** (`Tensor`)：必选参数，形状为 `(N, H, W, C)` 的四维输入张量。
- **shifts** (`Tuple` of `ints`)：必选参数，两个整数，分别表示第1维和第2维上的环形位移。负值反向滚动，位移超过该维度大小时按维度大小取模。
- **dims** (`Tuple` of `ints`)：必选参数，请传入 `(1, 2)`。当前实现固定在第1、2维上滚动。

## 返回值说明

`Tensor`

滚动之后的结果。

## 约束说明

`x`为按 `(N, H, W, C)`排列的4维张量。`shifts`和`dims`的长度均为2。

## 调用示例

```python
# 沿示例指定的维度移动元素，从末尾移出的元素回到相应维度的开头。
import torch, torch_npu
from torch_npu.contrib.function import roll
input1 = torch.randn(32, 56, 56, 16).npu()
shift_size = 3
shifted_x_npu = roll(input1, shifts=(-shift_size, -shift_size), dims=(1, 2))
print(shifted_x_npu.shape)
```

输出示例如下：

```text
torch.Size([32, 56, 56, 16])
```
