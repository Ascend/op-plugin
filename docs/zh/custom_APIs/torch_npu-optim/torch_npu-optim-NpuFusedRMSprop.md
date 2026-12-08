# torch_npu.optim.NpuFusedRMSprop

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id4 -->

## 功能说明

通过张量融合实现的高性能RMSprop优化器，核心功能和`torch.optim.RMSprop`兼容。

RMSprop的功能和原理可参考[RMSprop](https://pytorch.org/docs/stable/generated/torch.optim.RMSprop.html#rmsprop)。

## 函数原型

```python
class torch_npu.optim.NpuFusedRMSprop(params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0, momentum=0, centered=False)
```

## 参数说明

- **params** (`iterable`)：必选参数，模型参数或模型参数组。
- **lr** (`float`)：可选参数，学习率，默认值为1e-2。`lr`的值小于0时，打印“ValueError”异常信息。
- **alpha** (`float`)：可选参数，平滑常量，默认值为0.99。`alpha`的值小于0时，打印“ValueError”异常信息。
- **eps** (`float`)：可选参数，作为分母防止除零错误，提高数值稳定性，默认值为1e-8。`eps`的值小于0时，打印“ValueError”异常信息。
- **weight_decay** (`float`)：可选参数，权重衰减，默认值为0。`weight_decay`的值小于0时，打印“ValueError”异常信息。
- **momentum** (`float`)：可选参数，动量因子，默认值为0。`momentum`的值小于0时，打印“ValueError”异常信息。
- **centered** (`bool`)：可选参数，计算中心RMSprop，梯度将被方差的估计值归一化，默认值为False。

## 返回值说明

类型为`NpuFusedRMSprop`的对象。

## 约束说明

`NpuFusedRMSprop`的实现机制要求`params`中的每一个模型参数对象在使用过程中不能被重新申请，否则将导致无法预料的结果。引起模型参数对象被重新申请的操作包括但不限于：

- 将模型或其子Module执行`.cpu()`操作。
- 将模型参数对象指向新的对象。
- 将模型参数对象置为`None`。

对模型参数对象进行inplace计算，或读取参数的值时，`NpuFusedRMSprop`可正常工作。

## 调用示例

构造一个NPU参数及其模拟梯度，执行一次优化器更新。

```python
import torch
from torch_npu.optim import NpuFusedRMSprop

param = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="npu"))
param.grad = torch.tensor([0.01, -0.02], device="npu")
before = param.detach().clone()

# 构建NpuFusedRMSprop优化器并执行一次参数更新，eps为防止除零的数值稳定项、lr为学习率、weight_decay为权重衰减。
optimizer = NpuFusedRMSprop([param], eps=0.001, lr=0.01, weight_decay=1e-5)
# 执行一次优化器更新，更新后param的数值与更新前before不再相等。
optimizer.step()
assert not torch.equal(before, param.detach())
```
