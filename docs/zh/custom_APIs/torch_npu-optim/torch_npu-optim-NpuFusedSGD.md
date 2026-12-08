# torch_npu.optim.NpuFusedSGD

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

通过张量融合实现的高性能SGD优化器，核心功能和`torch.optim.SGD`兼容。

SGD的功能和原理可参考[SGD](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html#sgd)。

## 函数原型

```python
class torch_npu.optim.NpuFusedSGD(params, lr, momentum=0, dampening=0, weight_decay=0, nesterov=False)
```

## 参数说明

- **params** (`iterable`)：必选参数，模型参数或模型参数组。
- **lr** (`float`)：学习率。可用此参数为所有参数组设置默认学习率，也可在参数组中分别指定。若某个参数组未指定学习率且未传入`lr`，或传入的`lr`小于0，将抛出“ValueError”。
- **momentum** (`float`)：可选参数，动量系数，默认值为0。`momentum`小于0时，系统会抛出“ValueError”异常信息。
- **dampening** (`float`)：可选参数，动量的抑制系数，默认值为0。
- **weight_decay** (`float`)：可选参数，权重衰减，默认值为0。`weight_decay`小于0时，系统会抛出“ValueError”异常信息。
- **nesterov** (`bool`)：可选参数，是否使用Nesterov动量，默认值为False。`nesterov`为True，同时`momentum`小于等于0或者`dampening`不等于0，系统会抛出“ValueError”异常信息。

## 返回值说明

类型为`NpuFusedSGD`的对象。

## 约束说明

`NpuFusedSGD`的实现机制要求`params`中的每一个模型参数对象在使用过程中不能被重新申请，否则将导致无法预料的结果。引起模型参数对象被重新申请的操作包括但不限于：

- 将模型或其子Module进行.cpu()操作
- 将模型参数对象指向新的对象
- 将模型参数对象置为None

反之，对模型参数对象进行inplace计算，或者读取参数的值，`NpuFusedSGD`可正常工作。

## 调用示例

构造一个NPU参数及其模拟梯度，执行一次优化器更新。

```python
import torch
from torch_npu.optim import NpuFusedSGD

param = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="npu"))
param.grad = torch.tensor([0.01, -0.02], device="npu")
before = param.detach().clone()

optimizer = NpuFusedSGD([param], lr=0.01, momentum=0.9, weight_decay=0.001)
optimizer.step()
assert not torch.equal(before, param.detach())
```
