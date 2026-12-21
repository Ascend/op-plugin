# torch_npu.optim.NpuFusedOptimizerBase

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

融合优化器的基类，负责参数和梯度的合并、梯度清零等公共操作。可通过继承该类并实现分组更新逻辑来编写自定义融合优化器。

## 函数原型

```python
class torch_npu.optim.NpuFusedOptimizerBase(params, default)
```

## 参数说明

- **params** (`iterable`)：必选参数，可迭代的模型参数（如`model.parameters()`），或由字典组成的参数组。参数组字典的`params`字段指定本组参数，其他字段可按优化器约定覆盖该组配置。
- **default** (`dict`)：必选参数。键为参数组选项名，值为选项的默认值，例如 {"lr": 0.01, "momentum": 0.0}。各参数组可覆盖默认值。

## 返回值说明

类型为`NpuFusedOptimizerBase`的对象。

## 约束说明

`NpuFusedOptimizerBase`为基类，无法单独使用，需通过继承子类实现特定功能的融合优化器。

## 调用示例

以融合SGD为例，构造函数验证学习率和动量等参数后，将默认值交给基类管理。加载状态时，`__setstate__` 为旧参数组补齐`nesterov`选项。

```python
import math
import torch
import torch_npu
from torch_npu.optim.npu_fused_optim_base import NpuFusedOptimizerBase
from torch.optim.optimizer import required

LR_MIN = 0.0
MOMENTUM_MIN = 0.0
DAMPENING_DEFAULT = 0.0
WEIGHT_DECAY_MIN = 0.0


class NpuFusedSGD(NpuFusedOptimizerBase):
    def __init__(self,
                 params,
                 lr=required,
                 momentum=MOMENTUM_MIN,
                 dampening=DAMPENING_DEFAULT,
                 weight_decay=WEIGHT_DECAY_MIN,
                 nesterov=False):
        if lr is not required and lr < LR_MIN:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if momentum < MOMENTUM_MIN:
            raise ValueError("Invalid momentum value: {}".format(momentum))
        if weight_decay < WEIGHT_DECAY_MIN:
            raise ValueError(
                "Invalid weight_decay value: {}".format(weight_decay))
        if nesterov and (momentum <= MOMENTUM_MIN
                         or not math.isclose(dampening, DAMPENING_DEFAULT, abs_tol=1e-15)):
            raise ValueError(
                "Nesterov momentum requires a momentum and zero dampening")
        defaults = dict(lr=lr,
                        momentum=momentum,
                        dampening=dampening,
                        weight_decay=weight_decay,
                        nesterov=nesterov)
        self._momentum_buffer_already_in_state = False
        super(NpuFusedSGD, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(NpuFusedSGD, self).__setstate__(state)
        for group in self.param_groups:            
            group.setdefault('nesterov', False)
```
