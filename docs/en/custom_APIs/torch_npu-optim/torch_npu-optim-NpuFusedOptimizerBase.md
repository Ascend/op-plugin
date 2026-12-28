# torch_npu.optim.NpuFusedOptimizerBase

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Base class for fused optimizers, responsible for common operations such as merging parameters and gradients, and zeroing gradients. Custom fused optimizers can be written by inheriting this class and implementing grouped update logic.

## Prototype

```python
class torch_npu.optim.NpuFusedOptimizerBase(params, default)
```

## Parameters

- **`params`** (`iterable`): Required. Iterable of model parameters (such as `model.parameters()`), or a parameter group composed of dictionaries. The `params` field of a parameter group dictionary specifies the parameters in that group, and other fields can override the group configuration according to the optimizer conventions.
- **`default`** (`dict`): Required. The key is the parameter group option name, and the value is the default value of the option, for example, {"lr": 0.01, "momentum": 0.0}. Each parameter group can override the default value.

## Return Values

Object of the `NpuFusedOptimizerBase` type.

## Constraints

`NpuFusedOptimizerBase` is a base class and cannot be used independently. Users must inherit from this subclass to implement a fused optimizer with specific functionalities.

## Example

For fused SGD, after the constructor validates parameters such as learning rate and momentum, the default values are handed over to the base class for management. When the state is loaded, `__setstate__` fills in the `nesterov` option for old parameter groups.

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
