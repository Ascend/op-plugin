# torch_npu.optim.NpuFusedSGD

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

Provides a high-performance SGD optimizer implemented through tensor fusion. The core functionality is compatible with `torch.optim.SGD`.

For details about the functions and principles of SGD, see [SGD](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html#sgd).

## Prototype

```python
class torch_npu.optim.NpuFusedSGD(params, lr, momentum=0, dampening=0, weight_decay=0, nesterov=False)
```

## Parameters

- **`params`** (`iterable`): Required. Model parameters or parameter groups.
- **lr** (`float`): Learning rate. This parameter can be used to set a default learning rate for all parameter groups, or it can be specified individually for each parameter group. If a parameter group does not have a specified learning rate and `lr` is not passed in, or if the passed `lr` is less than 0, a `ValueError` will be raised.
- **`momentum`** (`float`): Optional. Momentum factor. The default value is `0`. A `ValueError` will be raised if this parameter is less than `0`.
- **`dampening`** (`float`): Optional. Momentum dampening factor. The default value is `0`.
- **`weight_decay`** (`float`): Optional. Weight decay. The default value is `0`. A `ValueError` will be raised if this parameter is less than `0`.
- **`nesterov`** (`bool`): Optional. Specifies whether to use Nesterov momentum. Default value: `False`. If `nesterov` is `True` while `momentum` is less than or equal to 0 or `dampening` is not 0, the system will throw a "`ValueError`" exception.

## Return Values

Object of the `NpuFusedSGD` type.

## Constraints

The implementation mechanism of `NpuFusedSGD` requires that each model parameter object inside `params` must not be reallocated during use. Otherwise, unpredictable results may occur. Operations that cause model parameter objects to be reallocated include, but are not limited to:

- Calling `.cpu()` on the model or its submodules
- Pointing a model parameter object to a new object
- Setting a model parameter object to `None`

Conversely, this API supports normal execution when performing in-place computations on model parameter objects or reading parameter values.

## Example

Construct an NPU parameter and its simulated gradient, and perform an optimizer update once.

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
