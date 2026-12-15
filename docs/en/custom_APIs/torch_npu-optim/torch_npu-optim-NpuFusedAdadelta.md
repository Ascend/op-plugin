# torch_npu.optim.NpuFusedAdadelta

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

Provides a high-performance Adadelta optimizer implemented through tensor fusion. The core functionality is compatible with `torch.optim.Adadelta`.

For details about the functions and principles of Adadelta, see [Adadelta](https://pytorch.org/docs/stable/generated/torch.optim.Adadelta.html#adadelta).

## Prototype

```python
class torch_npu.optim.NpuFusedAdadelta(params, lr=1.0, rho=0.9, eps=1e-6, weight_decay=0)
```

## Parameters

- **`params`** (`iterable`): Required. Model parameters or parameter groups.
- **`lr`** (`float`): Optional. Learning rate. The default value is `1.0`. A `ValueError` will be raised if this parameter is less than `0`.
- **`rho`** (`float`): Optional. Decay coefficient for the running average of squared gradients (default value: `0.9`). A `ValueError` will be raised if `rho` is less than `0` or greater than `1`.
- **`eps`** (`float`): Optional. Value added to the denominator to prevent division by zero and improve numerical stability (default value: `1e-6`). A `ValueError` will be raised if `eps` is less than `0`.
- **`weight_decay`** (`float`): Optional. Weight decay. The default value is `0`. A `ValueError` will be raised if this parameter is less than `0`.

## Return Values

Object of the `NpuFusedAdadelta` type.

## Constraints

The implementation mechanism of `NpuFusedAdadelta` requires that each model parameter object in `params` must not be reallocated during use. Otherwise, unpredictable results may occur. Operations that cause model parameter objects to be reallocated include, but are not limited to:

- Apply the `.cpu()` operation to the model or its submodules:.
- Point the model parameter object to a new object.
- Set the model parameter object to `None`.

This API supports normal execution when performing in-place computations on model parameter objects or reading parameter values.

## Example

Construct an NPU parameter and its simulated gradient, and perform an optimizer update once.

```python
import torch
from torch_npu.optim import NpuFusedAdadelta

param = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="npu"))
param.grad = torch.tensor([0.01, -0.02], device="npu")
before = param.detach().clone()

optimizer = NpuFusedAdadelta([param], lr=1.0, rho=0.9, eps=1e-6, weight_decay=0.05)
optimizer.step()
assert not torch.equal(before, param.detach())
```
