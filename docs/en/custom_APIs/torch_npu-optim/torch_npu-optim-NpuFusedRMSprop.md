# torch_npu.optim.NpuFusedRMSprop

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

Provides a high-performance RMSprop optimizer implemented through tensor fusion. The core functionality is compatible with `torch.optim.RMSprop`.

For details about the functions and principles of RMSprop, see [RMSprop](https://pytorch.org/docs/stable/generated/torch.optim.RMSprop.html#rmsprop).

## Prototype

```python
class torch_npu.optim.NpuFusedRMSprop(params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0, momentum=0, centered=False)
```

## Parameters

- **`params`** (`iterable`): Required. Model parameters or parameter groups.
- **`lr`** (`float`): Optional. Learning rate. The default value is `1e-2`. A `ValueError` will be raised if this parameter is less than `0`.
- **`alpha`** (`float`): Optional. Smoothing constant. The default value is `0.99`. A `ValueError` will be raised if this parameter is less than `0`.
- **`eps`** (`float`): Optional. Value added to the denominator to prevent division by zero and improve numerical stability. The default value is `1e-8`. A `ValueError` will be raised if `eps` is less than `0`.
- **`weight_decay`** (`float`): Optional. Weight decay. The default value is `0`. A `ValueError` will be raised if this parameter is less than `0`.
- **`momentum`** (`float`): Optional. Momentum factor. The default value is `0`. A `ValueError` will be raised if this parameter is less than `0`.
- **`centered`** (`bool`): Optional. Specifies whether to compute the centered RMSProp where the gradient is normalized by an estimation of its variance. The default value is `False`.

## Return Values

Object of the `NpuFusedRMSprop` type.

## Constraints

The implementation mechanism of `NpuFusedRMSprop` requires that each model parameter object inside `params` must not be reallocated during use. Otherwise, unpredictable results may occur. Operations that cause model parameter objects to be reallocated include, but are not limited to:

- Perform the `.cpu()` operation on the model or its submodules:.
- Point the model parameter object to a new object.
- Set the model parameter object to `None`.

This API supports normal execution when performing in-place computations on model parameter objects or reading parameter values.

## Example

Construct an NPU parameter and its simulated gradient, and perform an optimizer update once.

```python
import torch
from torch_npu.optim import NpuFusedRMSprop

param = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="npu"))
param.grad = torch.tensor([0.01, -0.02], device="npu")
before = param.detach().clone()

# Create an NpuFusedRMSprop optimizer and perform one parameter update. eps is the numerical stability term that prevents division by zero, lr is the learning rate, and weight_decay is the weight decay.
optimizer = NpuFusedRMSprop([param], eps=0.001, lr=0.01, weight_decay=1e-5)
# Perform one optimizer update. After the update, param should no longer equal the value before the update.
optimizer.step()
assert not torch.equal(before, param.detach())
```
