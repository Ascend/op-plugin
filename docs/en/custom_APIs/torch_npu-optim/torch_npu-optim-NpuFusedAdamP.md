# torch_npu.optim.NpuFusedAdamP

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

Provides a high-performance AdamP optimizer implemented through tensor fusion. For details about the functions and principles of AdamP, see [AdamP: Slowing Down the Slowdown for Momentum Optimizers on Scale-invariant Weights](https://arxiv.org/pdf/2006.08217).

## Prototype

```python
class torch_npu.optim.NpuFusedAdamP(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, delta=0.1, wd_ratio=0.1, nesterov=False)
```

## Parameters

- **`params`** (`iterable`): Required. Model parameters or parameter groups.
- **`lr`** (`float`): Optional. Learning rate. The default value is `1e-3`.
- **`betas`** (`Tuple[float, float]`): Optional. Coefficients used to compute the running averages of gradients and squared gradients. This parameter must be a tuple containing two values. The default value is `(0.9, 0.999)`.
- **`eps`** (`float`): Optional. Value added to the denominator to prevent division by zero and improve numerical stability. The default value is `1e-8`.
- **`weight_decay`** (`float`): Optional. Weight decay. The default value is `0`.
- **`delta`** (`float`): Optional. Cosine similarity threshold, default value is `0.1`.
- **`wd_ratio`** (`float`): Optional. The default value is `0.1`. For parameters on which projection is performed, the actual weight decay coefficient is `weight_decay * wd_ratio`.
- **`nesterov`** (`bool`): Specifies whether to use Nesterov momentum. The default value is `False`.

## Return Values

Object of the `NpuFusedAdamP` type.

## Constraints

The implementation mechanism of `NpuFusedAdamP` requires that each model parameter object inside `params` must not be reallocated during use. Otherwise, unpredictable results may occur. Operations that cause model parameter objects to be reallocated include, but are not limited to:

- Perform the `.cpu()` operation on the model or its submodules:.
- Point the model parameter object to a new object.
- Set the model parameter object to `None`.

This API supports normal execution when performing in-place computations on model parameter objects or reading parameter values.

## Example

Construct an NPU parameter and its simulated gradient, and perform an optimizer update once.

```python
import torch
from torch_npu.optim import NpuFusedAdamP

param = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="npu"))
param.grad = torch.tensor([0.01, -0.02], device="npu")
before = param.detach().clone()

optimizer = NpuFusedAdamP([param], eps=1e-5, betas=(0.9, 0.999), lr=2e-3, weight_decay=0.05)
optimizer.step()
assert not torch.equal(before, param.detach())
```
