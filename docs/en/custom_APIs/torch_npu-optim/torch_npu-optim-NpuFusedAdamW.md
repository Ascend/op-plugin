# torch_npu.optim.NpuFusedAdamW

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

The high-performance AdamW optimizer (Adam with decoupled Weight decay), achieved through tensor fusion, is an improved version of Adam (Adaptive Moment Estimation). It decouples the weight decay term from the gradient computation, applying it directly to the parameter update step, correcting the interference between L2 regularization and the adaptive learning rate in the original Adam. Its core functionality is compatible with `torch.optim.AdamW`.

For details about the functions and principles of AdamW, see [AdamW](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html#adamw).

## Prototype

```python
class torch_npu.optim.NpuFusedAdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, amsgrad=False)
```

## Parameters

- **`params`** (`iterable`): Required. Model parameters or parameter groups.
- **`lr`** (`float`): Optional. Learning rate. The default value is `1e-3`. A `ValueError` will be raised if this parameter is less than `0`.
- **`betas`** (`Tuple[float, float]`): Optional. Coefficients used to compute the running averages of gradients and squared gradients. This parameter must be a tuple containing two values. The default value is `(0.9, 0.999)`. A `ValueError` will be raised if any value in `betas` is less than `0` or greater than or equal to `1`.
- **`eps`** (`float`): Optional. Value added to the denominator to prevent division by zero and improve numerical stability. The default value is `1e-8`. A `ValueError` will be raised if `eps` is less than `0`.
- **`weight_decay`** (`float`): Optional. Weight decay. The default value is `1e-2`. A `ValueError` will be raised if this parameter is less than `0`.
- **`amsgrad`** (`bool`): Optional. Specifies whether to use the AMSGrad variant described in [On the Convergence of Adam and Beyond](https://arxiv.org/pdf/1904.09237). The default value is `False`.

## Return Values

Object of the `NpuFusedAdamW` type.

## Constraints

The implementation mechanism of `NpuFusedAdamW` requires that each model parameter object inside `params` must not be reallocated during use. Otherwise, unpredictable results may occur. Operations that cause model parameter objects to be reallocated include, but are not limited to:

- Perform the `.cpu()` operation on the model or its submodules:.
- Point the model parameter object to a new object.
- Set the model parameter object to `None`.

This API supports normal execution when performing in-place computations on model parameter objects or reading parameter values.

## Example

Construct an NPU parameter and its simulated gradient, and perform an optimizer update once.

```python
import torch
from torch_npu.optim import NpuFusedAdamW

param = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="npu"))
param.grad = torch.tensor([0.01, -0.02], device="npu")
before = param.detach().clone()

optimizer = NpuFusedAdamW([param], eps=1e-8, betas=(0.9, 0.999), lr=2e-3, weight_decay=0.05)
optimizer.step()
assert not torch.equal(before, param.detach())
```
