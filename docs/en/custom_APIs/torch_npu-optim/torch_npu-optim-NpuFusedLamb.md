# torch_npu.optim.NpuFusedLamb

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

Provides a high-performance Layer-wise Adaptive Moments optimizer for Batch training (Lamb) optimizer implemented through tensor fusion. This optimizer is an extension of Adam (Adaptive Moment Estimation). It introduces a layer-wise trust ratio to the first- and second-moment estimates of Adam and adaptively scales the update of each layer based on the ratio of parameter norm to update norm. This enables stable convergence in ultra-large batch training scenarios. For details about the principles, see [Large Batch Optimization for Deep Learning: Training BERT in 76 minutes](https://arxiv.org/pdf/1904.00962).

## Prototype

```python
class torch_npu.optim.NpuFusedLamb(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6, weight_decay=0, adam=False, use_global_grad_norm=False)
```

## Parameters

- **`params`** (`iterable`): Required. Model parameters or parameter groups.
- **`lr`** (`float`): Optional. Learning rate. The default value is `1e-3`. A `ValueError` will be raised if this parameter is less than `0`.
- **`betas`** (`Tuple[float, float]`): Optional. Coefficients used to compute the running averages of gradients and squared gradients. This parameter must be a tuple containing two values. The default value is `(0.9, 0.999)`. A `ValueError` will be raised if any value in `betas` is less than `0` or greater than or equal to `1`.
- **`eps`** (`float`): Optional. Value added to the denominator to prevent division by zero and improve numerical stability (default value: `1e-6`). A `ValueError` will be raised if `eps` is less than `0`.
- **`weight_decay`** (`float`): Optional. Weight decay. The default value is `0`.
- **`adam`** (`bool`): Optional. Specifies whether to degrade to Adam by setting the trust ratio to `1`. The default value is `False`.
- **`use_global_grad_norm`** (`bool`): Optional. Specifies whether to use the global gradient norm. The default value is `False`.

## Return Values

Object of the `NpuFusedLamb` type.

## Constraints

The implementation mechanism of `NpuFusedLamb` requires that each model parameter object inside `params` must not be reallocated during use. Otherwise, unpredictable results may occur. Operations that cause model parameter objects to be reallocated include, but are not limited to:

- Perform the `.cpu()` operation on the model or its submodules:.
- Point the model parameter object to a new object.
- Set the model parameter object to `None`.

This API supports normal execution when performing in-place computations on model parameter objects or reading parameter values.

## Example

Construct an NPU parameter and its simulated gradient, and perform an optimizer update once.

```python
import torch
from torch_npu.optim import NpuFusedLamb

param = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="npu"))
param.grad = torch.tensor([0.01, -0.02], device="npu")
before = param.detach().clone()

optimizer = NpuFusedLamb([param], lr=0.01, eps=1e-5)
optimizer.step()
assert not torch.equal(before, param.detach())
```
