# torch_npu.optim.NpuFusedRMSpropTF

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

High-performance RMSpropTF optimizer implemented through tensor fusion. RMSpropTF is a variant of RMSprop provided in the timm library (pytorch-image-models). Its implementation aligns with the behavior of the TensorFlow version of RMSprop (hence the suffix 'TF'), and differs from `torch.optim.RMSprop` in details such as initialization method, position of epsilon addition, and order of momentum updates. Its core functionality is compatible with torch.optim.RMSprop. For the functionality and principle of RMSpropTF, refer to [the implementation of RMSpropTF in the timm library](https://github.com/huggingface/pytorch-image-models/blob/main/timm/optim/rmsprop_tf.py#L14).

## Prototype

```python
class torch_npu.optim.NpuFusedRMSpropTF(params, lr=1e-2, alpha=0.9, eps=1e-10, weight_decay=0, momentum=0., centered=False, decoupled_decay=False, lr_in_momentum=True)
```

## Parameters

- **`params`** (`iterable`): Required. Model parameters or parameter groups.
- **`lr`** (`float`): Optional. Learning rate. The default value is `1e-2`. A `ValueError` will be raised if this parameter is less than `0`.
- **`alpha`** (`float`): Optional. Smoothing constant. The default value is `0.9`. A `ValueError` will be raised if this parameter is less than `0`.
- **`eps`** (`float`): Optional. Value added to the denominator to prevent division by zero and improve numerical stability. The default value is `1e-10`. A `ValueError` will be raised if `eps` is less than `0`.
- **`weight_decay`** (`float`): Optional. Weight decay. The default value is `0`. A `ValueError` will be raised if this parameter is less than `0`.
- **`momentum`** (`float`): Optional. Momentum factor. The default value is `0`. A `ValueError` will be raised if this parameter is less than `0`.
- **`centered`** (`bool`): Optional. Specifies whether to compute the centered RMSProp where the gradient is normalized by an estimation of its variance. The default value is `False`.
- **`decoupled_decay`** (`bool`): Optional. Specifies whether to apply weight decay only to parameters. The default value is `False`.
- **`lr_in_momentum`** (`bool`): Optional. Specifies whether to use the learning rate when computing the momentum buffer. The default value is `True`.

## Return Values

Object of the `NpuFusedRMSpropTF` type.

## Constraints

The implementation mechanism of `NpuFusedRMSpropTF` requires that each model parameter object inside `params` must not be reallocated during use. Otherwise, unpredictable results may occur. Operations that cause model parameter objects to be reallocated include, but are not limited to:

- Perform the `.cpu()` operation on the model or its submodules:.
- Point the model parameter object to a new object.
- Set the model parameter object to `None`.

`NpuFusedRMSpropTF` works normally when performing in-place computations on model parameter objects or reading parameter values.

## Example

Construct an NPU parameter and its simulated gradient, and save a copy before the update. Then create an NpuFusedRMSpropTF optimizer and perform one step update. Finally, assert that the parameter has changed; a successful assertion indicates that the optimizer update took effect.

```python
import torch
from torch_npu.optim import NpuFusedRMSpropTF

param = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="npu"))
param.grad = torch.tensor([0.01, -0.02], device="npu")
before = param.detach().clone()

optimizer = NpuFusedRMSpropTF([param], eps=0.001, lr=0.01, weight_decay=1e-5)
optimizer.step()
assert not torch.equal(before, param.detach())
```
