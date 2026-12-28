# torch_npu.optim.NpuFusedBertAdam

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

Provides a high-performance BertAdam optimizer implemented through tensor fusion. For details about the functions and principles of BertAdam, see the [official BertAdam implementation (optimization.py)](https://github.com/NVIDIA/DeepLearningExamples/blob/master/PyTorch/LanguageModeling/BERT/optimization.py#L64).

## Prototype

```python
class torch_npu.optim.NpuFusedBertAdam(params, lr=required, warmup=-1, t_total=-1, schedule="warmup_linear", b1=0.9, b2=0.999, e=1e-6, weight_decay=0.01, max_grad_norm=1.0)
```

## Parameters

- **`params`** (`iterable`): Required. Model parameters or parameter groups.
- **`lr`** (`float`): Optional. Specifies the default learning rate for each parameter group. If this parameter is omitted, `lr` must be specified for each parameter group. Passing a negative value will raise a `ValueError`.
- **`warmup`** (`float`): Optional. The warmup proportion of `t_total`. The default value is `-1`, which means no warmup is performed. If the value of `warmup` is less than 0 and not equal to -1, or if `warmup` is greater than or equal to 1, a `ValueError` exception is raised.
- **`t_total`** (`float`): Optional. The total number of steps for learning rate adjustment. The default value is `-1`, which means a fixed learning rate.
- **`schedule`** (`str`): Optional. Learning rate warmup strategy, default value is `warmup_linear`. `schedule` is a string, and its value must be one of warmup_cosine, warmup_constant, warmup_linear, or warmup_poly.
- **`b1`** (`float`): Optional. Adam b1, default value is `0.9`. If the value of `b1` is less than 0 or greater than or equal to 1, a "`ValueError`" exception is raised.
- **`b2`** (`float`): Optional. Adam b2, default value is `0.999`. If the value of `b2` is less than 0 or greater than or equal to 1, a "`ValueError`" exception is raised.
- **`e`** (`float`): Optional. Adam epsilon, default value is `1e-6`. If the value of `e` is less than 0, a "`ValueError`" exception is raised.
- **`weight_decay`** (`float`): Optional. Weight decay coefficient. The default value is `0.01`. When the value is greater than 0, the product of this coefficient and the parameter is added to the update.
- **`max_grad_norm`** (`float`): Optional. Maximum gradient norm, default value is `1.0`, no clipping is performed if it is less than or equal to 0.

## Return Values

Object of the `NpuFusedBertAdam` type.

## Constraints

The implementation mechanism of `NpuFusedBertAdam` requires that each model parameter object inside `params` must not be reallocated during use. Otherwise, unpredictable results may occur. Operations that cause model parameter objects to be reallocated include, but are not limited to:

- Perform the `.cpu()` operation on the model or its submodules:.
- Point the model parameter object to a new object.
- Set the model parameter object to `None`.

This API supports normal execution when performing in-place computations on model parameter objects or reading parameter values.

## Example

Construct an NPU parameter and its simulated gradient, and perform an optimizer update once.

```python
import torch
from torch_npu.optim import NpuFusedBertAdam

param = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="npu"))
param.grad = torch.tensor([0.01, -0.02], device="npu")

optimizer = NpuFusedBertAdam([param], lr=0.01, warmup=0.1, t_total=20, max_grad_norm=-1)
optimizer.step()
# After enabling warmup, the learning rate for the first step may be 0.
```
