# (beta) torch_npu.contrib.function.npu_fast_condition_index_put

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Replaces the native Boolean `index_put` implementation with an NPU affinity implementation.

## Prototype

```python
torch_npu.contrib.function.npu_fast_condition_index_put(x, condition, value)
```

## Parameters

- **`x`** (`Tensor`): Required. Input tensor.
- **`condition`** (tensor of type `torch.bool`): Required. The replacement condition, must be on the same device as `x` and broadcastable in shape.
- **`value`** (`int | float`): Required. The scalar replacement value used at positions where the condition is `True`. Its type, according to PyTorch's scalar promotion rules, participates in computation together with the input tensor.

## Return Values

`Tensor`

Returns the tensor after conditional replacement.

## Example

The example replaces elements in the input that are less than 0.5 with 0, and compares this with the indexing assignment method using a Boolean mask of the same shape.

```python
import torch
from torch_npu.contrib.function import npu_fast_condition_index_put
import copy
x = torch.randn(128, 8192).npu()
condition = x < 0.5
value = 0.
x1 = copy.deepcopy(x)
x1[condition] = value
x1_opt = npu_fast_condition_index_put(x, condition, value)
print(torch.equal(x1, x1_opt))
print(x1_opt.shape)
```

The sample output is as follows.

```text
True
torch.Size([128, 8192])
```
