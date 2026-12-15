# (beta) torch_npu.contrib.module.NpuCachedDropout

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

Executes a `FairseqDropout` operation on NPU devices.

## Prototype

```python
torch_npu.contrib.module.NpuCachedDropout(p, module_name=None)
```

## Parameters

- **`p`** (`float`): Required. Probability that an element is zeroed. The value range is `[0, 1]`, and there is no default value. For example, `p=0.5` means that each element has a 50% chance of being set to zero.
- **`module_name`** (`str`): Optional. Module name used to identify the module to which the current dropout belongs. The default value is `None`. This parameter is used only as an identifier and does not participate in the actual computation logic.

## Constraints

Dynamic shape is not supported.

## Member Functions

`NpuCachedDropout.enable_dropout_ensemble(model)` registers hooks on a `torch.nn.Module` containing `NpuCachedDropout` to generate and cache random masks for the model. Call this method before the forward pass.

## Example

The example connects a module with a dropout probability of 0.5 to `Sequential` and registers a mask hook before forward computation. The first forward pass is used to prepare a mask that matches the input shape, and the second forward pass uses the cached mask.

```python
import torch
import torch.nn as nn
import torch_npu
from torch_npu.contrib.module import NpuCachedDropout
dropout = NpuCachedDropout(0.5)
model = nn.Sequential(dropout).npu()
NpuCachedDropout.enable_dropout_ensemble(model)
x = torch.randn(2, 3, 4, 4).npu()
_ = model(x)
output = model(x)
print(output.shape)
```

The example output is as follows.

```text
torch.Size([2, 3, 4, 4])
```
