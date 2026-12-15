# (beta) torch_npu.contrib.NpuFairseqDropout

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
torch_npu.contrib.NpuFairseqDropout(p, module_name=None)
```

## Parameters

- **`p`** (`float`): Required. The probability of an element being zeroed, ranging from 0 to 1. The higher the value, the greater the probability that the element will be zeroed.
- **`module_name`** (`str`): Optional. The name of the module, used to identify the module to which the current Dropout belongs. The default value is `None`. This parameter is for identification purposes only and does not participate in actual computation logic.

## Constraints

Dynamic shape is not supported.

## Example

`enable_dropout_ensemble(model)` registers hooks for the model to generate and cache random masks. The example first runs a forward pass with inputs of the same shape to prepare masks for the next forward pass.

```python
import torch
import torch.nn as nn
import torch_npu
from torch_npu.contrib import NpuFairseqDropout
dropout = NpuFairseqDropout(0.5)
model = nn.Sequential(dropout).npu()
NpuFairseqDropout.enable_dropout_ensemble(model)
x = torch.randn(2, 3, 4, 4).npu()
_ = model(x)
output = model(x)
print(output.shape)
```

The sample output is as follows.

```text
torch.Size([2, 3, 4, 4])
```
