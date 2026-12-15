# (beta) torch_npu.contrib.module.NpuDropPath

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

Implements stochastic depth on the NPU. It registers the random tensor generation hook through `NpuDropPath.enable_droppath_ensemble(model)` before training. When the module warms up, it records the input shape and drops the main path output per sample once the random tensor queue is ready.

## Prototype

```python
torch_npu.contrib.module.NpuDropPath(drop_prob=None)
```

## Parameters

**Computation Parameters**

- **`drop_prob`** (`float`): Must be explicitly provided when called, representing the path drop probability, with a value range of [0, 1). If set to 0, the input is returned directly.

**Computation Input**

- **x** (`Tensor`): The input tensor to which DropPath is applied.

## Return Values

`Tensor`

The calculation result of DropPath.

## Example

The example uses `input1` as the residual branch and `input2` as the main path. After setting the dropout probability to `0`, the outputs of the two branches are directly added together.

```python
import torch, torch_npu
from torch_npu.contrib.module import NpuDropPath
input1 = torch.randn(68, 5).npu()
input1.requires_grad_(True)
input2 = torch.randn(68, 5).npu()
input2.requires_grad_(True)
fast_drop_path = NpuDropPath(0).npu()
output = input1 + fast_drop_path(input2)
output.sum().backward()
```

The output maintains a shape of `(68, 5)`, and `backward()` will compute the gradients of the two branches.
