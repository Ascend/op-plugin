# (beta) torch_npu.contrib.module.npu_modules.DropoutWithByteMask

> [!NOTICE]
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Applies an NPU-compatible `DropoutWithByteMask` operation.

## Prototype

```python
torch_npu.contrib.module.npu_modules.DropoutWithByteMask(p=0.5, inplace=False, max_seed=2 ** 10 - 1)
```

## Parameters

**Computation Parameters**

- **p** (`float`): The probability of an element being zeroed, with a value range of [0, 1]. The default value is `0.5`.
- **`inplace`** (`bool`): The default value is `False`. Only False is supported; using True for forward computation will raise a `ValueError`.
- **`max_seed`** (`int`): Reserved parameter, not yet used. The default value is `2` ** 10 - 1 (that is, 1023).

**Computation Input**

- **Input** (`Tensor`): Input tensor, can be of any shape.

## Return Values

`Tensor`

The output tensor has the same shape as the input tensor.

## Example

Example applying dropout to a 16×16 NPU tensor in training mode. The dropout probability is specified by the constructor parameter `p`.

```python
import torch, torch_npu
from torch_npu.contrib.module.npu_modules import DropoutWithByteMask
m = DropoutWithByteMask(p=0.5)
input = torch.randn(16, 16).npu()
output = m(input)
print(output.shape)
```

The result maintains a 16×16 shape.
