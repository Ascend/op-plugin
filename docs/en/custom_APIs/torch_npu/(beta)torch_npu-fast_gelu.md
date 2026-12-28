# (beta) torch\_npu.fast\_gelu

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

Computes the Fast Gaussian Error Linear Units (FastGelu) activation function for each element in the input tensor. FakeTensor mode is supported.

## Prototype

```python
torch_npu.fast_gelu(self) -> Tensor
```

## Parameters

**`self`** (`Tensor`): Required. Input tensor for FastGELU calculation, supporting at most 8 dimensions. For the supported data types of each product, see the parameter description in [torch_npu.npu_fast_gelu](torch_npu-npu_fast_gelu.md). The output shape and data type are the same as those of the input.

## Example

Example 1:

```python
# Print the random input and FastGELU computation result in order.
import torch
import torch_npu
x = torch.rand(2).npu()
print(x)
print(torch_npu.fast_gelu(x))
```

The following is an example output:

```text
tensor([0.5991, 0.4094], device='npu:0')
tensor([0.4403, 0.2733], device='npu:0')
```

Example 2:

```python
# Use FakeTensorMode to check metadata such as the output shape and device without performing NPU numerical computation.
import torch
import torch_npu
from torch._subclasses.fake_tensor import FakeTensorMode
with FakeTensorMode():
    x = torch.rand(2).npu()
    print(torch_npu.fast_gelu(x))
```

The following is an example output:

```text
FakeTensor(..., device='npu:0', size=(2,))
```
