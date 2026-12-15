# (beta) torch_npu.contrib.function.matmul_transpose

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

Replaces the native implementation with an NPU custom operator to improve performance.

## Prototype

```python
torch_npu.contrib.function.matmul_transpose(tensor1, tensor2)
```

## Parameters

- **`tensor1`** (`Tensor`): Required. The first tensor to be multiplied, with the last dimension size needing to match `tensor2`.
- **`tensor2`** (`Tensor`): Required. The second tensor to be multiplied. Before computation, its last two dimensions are swapped, and then it is multiplied with `tensor1`.

## Return Values

`Tensor`

Represents the output tensor.

## Constraints

Broadcasting is not supported in dynamic shape scenarios. The batch dimensions of the two input tensors must be consistent.

## Example

The last two dimensions of the two input tensors are both `(75, 16)`. The API first transposes the last two dimensions of the second input and then performs matrix multiplication. The example also sums the output and computes the input gradients.

```python
import torch
import torch_npu
from torch_npu.contrib.function import matmul_transpose
tensor1 = torch.randn(68, 5, 75, 16).npu()
tensor1.requires_grad = True
tensor2 = torch.randn(68, 5, 75, 16).npu()
tensor2.requires_grad = True
output = matmul_transpose(tensor1, tensor2)
output.sum().backward()
print(output.shape)
```

The sample output is as follows.

```text
torch.Size([68, 5, 75, 75])
```
