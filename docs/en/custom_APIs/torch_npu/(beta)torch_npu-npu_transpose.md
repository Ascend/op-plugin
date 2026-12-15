# (beta) torch_npu.npu_transpose

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other metrics cannot be guaranteed. You are advised to use torch.permute.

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

Returns a tensor with dimensions permuted, contiguous. Supports FakeTensor mode.

## Prototype

```python
torch_npu.npu_transpose(self, perm, require_contiguous=True) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): input tensor.
- **`perm`** (`List[int]`): Required. The permutation of dimensions. Its length equals the rank of the input tensor, and each dimension index appears exactly once.
- **`require_contiguous`** (`bool`): Optional. Default value is `True`, by which the operator will convert the input to a contiguous tensor as needed. When you are sure that the input is a contiguous tensor or a transposed view, you can set it to `False` to skip input contiguity conversion.

## Example

Rearrange a tensor with shape (2, 3, 5) according to (2, 0, 1) to obtain a shape of (5, 2, 3).

```python
import torch
import torch_npu

x = torch.randn(2, 3, 5).npu()
print(x.shape)
x1 = torch_npu.npu_transpose(x, (2, 0, 1))
print(x1.shape)
```

Output of one run:

```text
torch.Size([2, 3, 5])
torch.Size([5, 2, 3])
```
