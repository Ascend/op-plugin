# (beta) torch_npu.npu_confusion_transpose

> [!NOTICE]  
> This API is planned for deprecation and can be replaced with the `Tensor.view()` and `torch.permute` APIs.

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

Fuses the `reshape` and `transpose` operations.

## Prototype

```python
torch_npu.npu_confusion_transpose(self, perm, shape, transpose_first) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): The data type can be `torch.float16`, `torch.float32`, `torch.int8`, `torch.int16`, `torch.int32`, `torch.int64`, `torch.uint8`, `torch.uint16`, `torch.uint32`, or `torch.uint64`.
- **`perm`** (`List[int]`): Required. Specifies the order of dimensions of the tensor before transposition. When transposing first, it follows the order of the input rank. When reshaping first, it follows the order of the target shape's rank. Each dimension index appears exactly once.
- **`shape`** (`List[int]`): The target shape after the reshape operation, with the product of all elements needing to match the total number of elements in `self`.
- **`transpose_first`** (`bool`): If the value is `True`, perform transpose first. Otherwise, perform reshape first.

## Example

The following examples demonstrate two operation orders: transposing first and then reshaping, and reshaping first and then transposing.

```python
import torch
import torch_npu

x = torch.rand(2, 3, 4, 6).npu()
print(x.shape)
y = torch_npu.npu_confusion_transpose(x, (0, 2, 1, 3), (2, 4, 18), True)
print(y.shape)
y2 = torch_npu.npu_confusion_transpose(x, (0, 2, 1), (2, 12, 6), False)
print(y2.shape)
```

Output of one run:

```text
torch.Size([2, 3, 4, 6])
torch.Size([2, 4, 18])
torch.Size([2, 6, 12])
```
