# (beta) torch_npu.npu_slice

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. You are advised to use PyTorch tensor slicing or `torch.narrow`, specifying the starting point and length of each dimension according to `offsets` and `size`. When using tensor slicing, each dimension can be constructed as `slice(offset, offset + length)`.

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

Extracts a slice from a tensor.

## Prototype

```python
torch_npu.npu_slice(self, offsets, size) -> Tensor
```

> [!CAUTION]  
> Reverse calculation is not supported by this API.

## Parameters

- **`self`** (`Tensor`): input tensor.
- **`offsets`** (`List[int]`): The starting positions of the slice in each dimension, with values of type `torch.int32` or `torch.int64`. The length of the list must match the number of dimensions of the input tensor.
- **size** (`List[int]`): The length of the slice in each dimension, with value types `torch.int32` or `torch.int64`. The list length must match that of `offsets`, and the sum of `offsets` and `size` cannot exceed the length of the corresponding dimension of the tensor.

## Example

```python
>>> import torch
>>> import torch_npu
>>> input = torch.tensor([[1,2,3,4,5], [6,7,8,9,10]], dtype=torch.float16).to("npu")
>>> offsets = [0, 0]
>>> size = [2, 2]
>>> output = torch_npu.npu_slice(input, offsets, size)
>>> print(output)
tensor([[1., 2.],
        [6., 7.]], device='npu:0', dtype=torch.float16)
```
