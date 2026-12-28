# (beta) torch_npu.npu_indexing

> [!NOTICE]  
> This API has been deprecated. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Slices the input tensor using `begin` as the starting index, `end` as the ending index, and `strides` as the step size.

## Prototype

```python
torch_npu.npu_indexing(self, begin, end, strides, begin_mask=0, end_mask=0, ellipsis_mask=0, new_axis_mask=0, shrink_axis_mask=0) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Required. The input tensor.
- **`begin`** (`List[int]`): Required. The index of the first value to be selected.
- **`end`** (`List[int]`): Required. The end index (not inclusive), meaning the index range is left-closed and right-open `[begin, end)`.
- **`strides`** (`List[int]`): Required. Gives the slice strides in the order of the input tensor dimensions. A stride cannot be `0`. For example, `[1, 1]` selects elements one by one in both dimensions.
- **`begin_mask`** (`int`): Optional. A bitmask where bit "i" being "1" means to ignore the value of the i-th element in begin, and that dimension is taken from the starting position to the maximum range. Default value is `0`.
- **`end_mask`** (`int`): Optional. A bitmask where a bit "i" set to 1 means to ignore the value of the i-th element in end, taking the full range for that dimension. Default value is `0`.
- **`ellipsis_mask`** (`int`): Optional. A bit mask where bit 'i' being '1' means that the 'i-th' position is actually an ellipsis. Default value is `0`.
- **`new_axis_mask`** (`int`): Optional. A bitmask where bit "i" being "1" means creating a new 1D shape at the "i"th position. The default value is `0`.
- **`shrink_axis_mask`** (`int`): Optional. Bitmask. When the `i`th bit is `1`, a single element is selected in the corresponding dimension, and that dimension is removed from the output. The default value is `0`.

## Example

```python
>>> import torch
>>> import torch_npu
>>> input = torch.tensor([[1, 2, 3, 4],[5, 6, 7, 8]], dtype=torch.int32).to("npu")
>>> print(input)
tensor([[1, 2, 3, 4],
        [5, 6, 7, 8]], device='npu:0', dtype=torch.int32)
>>> output = torch_npu.npu_indexing(input, [0, 0], [2, 2], [1, 1])
>>> print(output)
tensor([[1, 2],
        [5, 6]], device='npu:0', dtype=torch.int32)
```
