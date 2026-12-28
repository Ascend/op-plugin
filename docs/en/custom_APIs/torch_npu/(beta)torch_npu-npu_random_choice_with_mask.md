# (beta) torch_npu.npu_random_choice_with_mask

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

Obtains the indexes of non-zero elements and outputs them after shuffling.

## Prototype

```python
torch_npu.npu_random_choice_with_mask(x, count=256, seed=0, seed2=0) -> (Tensor, Tensor)
```

## Parameters

- **`x`** (`Tensor`): Required. Input tensor, data type only supports `torch.bool`.
- **`count`** (`int`): Optional. Specifies the number of indices and valid flags in the output. The default value is `256`. `count` must be a positive integer. If the number of True elements is less than `count`, valid flags mark the excess output positions as False.
- **`seed`** (`int`): Optional. Random seed value, the default value is `0`, the data type can be `int32` or `int64`.
- **`seed2`** (`int`): Optional. One of the random seed values, which together with seed determines the random result. The default value is `0`, and the data type can be `int32` or `int64`.

## Return Values

- **y** (`Tensor`): 2D tensor, indices of non-zero elements.
- **`mask`** (`Tensor`): A 1D tensor that determines whether the corresponding index is valid.

## Example

Sample from the True positions of the input boolean tensor. `count` specifies the number of samples, the seed is used to control random selection, and it returns coordinates and a valid position mask.

```python
import torch, torch_npu
x = torch.tensor([1, 0, 1, 0], dtype=torch.bool).to("npu")
result, mask = torch_npu.npu_random_choice_with_mask(x, 2, 1, 0)
print(result)
print(mask)
```

Output of one run:

```text
tensor([[0],[2]], device='npu:0', dtype=torch.int32)
tensor([True, True], device='npu:0')
```
