# (beta) torch_npu.utils.is_combined_tensor_valid

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

Checks whether all tensors in the tensor list belong to the same fused tensor after being combined using `torch_npu.utils.npu_combine_tensors`.

## Prototype

```python
torch_npu.utils.is_combined_tensor_valid(combined_tensor, list_of_tensor) -> bool
```

## Parameters

- **`combined_tensor`** (`Tensor`): Required. The fused tensor after being combined using `torch_npu.utils.npu_combine_tensors`.
- **`list_of_tensor`** (`List[Tensor]`): Required. A list of tensors that need to be validated.

## Return Values

`bool`

Represents whether all the tensors in the tensor list `list_of_tensor` belong to the fused tensor `combined_tensor`.

## Constraints

All tensors to be merged in tensor `combined_tensor` and `list_of_tensor` must be contiguous in memory and have the same dtype as NPU tensors.
