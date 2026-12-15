# (beta) torch_npu.utils.npu_combine_tensors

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

Applies NPU-based tensor fusion to merge multiple NPU tensors into a single memory-contiguous tensor. Accessing the original tensors is redirected to the corresponding offset regions of the fused tensor.

## Prototype

```python
torch_npu.utils.npu_combine_tensors(list_of_tensor, require_copy_value=True) -> Tensor | None
```

## Parameters

- **`list_of_tensor`** (`List[Tensor]`): Required. The list of tensors to be fused.
- **`require_copy_value`** (`bool`): Optional. Specifies whether to copy the original tensor values to the corresponding offsets in the fused tensor. The default value is `True`.

## Return Values
`Tensor | None`

Returns `None` if the input list is empty or the total storage size of all input tensors is 0. Otherwise, returns the new fused tensor.

## Constraints

All elements in the `list_of_tensor` list must be NPU tensors that are contiguous in memory and have the same dtype.
