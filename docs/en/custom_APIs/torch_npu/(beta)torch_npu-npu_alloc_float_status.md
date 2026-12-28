# (beta) torch_npu.npu_alloc_float_status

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

Allocates a tensor dedicated to storing floating-point operation status flags. This tensor is used to record overflow status during subsequent computation.

## Prototype

```python
torch_npu.npu_alloc_float_status(input) -> Tensor
```

## Parameters

**`input`** (`Tensor`): Required. An arbitrarily constructed NPU tensor (mainly used to determine device information).

## Return Values

`Tensor`

A tensor containing 8 zeros of type `torch.float32`.

## Example

```python
import torch
import torch_npu

input = torch.randn([1, 2, 3]).npu()

# Allocate status space
output = torch_npu.npu_alloc_float_status(input)
print(input)
print(output)

# Clear the overflow status
torch_npu.npu_clear_float_status(output)

# Run the computation to be detected; element-wise multiplication is used as an example here
_ = input * input

# Obtain the overflow detection result
result = torch_npu.npu_get_float_status(output)
print(result)
```

The following is an example output:

```text
tensor([[[ 2.2324,  0.2478, -0.1056],
         [ 1.1273, -0.2573,  1.0558]]], device='npu:0')
tensor([0., 0., 0., 0., 0., 0., 0., 0.], device='npu:0')
tensor([0, 0, 0, 0, 0, 0, 0, 0], device='npu:0', dtype=torch.int32)
```
