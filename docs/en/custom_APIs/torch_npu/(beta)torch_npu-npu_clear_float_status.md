# (beta) torch_npu.npu_clear_float_status

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Clears the status flags related to overflow detection.

## Prototype

```python
torch_npu.npu_clear_float_status(self) -> Tensor
```

## Parameters

**`self`**(`Tensor`): A tensor with data type `torch.float32`.

## Return Values

`Tensor`

A tensor containing 8 zeros of type `torch.float32`.

## Example

Clears the device floating-point overflow status. The example calls this API using a status buffer.

```python
import torch, torch_npu
x = torch.rand(2).npu()
torch_npu.npu_clear_float_status(x)
```

Output of one run:

```text
tensor([0., 0., 0., 0., 0., 0., 0., 0.], device='npu:0')
```
