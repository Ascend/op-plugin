# (beta) torch_npu.npu_clear_float_status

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

Clears the status flags related to overflow detection.

## Prototype

```python
torch_npu.npu_clear_float_status(self) -> Tensor
```

## Parameters

**`self`** (`Tensor`): Required. Provides attributes such as the device and data type of the returned tensor. The data type is `torch.float32`.

## Return Values

`Tensor`

A tensor of shape `(8,)` and data type `torch.float32`. The API takes effect through the status clearing operation on the device.

## Example

Clears the device's floating-point overflow status, then calls `npu_get_float_status` to read the status after clearing.

```python
import torch
import torch_npu

status = torch.zeros(8, dtype=torch.float32, device="npu")
torch_npu.npu_clear_float_status(status)
print(torch_npu.npu_get_float_status(status))
```

The following is an example output:

```text
tensor([0, 0, 0, 0, 0, 0, 0, 0], device='npu:0', dtype=torch.int32)
```
