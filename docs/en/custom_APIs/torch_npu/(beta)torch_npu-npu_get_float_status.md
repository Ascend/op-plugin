# (beta) torch_npu.npu_get_float_status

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

Obtains the overflow detection result.

## Prototype

```python
torch_npu.npu_get_float_status(self) -> Tensor
```

## Parameters

**`self`** (`Tensor`): input tensor, with data type `torch.float32`.

## Return Values

`Tensor`

Returns the test results.

## Example

Read the device floating-point overflow status and print the status tensor returned by the API.

```python
import torch
import torch_npu

status = torch.zeros(8, dtype=torch.float32, device="npu")
print(torch_npu.npu_get_float_status(status))
```

The following is an example output:

```text
tensor([0, 0, 0, 0, 0, 0, 0, 0], device='npu:0', dtype=torch.int32)
```
