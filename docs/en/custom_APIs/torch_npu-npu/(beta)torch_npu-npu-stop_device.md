# (beta) torch_npu.npu.stop_device

> [!NOTICE]  
> This API is a beta API. For specific support details, please refer to the product support table below.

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

## Function

Stops computation on the corresponding device and clears any unexecuted operations. Any subsequent computation on this device will raise an error.

## Prototype

```python
torch_npu.npu.stop_device(device_id: int) -> int 
```

## Parameters

**`device_id`** (`int`): Required. The device ID to be processed. The range of values is 0 to the total number of available devices in the current environment minus 1, and it must be a valid device.

## Return Values

`int`

The return value is `int`, representing the execution result, 0 indicates success, and 1 indicates failure.

## Example

```python
import torch
import torch_npu
torch.npu.set_device(0)
# Stop the task on device 0. Return 0 for success, 1 for failure.
torch_npu.npu.stop_device(0)
```
