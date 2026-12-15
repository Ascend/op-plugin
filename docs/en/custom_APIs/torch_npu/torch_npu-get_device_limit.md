# torch.npu.get_device_limit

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

- Obtains the device resource limits on a specified device.
- Currently, the supported resource types are Cube Core and Vector Core.

## Prototype

```python
torch.npu.get_device_limit(device) ->Dict
```

## Parameters

**`device`** (`int`): Required. Specifies the device number for which to query resource limits, ranging from `0` to `torch.npu.device_count() - 1`.

## Return Values

`Dict`

Represents the number of Cube Cores and Vector Cores on the `Device`.

## Constraints

None

## Example

 ```python
 # Set the Cube core and Vector core limits for device 0, then use get_device_limit to check the configuration.
 import torch
 import torch_npu

 torch.npu.set_device(0)
 torch.npu.set_device_limit(0,12,20)
 print(torch.npu.get_device_limit(0))
 ```

 The output example is as follows:

 ```text
 {"cube_core_num":12, "vector_core_num":20}
 ```
