# torch.npu.set_device_limit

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

Sets the number of Cube and Vector cores used when executing an operator on a specified device within a process.

## Prototype

```python
torch.npu.set_device_limit(device, cube_num=-1, vector_num=-1) -> None
```

## Parameters

- **`device`** (`int`): Required. The integer device number to set, ranging from `0` to `torch.npu.device_count() - 1`.
- **`cube_num`** (`int`): Optional. Number of Cube cores. The default value is `-1` (no core splitting limit is configured).
- **`vector_num`** (`int`): Optional. Number of Vector cores. The default value is `-1` (no core splitting limit is configured).

Except for `-1`, core counts are passed to CANN as unsigned integers. The actual settable core count is determined by device resources. You can query the current process's limit using `torch.npu.get_device_limit(device)`.

## Return Values

`None`

No value is returned.

## Constraints

- This API can be called only once and takes effect only for the current process.
- You must call `set_device` before using this API.

## Example

 ```python
 # Set the number of Cube cores and Vector cores available on device 0 to 12 and 24, respectively.
 import torch
 import torch_npu

 torch.npu.set_device(0)
 torch.npu.set_device_limit(0, 12, 24)
 ```
