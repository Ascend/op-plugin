# (beta) torch_npu.npu.mark_device_stopped

> [!NOTICE]  
> This API is temporary and is intended only for specific scenarios such as MindIO fast recovery. Direct calls by customers are currently not recommended. This API may change in later versions, and compatibility is not guaranteed.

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

Synchronizes the internal `torch_npu` recovery-related state after a device is stopped through the C interface `torch_npu_stop_device`. This state includes the forced-stop flag used for exception handling and the HCCL watchdog state of all NPU process groups. This API does not call the C++ device-stop API again.

## Prototype

```python
torch_npu.npu.mark_device_stopped(device_id)
```

## Parameters

**`device_id`** (`int`): Required. Specifies the ID of the NPU device to mark as stopped. The value range is `0 <= device_id < device_count`, where `device_count` is the number of NPU devices visible in the current environment. For example, passing `0` marks visible NPU device 0 as stopped.

## Return Values

No return value.

## Constraints

- Before calling this API, ensure that `device_id` satisfies `0 <= device_id < device_count`. This API does not verify this parameter; the parameter is used only for logging.
- Call this API after stopping the device through the C interface `torch_npu_stop_device`.
