# (beta) torch_npu_stop_device

> [!NOTICE]  
> This API is temporary and is intended only for specific scenarios such as MindIO fast recovery. Direct calls by customers are currently not recommended. This API may change in later versions, and compatibility is not guaranteed.

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->

## Function

Stops computation on the specified NPU device and clears unexecuted computations on that device. This API can be obtained and called using `dlopen(libtorch_npu.so)` and `dlsym`.

## Definition File

torch_npu/csrc/core/npu/NPURecovery.h

## Prototype

```cpp
int torch_npu_stop_device(int device_id);
```

## Parameters

**`device_id`** (`int`): Required. Specifies the NPU device ID to stop. The value range is `0 <= device_id < device_count`, where `device_count` is the number of NPU devices visible in the current environment. For example, passing `0` stops visible NPU device 0.

## Return Values

`int`

Represents the execution result. `0` indicates success, and `1` indicates failure.

## Constraints

- This API can be used only in stop-on-error mode.
- Before calling this API, ensure that `device_id` satisfies `0 <= device_id < device_count`. This API does not verify this parameter. Passing an invalid value may cause an abnormal process exit.
- After calling this API, if you need to synchronize the `torch_npu` internal exception handling state with the HCCL watchdog state, call `torch_npu.npu.mark_device_stopped`.
