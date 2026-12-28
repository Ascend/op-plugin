# (beta) torch_npu_set_device

> [!NOTICE]  
> This API is temporary and is intended only for specific scenarios such as MindIO fast recovery. Direct calls by customers are currently not recommended. This API may change in later versions, and compatibility is not guaranteed.

## Supported Products

<!-- npu="910" id1 -->
- <term>Atlas training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

Sets the NPU device used by the current thread. This API can be obtained and called using `dlopen(libtorch_npu.so)` and `dlsym`.

## Definition File

torch_npu/csrc/core/npu/NPURecovery.h

## Prototype

```cpp
int torch_npu_set_device(int device_id);
```

## Parameters

**`device_id`** (`int`): Required. Specifies the NPU device ID to set. The value range is `0 <= device_id < device_count`, where `device_count` is the number of NPU devices visible in the current environment. For example, passing `0` specifies visible NPU device 0.

## Return Values

`int`

Represents the execution result. `0` indicates success, and `1` indicates failure.

## Constraints

- Before calling this API, ensure that `device_id` satisfies `0 <= device_id < device_count`. This API does not verify this parameter. If an invalid value causes the underlying API to throw an exception, this API catches the exception and returns `1`.
