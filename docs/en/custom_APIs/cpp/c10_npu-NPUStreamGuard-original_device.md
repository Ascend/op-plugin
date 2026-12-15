# c10_npu::NPUStreamGuard::original_device

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->

## Function

Returns the NPU device used by the current thread before constructing the Guard.

## Definition File

torch_npu/csrc/core/npu/NPUGuard.h

## Prototype

```cpp
c10::Device c10_npu::NPUStreamGuard::original_device() const
```

## Parameters

None

## Return Values

`c10::Device`

Returns the NPU device used by the current thread before the Guard was constructed. After `reset_stream()` is called, `original_device()` still returns the original device.

## Constraints

None
