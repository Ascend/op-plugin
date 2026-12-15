# (beta) c10_npu::device_count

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

Obtains the number of NPU devices visible to the current process.

## Definition File

torch_npu/csrc/core/npu/NPUFunctions.h

## Prototype

```cpp
c10::DeviceIndex c10_npu::device_count()
```

## Return Values

`c10::DeviceIndex` represents the number of visible NPU devices. It returns `0` when no NPU is visible. When the returned value `count` is greater than `0`, valid device IDs range from `0` to `count - 1`.
