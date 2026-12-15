# (beta) at_npu::detail::createNPUGenerator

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

Creates a new random number generator for the specified NPU device and returns `at::Generator`. When `device_index` is `-1`, the current device is used.

## Definition File

`torch_npu/csrc/aten/NPUGeneratorImpl.h`

## Prototype

```cpp
at::Generator at_npu::detail::createNPUGenerator(c10::DeviceIndex device_index = -1)
```

## Parameters

**`device_index`** (`DeviceIndex`): Optional. NPU device ID for which the generator is created. The value range is [0, number of NPU devices - 1], and the default value is `-1` (indicating the current device).
