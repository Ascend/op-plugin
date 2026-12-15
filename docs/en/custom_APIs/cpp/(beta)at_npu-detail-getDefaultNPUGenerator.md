# (beta) at_npu::detail::getDefaultNPUGenerator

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

Obtains the default random number generator for the specified NPU device, and returns `const at::Generator&`.

## Definition File

torch_npu/csrc/aten/NPUGeneratorImpl.h

## Prototype

```cpp
const at::Generator& at_npu::detail::getDefaultNPUGenerator(c10::DeviceIndex device_index = -1)
```

## Parameters

**`device_index`** (`c10::DeviceIndex`): Optional. Specifies the NPU device ID to obtain the generator. The default value `-1` indicates the current NPU device. If the device ID is explicitly specified, it must satisfy `0 <= device_index < c10_npu::device_count()`.
