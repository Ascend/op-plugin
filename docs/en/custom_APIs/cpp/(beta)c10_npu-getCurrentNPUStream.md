# (beta) c10_npu::getCurrentNPUStream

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

Obtains the current NPU stream through the device ID. The return type is `NPUStream`, and its function and usage are the same as those of `c10::cuda::CUDAStream c10::cuda::getCurrentCUDAStream(c10::DeviceIndex _device_index_ = -1)`.

## Definition File

torch_npu/csrc/core/npu/NPUStream.h

## Prototype

```cpp
c10_npu::NPUStream c10_npu::getCurrentNPUStream(c10::DeviceIndex device_index = -1)
```

## Parameters

**`device_index`** (`c10::DeviceIndex`): Optional. Defaults to `-1`, which indicates the current NPU device. If explicitly specified, the value range is `[0, c10_npu::device_count() - 1]`. For example, `0` indicates logical device 0.
