# (beta) c10_npu::getNPUStreamFromPool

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

Obtains a new stream from the NPU stream pool. The stream is pre-allocated from the pool and obtained in a cyclic manner. The return type is `NPUStream`.

## Definition File

torch_npu/csrc/core/npu/NPUStream.h

## Prototype

```cpp
c10_npu::NPUStream c10_npu::getNPUStreamFromPool(c10::DeviceIndex device = -1)
```

## Parameters

**`device`** (`DeviceIndex`): Optional. NPU device ID of the stream. Defaults to `-1`, which indicates the current NPU device. If an explicit number is specified, the value range is `[0, c10_npu::device_count() - 1]`. For example, `0` indicates logical device 0.
