# (beta) torch_npu::init_npu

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

Initializes the NPU device.

## Definition File

torch_npu/csrc/libs/init_npu.h

## Prototype

```cpp
void torch_npu::init_npu(const c10::DeviceIndex device_index = 0)
void torch_npu::init_npu(const std::string& device_str)
void torch_npu::init_npu(const at::Device& device)
```

## Parameters

- **`device_index`** (`c10::DeviceIndex`): Optional. Device index for the index-based overload. The default value is `0`. If specified explicitly, the NPU device ID must satisfy `0 <= device_index < c10_npu::device_count()`, for example `torch_npu::init_npu(0)`.
- **`device_str`** (`const std::string&`): Required. Device string for the string-based overload. The format is `npu` or `npu:<device-index>`, for example `torch_npu::init_npu("npu:0")`.
- **`device`** (`const at::Device&`): Required. Device object for the `at::Device` overload. The device type must be NPU, for example `torch_npu::init_npu(at::Device("npu:0"))`.
