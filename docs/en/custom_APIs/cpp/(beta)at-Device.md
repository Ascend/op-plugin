# (beta) at::Device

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

Adds support for the NPU field to the Device type after TorchNPU is installed, allowing a device to be specified using a string description.

## Definition File

`c10/core/Device.h` (PyTorch header file)

## Prototype

```cpp
at::Device(const std::string &device_string)
```

## Parameters

**`device_string`** (`const std::string&`): Required. The device string format is `npu` or `npu:<device-index>`. For example, `at::Device("npu:0")` specifies the 0th visible NPU, and `at::Device(`npu`)` only specifies the device type. When accessing a device with an explicit index, the index must satisfy `0 <= device-index < c10_npu::device_count()`.
