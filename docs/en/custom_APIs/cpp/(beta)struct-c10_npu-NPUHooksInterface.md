# (beta) struct c10_npu::NPUHooksInterface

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

`NPUHooksInterface` is a hook interface class that provides interfaces related to NPU hooks.

## Definition File

`torch_npu/csrc/core/npu/NPUHooksInterface.h`

## Member Functions

For the full declaration, see the definition file `torch_npu/csrc/core/npu/NPUHooksInterface.h`.

- **const at::Generator& c10_npu::`NPUHooksInterface`::getDefaultGenerator(c10::DeviceIndex device_index) const**

Obtains the default random number generator for the specified NPU device.

**`device_index`** (`c10::DeviceIndex`): Required. Pass `-1` to use the current NPU device. If the device ID is explicitly specified, it must satisfy `0 <= device_index < c10_npu::device_count()`.
