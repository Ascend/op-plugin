# C++ APIs

This document describes the C++ extension APIs provided by TorchNPU, covering foundational capabilities such as NPU device initialization and release, device and stream management, event and random number management, tensor format handling, and distributed communication. It also supplements the LibTorch Stable ABI and ATB C++ APIs and is intended for developers who need in-depth optimization on the C++ side.

## Standard C++ APIs

The standard C++ APIs cover foundational capabilities such as NPU device initialization and release, device and stream management, event and random number management, tensor format handling, and distributed communication. For details, see Table 1. These API symbols are uniformly exported by `libtorch_npu.so`. If a custom C++ extension directly references Python symbols from PyTorch, explicitly link `libtorch_python.so` in the extension link configuration.

**Table 1** C++ APIs

| API | Description |
| --- | --- |
| [(beta) torch_npu::init_npu]((beta)torch_npu-init_npu.md) | Initializes the NPU device. |
| [(beta) torch_npu::finalize_npu]((beta)torch_npu-finalize_npu.md) | Deinitializes the NPU device, which releases NPU resources. |
| [(beta) torch::npu::synchronize]((beta)torch-npu-synchronize.md) | Synchronizes the NPU device. This API blocks the current thread until all computation tasks submitted to the NPU device complete execution and is identical to `void torch::cuda::synchronize(int64_t device_index = -1)`. |
| [(beta) c10::npu::current_device]((beta)c10-npu-current_device.md) | Obtains the current NPU device ID. The return type is `DeviceIndex`. This API is identical to `c10::DeviceIndex c10::cuda::current_device()`. |
| [(beta) at::Device]((beta)at-Device.md) | Adds support for the NPU field to the Device type after TorchNPU is installed, allowing a device to be specified using a string description. |
| [(beta) struct c10_npu::NPUEvent]((beta)struct-c10_npu-NPUEvent.md) | Implements NPU device event management as the `NPUEvent` event class. It can be used to monitor device progress, accurately measure timing, and synchronize NPU streams. |
| [(beta) class at_npu::NPUGeneratorImpl]((beta)class-at_npu-NPUGeneratorImpl.md) | Implements the `NPUGeneratorImpl` random number generator class. It provides random number functions for NPU devices and can be used by many methods that rely on random numbers. |
| [(beta) at_npu::detail::getDefaultNPUGenerator]((beta)at_npu-detail-getDefaultNPUGenerator.md) | Obtains the default random number generator for the specified NPU device and returns a `const at::Generator&`. |
| [(beta) at_npu::detail::createNPUGenerator]((beta)at_npu-detail-createNPUGenerator.md) | Creates the default generator for an NPU device. The return type is `at::Generator`, which is identical to `at::Generator at::cuda::detail::createCUDAGenerator(c10::DeviceIndex _device_index_ = -1)`. |
| [(beta) class c10_npu::NPUStream]((beta)class-c10_npu-NPUStream.md) | Implements NPU stream management as the `NPUStream` class, which represents a linear execution sequence on an NPU device. |
| [(beta) c10_npu::getNPUStreamFromPool]((beta)c10_npu-getNPUStreamFromPool.md) | Obtains a new stream from the NPU stream pool. The stream is preallocated in the pool and retrieved in a round-robin manner. The return type is `NPUStream`. |
| [(beta) c10_npu::getDefaultNPUStream]((beta)c10_npu-getDefaultNPUStream.md) | Obtains the default NPU stream. The return value type is `NPUStream`. Its function and usage are identical to `c10::cuda::CUDAStream c10::cuda::getDefaultCUDAStream(c10::DeviceIndex device_index = -1)`. |
| [(beta) c10_npu::getCurrentNPUStream]((beta)c10_npu-getCurrentNPUStream.md) | Obtains the current NPU stream by device ID. The return value type is `NPUStream`. Its function and usage are identical to `c10::cuda::CUDAStream c10::cuda::getCurrentCUDAStream(c10::DeviceIndex _device_index_ = -1)`. |
| [(beta) c10_npu::setCurrentNPUStream]((beta)c10_npu-setCurrentNPUStream.md) | Sets the current NPU stream. This API is identical to `void c10::cuda::setCurrentCUDAStream(c10::cuda::CUDAStream _stream_)`. |
| [(beta) class at_npu::native::OpCommand]((beta)class-at_npu-native-OpCommand.md) | Encapsulates calls to underlying operators as the `OpCommand` class and implements low-level operator calls on NPU devices. |
| [(beta) struct c10_npu::NPUHooksInterface]((beta)struct-c10_npu-NPUHooksInterface.md) | Provides NPU hook APIs as the `NPUHooksInterface` hook interface class. |
| [(beta) struct c10_npu::NPUHooksArgs]((beta)struct-c10_npu-NPUHooksArgs.md) | Inherits from `at::PrivateUse1HooksArgs` and is used to register NPU hooks. This structure declares no additional data members. |
| [(beta) c10_npu::device_count]((beta)c10_npu-device_count.md) | Obtains the number of NPU devices visible to the current process. The return type is `DeviceIndex`. |
| [(beta) c10_npu::GetDevice]((beta)c10_npu-GetDevice.md) | Obtains the NPU device ID. The return type is `aclError`, which is identical to the return type `cudaError_t` of the `c10::cuda::GetDevice` function in PyTorch 1.11.0. |
| [(beta) c10_npu::SetDevice]((beta)c10_npu-SetDevice.md) | Sets the NPU device. It specifies the NPU device to be used by the current thread. The return type is `aclError`. |
| [(beta) c10_npu::current_device]((beta)c10_npu-current_device.md) | Obtains the NPU device ID. The return type is `DeviceIndex`, which represents the obtained device ID. This API is identical to `c10::DeviceIndex c10::cuda::current_device()` in PyTorch 1.11.0. The main difference from `c10_npu::GetDevice` is that this API includes additional error checking. |
| [(beta) c10_npu::set_device]((beta)c10_npu-set_device.md) | Sets the NPU device. This API is identical to `void c10::cuda::set_device(c10::DeviceIndex device)` in PyTorch 1.11.0. The main difference from `c10_npu::SetDevice` is that this API includes additional error checking. |
| [(beta) c10_npu::warning_state]((beta)c10_npu-warning_state.md) | Returns a reference to the synchronous debug state object, of type `c10_npu::WarningState&`. Calling `get_sync_debug_mode()` on this object returns the current warning level, of type `SyncDebugMode`. Valid values are `L_DISABLED` (no warning), `L_WARN` (warning), and `L_ERROR` (error). |
| [(beta) c10_npu::warn_or_error_on_sync]((beta)c10_npu-warn_or_error_on_sync.md) | Raises a warning or error during NPU synchronization, with no return value. This API raises an error or logs a warning based on the current warning level, which is identical to `void c10::cuda::warn_or_error_on_sync()`. |
| [(beta) at_npu::native::get_npu_format]((beta)at_npu-native-get_npu_format.md) | Obtains the format information of an NPU tensor and returns an `int64_t` value. |
| [(beta) at_npu::native::get_npu_storage_sizes]((beta)at_npu-native-get_npu_storage_sizes.md) | Obtains the per-dimension storage sizes of an NPU tensor. The return type is `vector<int64_t>`, representing the size of each dimension in the tensor's underlying storage. |
| [(beta) at_npu::native::npu_format_cast]((beta)at_npu-native-npu_format_cast.md) | Converts the format of an NPU tensor. The return type is `Tensor`, which represents the converted tensor. |
| [(beta) at_npu::native::empty_with_format]((beta)at_npu-native-empty_with_format.md) | Obtains an empty NPU tensor in a specified format. The return type is `Tensor`, which represents the obtained empty tensor. |
| [(beta) c10_npu::c10_npu_get_error_message]((beta)c10_npu-c10_npu_get_error_message.md) | Obtains error messages from the CANN runtime. The return type is `const char *`, which represents the obtained error message. |
| [(beta) at_npu::native::npu_dropout_gen_mask]((beta)at_npu-native-npu_dropout_gen_mask.md) | Generates a random mask according to probability `p` during training, which is used to set elements to zero. |
| [at_npu::native::empty_with_swapped_memory](at_npu-native-empty_with_swapped_memory.md) | Allocates a special tensor whose device is reported as NPU but whose actual memory resides on the host. |
| [c10_npu::NPUStreamGuard](c10_npu-NPUStreamGuard.md) | Manages the NPU device stream within its execution scope. This guard is identical to `c10::cuda::CUDAStreamGuard`. |
| [c10_npu::NPUStreamGuard::current_device](c10_npu-NPUStreamGuard-current_device.md) | Returns the current NPU device set by this stream guard. |
| [c10_npu::NPUStreamGuard::current_stream](c10_npu-NPUStreamGuard-current_stream.md) | Returns the latest NPU stream set by this stream guard. |
| [c10_npu::NPUStreamGuard::NPUStreamGuard](c10_npu-NPUStreamGuard-NPUStreamGuard.md) | Creates a stream guard. It sets the current NPU device to the device associated with the provided stream and sets the current NPU stream on that device to the provided stream. When destroyed, the guard automatically restores the NPU device and stream to their pre-construction states. |
| [c10_npu::NPUStreamGuard::original_device](c10_npu-NPUStreamGuard-original_device.md) | Returns the NPU device used by the current thread before constructing the Guard. |
| [c10_npu::NPUStreamGuard::original_stream](c10_npu-NPUStreamGuard-original_stream.md) | Returns the stream used on the original NPU device before constructing the Guard. |
| [c10_npu::NPUStreamGuard::reset_stream](c10_npu-NPUStreamGuard-reset_stream.md) | Resets the NPU stream for the Guard. It resets the current stream and device to their original values, and then sets the current device to the device associated with the provided stream and sets the NPU stream on that device to the provided stream. |
| [c10_npu::stream_synchronize](c10_npu-stream_synchronize.md) | Synchronizes an NPU stream. This API is identical to `c10::cuda::stream_synchronize`. |
| [c10d_npu::ProcessGroupHCCL](c10d_npu-ProcessGroupHCCL.md) | Implements the `ProcessGroupHCCL` class, which inherits from `c10d::Backend` and provides the related HCCL backend APIs for invoking communication operators. |
| [c10d_npu::ProcessGroupHCCL::batch_isend_irecv](c10d_npu-ProcessGroupHCCL-batch_isend_irecv.md) | Sends or receives a batch of tensors, asynchronously processes each operation in the P2P operation sequence, and returns the corresponding request. |
| [(beta) torch_npu_set_device]((beta)torch_npu_set_device.md) | Sets the NPU device used by the current thread. |
| [(beta) torch_npu_stop_device]((beta)torch_npu_stop_device.md) | Stops computation on the specified NPU device and clears unexecuted computations on that device. |

## LibTorch Stable ABI APIs

The PyTorch community provides LibTorch Stable ABI capabilities, offering a set of stable binary APIs that allow custom operators and C++ extensions to maintain cross-version compatibility without being bound to a specific PyTorch version. TorchNPU supplements NPU-side capabilities and provides the following APIs:

- [`torch_npu/csrc/inductor/aoti_torch/c/shim.h`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/torch_npu/csrc/inductor/aoti_torch/c/shim.h): Supplements the NPU device type and NPU-related Stable ABI APIs.
- [`torch_npu/csrc/inductor/aoti_torch/generated/c_shim_npu.h`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/torch_npu/csrc/inductor/aoti_torch/generated/v2r13/c_shim_npu.h): Provides Stable ABI declarations for NPU operators, with API names following the pattern `aoti_torch_npu_*`.
- `libtorch_npu.so`: Exports the symbols for the newly added NPU Stable ABI APIs.

## ATB C++ API Overview

TorchNPU provides a set of ATB C++ APIs to invoke exposed ATB capabilities from C++. This set of APIs is exposed through a unified entry-point header file.

- [`op_plugin/include/atb_ops.h`](../../../../op_plugin/include/atb_ops.h): Unified entry-point header file for ATB C++ APIs.
- [`op_plugin/config/atb_ops.yaml`](../../../../op_plugin/config/atb_ops.yaml): List of currently exposed APIs.
- `libop_plugin_atb.so`: Exports the corresponding symbols for the ATB C++ APIs mentioned above.

These APIs can be accessed through the `at_npu::native::atb` namespace.
