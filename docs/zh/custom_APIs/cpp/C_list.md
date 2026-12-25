# C++接口列表

本文档介绍TorchNPU提供的C++扩展接口，涵盖NPU设备初始化与释放、设备与流管理、事件与随机数管理、Tensor格式处理及分布式通信等基础能力，并补充LibTorch Stable ABI与ATB C++接口，适用于需要在C++侧进行深度优化的开发者。

## 常规C++接口

常规C++接口覆盖了NPU设备初始化与释放、设备/流管理、事件与随机数管理、Tensor格式处理以及分布式通信等基础能力，详细接口见表1。这些接口符号统一由`libtorch_npu.so`导出。自定义C++扩展直接引用PyTorch的Python符号时，建议在扩展的链接配置中显式链接`libtorch_python.so`。

**表1** C++ API

| API名称 | 说明 |
| --- | --- |
| [（beta）torch_npu::init_npu](（beta）torch_npu-init_npu.md) | 初始化NPU设备。 |
| [（beta）torch_npu::finalize_npu](（beta）torch_npu-finalize_npu.md) | 反初始化NPU设备，即进行NPU资源释放。 |
| [（beta）torch::npu::synchronize](（beta）torch-npu-synchronize.md) | NPU设备同步接口，该接口会阻塞当前线程，直到所有已提交给NPU设备的计算任务执行完毕，与void torch::cuda::synchronize(int64_t device_index = -1)相同。 |
| [（beta）c10::npu::current_device](（beta）c10-npu-current_device.md) | 获取当前NPU设备ID，返回值类型为DeviceIndex，与c10::DeviceIndex c10::cuda::current_device()相同。 |
| [（beta）at::Device](（beta）at-Device.md) | 在安装TorchNPU后，Device类型新增支持NPU字段，可以从字符串描述中指定设备。 |
| [（beta）struct c10_npu::NPUEvent](（beta）struct-c10_npu-NPUEvent.md) | NPUEvent是一个事件类，实现了NPU设备事件管理的相关功能，可用于监控设备的进度、精确测量计时以及同步NPU流。 |
| [（beta）class at_npu::NPUGeneratorImpl](（beta）class-at_npu-NPUGeneratorImpl.md) | NPUGeneratorImpl是一个随机数生成器类，实现了NPU设备随机数的相关功能，可用于众多依赖随机数的方法。 |
| [（beta）at_npu::detail::getDefaultNPUGenerator](（beta）at_npu-detail-getDefaultNPUGenerator.md) | 获取指定NPU设备的默认随机数生成器，返回const at::Generator&。 |
| [（beta）at_npu::detail::createNPUGenerator](（beta）at_npu-detail-createNPUGenerator.md) | 用于创建NPU设备默认生成器，返回值类型为at::Generator，与at::Generator at::cuda::detail::createCUDAGenerator(c10::DeviceIndex _device_index_ = -1)相同。 |
| [（beta）class c10_npu::NPUStream](（beta）class-c10_npu-NPUStream.md) | NPUStream是一个NPU流类，实现了NPU流管理的相关功能，属于NPU设备的线性执行序列。 |
| [（beta）c10_npu::getNPUStreamFromPool](（beta）c10_npu-getNPUStreamFromPool.md) | 从NPU流池中获取一条新流，流是从池中预先分配的，并以循环的方式获取。 |
| [（beta）c10_npu::getDefaultNPUStream](（beta）c10_npu-getDefaultNPUStream.md) | 获取默认NPU流，返回值类型NPUStream，其功能和使用方式与c10::cuda::CUDAStream c10::cuda::getDefaultCUDAStream(c10::DeviceIndex device_index = -1)相同。 |
| [（beta）c10_npu::getCurrentNPUStream](（beta）c10_npu-getCurrentNPUStream.md) | 通过设备ID获取当前NPU流，返回值类型为NPUStream，其功能和使用方式与c10::cuda::CUDAStream c10::cuda::getCurrentCUDAStream(c10::DeviceIndex _device_index_ = -1)相同。 |
| [（beta）c10_npu::setCurrentNPUStream](（beta）c10_npu-setCurrentNPUStream.md) | 设置当前NPU流，与void c10::cuda::setCurrentCUDAStream(c10::cuda::CUDAStream _stream_)相同。 |
| [（beta）class at_npu::native::OpCommand](（beta）class-at_npu-native-OpCommand.md) | OpCommand是一个封装底层算子调用的类，实现了NPU设备底层算子调用的相关功能。 |
| [（beta）struct c10_npu::NPUHooksInterface](（beta）struct-c10_npu-NPUHooksInterface.md) | NPUHooksInterface是一个Hook接口类，提供了NPU Hook的相关接口。 |
| [（beta）struct c10_npu::NPUHooksArgs](（beta）struct-c10_npu-NPUHooksArgs.md) | NPUHooksArgs继承自at::PrivateUse1HooksArgs，用于注册NPU Hook。 |
| [（beta）c10_npu::device_count](（beta）c10_npu-device_count.md) | 获取当前进程可见的NPU设备数量。 |
| [（beta）c10_npu::GetDevice](（beta）c10_npu-GetDevice.md) | NPU设备ID获取，返回值类型为aclError，与PyTorch 1.11.0版本中c10::cuda::GetDevice函数的返回值类型cudaError_t相同。 |
| [（beta）c10_npu::SetDevice](（beta）c10_npu-SetDevice.md) | NPU设备设置，用于指定当前线程使用的NPU设备，返回值类型aclError。 |
| [（beta）c10_npu::current_device](（beta）c10_npu-current_device.md) | NPU设备ID获取，返回值类型为DeviceIndex，表示获取到的设备ID，与PyTorch的1.11.0版本中c10::DeviceIndex c10::cuda::current_device()相同，与c10_npu::GetDevice的主要区别是增加了错误检查。 |
| [（beta）c10_npu::set_device](（beta）c10_npu-set_device.md) | NPU设备设置，与PyTorch的1.11.0版本中void c10::cuda::set_device(c10::DeviceIndex device)相同，与c10_npu::SetDevice的主要区别是增加了错误检查。 |
| [（beta）c10_npu::warning_state](（beta）c10_npu-warning_state.md) | 返回同步调试状态对象的引用，类型为c10_npu::WarningState&。 |
| [（beta）c10_npu::warn_or_error_on_sync](（beta）c10_npu-warn_or_error_on_sync.md) | 当NPU同步时，该接口根据当前警告等级决定报错还是仅告警，并且无返回值，其行为与void c10::cuda::warn_or_error_on_sync()相同。 |
| [（beta）at_npu::native::get_npu_format](（beta）at_npu-native-get_npu_format.md) | 获取NPU tensor的格式信息，返回值为int64_t类型。 |
| [（beta）at_npu::native::get_npu_storage_sizes](（beta）at_npu-native-get_npu_storage_sizes.md) | 获取NPU Tensor存储的各维度大小，返回值类型vector<int64_t>，表示NPU Tensor底层存储每一维的大小。 |
| [（beta）at_npu::native::npu_format_cast](（beta）at_npu-native-npu_format_cast.md) | NPU Tensor格式转换，返回值类型Tensor，表示转换后的Tensor。 |
| [（beta）at_npu::native::empty_with_format](（beta）at_npu-native-empty_with_format.md) | 获取指定格式的NPU空tensor，返回值类型Tensor，表示获取的空tensor。 |
| [（beta）c10_npu::c10_npu_get_error_message](（beta）c10_npu-c10_npu_get_error_message.md) | 获取CANN运行时的报错信息。 |
| [（beta）at_npu::native::npu_dropout_gen_mask](（beta）at_npu-native-npu_dropout_gen_mask.md) | 训练过程中，按照概率p随机生成mask，用于元素置零。 |
| [at_npu::native::empty_with_swapped_memory](at_npu-native-empty_with_swapped_memory.md) | 申请一个设备信息为NPU且实际内存在Host侧的特殊Tensor。 |
| [c10_npu::NPUStreamGuard](c10_npu-NPUStreamGuard.md) | NPU设备流Guard，保证作用域内的设备流，与c10::cuda::CUDAStreamGuard相同。 |
| [c10_npu::NPUStreamGuard::current_device](c10_npu-NPUStreamGuard-current_device.md) | 返回该Guard设置的当前NPU设备。 |
| [c10_npu::NPUStreamGuard::current_stream](c10_npu-NPUStreamGuard-current_stream.md) | 返回使用此设备流Guard设置的最新NPU流。 |
| [c10_npu::NPUStreamGuard::NPUStreamGuard](c10_npu-NPUStreamGuard-NPUStreamGuard.md) | 构造函数，创建一个流Guard，将当前的NPU设备设置为与传入流关联的设备，并将该设备上的当前NPU流设置为传入流。 |
| [c10_npu::NPUStreamGuard::original_device](c10_npu-NPUStreamGuard-original_device.md) | 返回构造Guard前当前线程使用的NPU设备。  |
| [c10_npu::NPUStreamGuard::original_stream](c10_npu-NPUStreamGuard-original_stream.md) | 返回构造Guard前，原NPU设备上使用的流。|
| [c10_npu::NPUStreamGuard::reset_stream](c10_npu-NPUStreamGuard-reset_stream.md) | 给Guard重新设置NPU流。 |
| [c10_npu::stream_synchronize](c10_npu-stream_synchronize.md) | NPU设备流同步，与c10::cuda::stream_synchronize相同。 |
| [c10d_npu::ProcessGroupHCCL](c10d_npu-ProcessGroupHCCL.md) | ProcessGroupHCCL继承自c10d::Backend，实现HCCL后端的相关接口，用于通信算子调用。 |
| [c10d_npu::ProcessGroupHCCL::batch_isend_irecv](c10d_npu-ProcessGroupHCCL-batch_isend_irecv.md) | 发送或接收一批Tensor，异步处理P2P操作序列中的每一个操作，并返回对应的请求。 |
| [（beta）torch_npu_set_device](（beta）torch_npu_set_device.md) | 设置当前线程使用的NPU设备。 |
| [（beta）torch_npu_stop_device](（beta）torch_npu_stop_device.md) | 停止指定NPU设备上的计算，清除该设备上未执行的计算。 |

## LibTorch Stable ABI接口

PyTorch原生社区已提供LibTorch Stable ABI能力，提供一组稳定的二进制接口，让自定义算子和C++扩展无需绑定特定PyTorch版本也能跨版本兼容。TorchNPU在此基础上补充NPU侧能力，对外提供以下接口：

- [`torch_npu/csrc/inductor/aoti_torch/c/shim.h`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/torch_npu/csrc/inductor/aoti_torch/c/shim.h)：补充NPU设备类型及NPU相关Stable ABI接口。
- [`torch_npu/csrc/inductor/aoti_torch/generated/c_shim_npu.h`](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/torch_npu/csrc/inductor/aoti_torch/generated/v2r13/c_shim_npu.h)：提供NPU算子的Stable ABI声明，接口名形如`aoti_torch_npu_*`。
- `libtorch_npu.so`：导出上述NPU新增Stable ABI接口符号。

## ATB C++接口说明

TorchNPU提供了一组ATB C++接口，用于在C++侧调用已暴露的ATB能力。这组接口通过统一入口头文件对外提供。

- [`op_plugin/include/atb_ops.h`](../../../../op_plugin/include/atb_ops.h)：ATB C++接口统一入口头文件。
- [`op_plugin/config/atb_ops.yaml`](../../../../op_plugin/config/atb_ops.yaml)：当前对外暴露接口列表。
- `libop_plugin_atb.so`：导出上述ATB C++接口对应符号。

相关接口可通过`at_npu::native::atb`命名空间访问。
