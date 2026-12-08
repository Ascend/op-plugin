# （beta）class at_npu::NPUGeneratorImpl

## 产品支持情况

<!-- npu="910" id1 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->

## 功能说明

NPUGeneratorImpl是一个随机数生成器类，实现了NPU设备随机数的相关功能，可用于众多依赖随机数的方法。

## 定义文件

torch_npu/csrc/aten/NPUGeneratorImpl.h

## 成员函数

- **at_npu::NPUGeneratorImpl::NPUGeneratorImpl(c10::DeviceIndex device_index = -1)**

    NPUGeneratorImpl构造函数，指定NPU设备id构造生成器，与at::CUDAGeneratorImpl::CUDAGeneratorImpl(c10::DeviceIndex _device_index_)相同。

    device_index：DeviceIndex类型，指定NPU设备id。

- **std::shared_ptr\<NPUGeneratorImpl> at_npu::NPUGeneratorImpl::clone()**

    NPUGeneratorImpl拷贝函数，返回值类型shared_ptr\<NPUGeneratorImpl>，返回NPUGeneratorImpl拷贝，与std::shared_ptr\<CUDAGeneratorImpl> at::CUDAGeneratorImpl::clone()相同。

- **void at_npu::NPUGeneratorImpl::set_current_seed(uint64_t seed)**

    NPUGeneratorImpl随机种子设置，设置当前的随机种子，与at::CUDAGeneratorImpl::set_current_seed(uint64_t _seed_)相同。

    seed：uint64_t类型，待设置的随机种子。

- **void at_npu::NPUGeneratorImpl::set_offset(uint64_t offset)**

    NPUGeneratorImpl offset设置，与at::CUDAGeneratorImpl::set_offset(uint64_t _offset_)相同。

    offset：uint64_t类型，待设置的offset。

- **uint64_t at_npu::NPUGeneratorImpl::current_seed()**

    NPUGeneratorImpl随机种子获取，返回值类型uint64_t，返回当前的随机种子，与at::CUDAGeneratorImpl::current_seed()相同。

- **uint64_t at_npu::NPUGeneratorImpl::get_offset()**

    NPUGeneratorImpl偏移量获取，返回值类型uint64_t，返回offset，与at::CUDAGeneratorImpl::get_offset()相同。

- **uint64_t at_npu::NPUGeneratorImpl::seed()**

    NPUGeneratorImpl随机种子更新，返回值类型uint64_t，生成并返回新的随机种子，与at::CUDAGeneratorImpl::seed()相同。

- **void at_npu::NPUGeneratorImpl::set_state(const c10::TensorImpl& new_state)**

    NPUGeneratorImpl状态设置，设置指定状态，与void at::CUDAGeneratorImpl::set_state(const c10::TensorImpl& _new_state_)相同。

    new_state：TensorImpl类型，待设置的状态，需要通过at::detail::check_rng_state检测。

- **c10::intrusive_ptr\<c10::TensorImpl> at_npu::NPUGeneratorImpl::get_state() const**

    NPUGeneratorImpl状态获取，返回值类型intrusive_ptr\<c10::TensorImpl>，返回生成器状态，与c10::intrusive_ptr\<c10::TensorImpl> at::CUDAGeneratorImpl::get_state()相同。

- **void at_npu::NPUGeneratorImpl::set_philox_offset_per_thread(uint64_t offset)**

    NPUGeneratorImpl设置每条线程的philox offset，用于curandStatePhilox4_32_10，与void at::CUDAGeneratorImpl::set_philox_offset_per_thread(uint64_t _offset_)相同。

    offset：uint64_t类型，待设置的philox offset。

- **uint64_t at_npu::NPUGeneratorImpl::philox_offset_per_thread()**

    NPUGeneratorImpl获取每条线程的philox offset，返回值类型uint64_t，与uint64_t at::CUDAGeneratorImpl::philox_offset_per_thread()相同。

- **at_npu::PhiloxNpuState at_npu::NPUGeneratorImpl::philox_npu_state(uint64_t increment)**

    NPUGeneratorImpl philox NPU state捕获，返回值类型PhiloxNpuState，与at::PhiloxCudaState at::CUDAGeneratorImpl::philox_cuda_state(uint64_t _increment_)相同。

    increment：uint64_t类型，philox offset增量。

- **std::pair<uint64_t, uint64_t> at_npu::NPUGeneratorImpl::philox_engine_inputs(uint64_t increment)**

    NPUGeneratorImpl philox_engine输入获取，返回值类型pair<uint64_t, uint64_t>，包含随机种子和philox offset值，与std::pair<uint64_t, uint64_t> at::CUDAGeneratorImpl::philox_engine_inputs(uint64_t _increment_)相同。

    increment：uint64_t类型，philox offset增量。

- **c10::DeviceType at_npu::NPUGeneratorImpl::device_type()**

    NPUGeneratorImpl设备类型获取，返回值类型DeviceType，与c10::DeviceType at::CUDAGeneratorImpl::device_type()相同。

PyTorch 2.5.1及以上版本，移除以下成员函数，PyTorch 2.5.1之前版本以下成员函数仍旧存在：

- **void at_npu::NPUGeneratorImpl::capture_prologue(int64_t* offset_extragraph)**

    为NPUGraph开始图捕获并设置图外偏移量。

    `offset_extragraph`（`int64_t*`）：指向用于保存图外偏移量的整数。

- **uint64_t at_npu::NPUGeneratorImpl::capture_epilogue()**

    NPUGeneratorImpl结束图捕获，返回值类型uint64_t，关闭图捕获并返回预留区域大小offset_extragraph，与uint64_t at::CUDAGeneratorImpl::capture_epilogue()相同。

PyTorch2.5.1及以上版本，新增以下成员函数：

- **void at_npu::NPUGeneratorImpl::graphsafe_set_state(const c10::intrusive_ptr\<c10::GeneratorImpl>& state)**

    在capture状态下为aclgraph设置期望的随机数生成状态，与`at::CUDAGeneratorImpl::graphsafe_set_state`功能相同。
    
    state：c10::intrusive_ptr类型，待设置的随机数生成器状态。
- **c10::intrusive_ptr\<c10::GeneratorImpl> at_npu::NPUGeneratorImpl::graphsafe_get_state() const**

    在capture状态下为aclgraph查询随机数生成对象，与c10::intrusive_ptr\<c10::GeneratorImpl> at::CUDAGeneratorImpl::graphsafe_get_state()功能相同。
    
    返回值为c10::GeneratorImpl对象。
- **void at_npu::NPUGeneratorImpl::register_graph(c10_npu::NPUGraph\* graph)**

    为NPUGeneratorImpl对象注册aclgraph图对象，进行统一管理，与void at::CUDAGeneratorImpl::register_graph(CUDAGraph* graph)功能相同。
- **void at_npu::NPUGeneratorImpl::unregister_graph(c10_npu::NPUGraph\* graph)**

    为NPUGeneratorImpl对象移除aclgraph图对象，在图对象的析构时会调用，与void at::CUDAGeneratorImpl::unregister_graph(CUDAGraph* graph)功能相同。
