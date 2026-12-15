# (beta) class at_npu::NPUGeneratorImpl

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

`NPUGeneratorImpl` is a random number generator class that implements random number-related functions for NPU devices and can be used in many methods that rely on random numbers.

## Definition File

`torch_npu/csrc/aten/NPUGeneratorImpl.h`

## Member Functions

- **at_npu::NPUGeneratorImpl::NPUGeneratorImpl(c10::DeviceIndex device_index = -1)**

    Constructs a generator for the specified NPU device ID. The behavior is the same as that of `at::CUDAGeneratorImpl::CUDAGeneratorImpl(c10::DeviceIndex _device_index_)`.

    **`device_index`** (`DeviceIndex`): NPU device ID.

- **std::shared_ptr\<NPUGeneratorImpl> at_npu::NPUGeneratorImpl::clone()**

    Returns a copy of `NPUGeneratorImpl` as a `std::shared_ptr<NPUGeneratorImpl>`. The behavior is the same as that of `std::shared_ptr<CUDAGeneratorImpl> at::CUDAGeneratorImpl::clone()`.

- **void at_npu::NPUGeneratorImpl::set_current_seed(uint64_t seed)**

    Sets the current random seed for `NPUGeneratorImpl`. The behavior is the same as that of `at::CUDAGeneratorImpl::set_current_seed(uint64_t _seed_)`.

    **`seed`** (`uint64_t`): Random seed to set.

- **void at_npu::NPUGeneratorImpl::set_offset(uint64_t offset)**

    Sets the offset for `NPUGeneratorImpl`. The behavior is the same as that of `at::CUDAGeneratorImpl::set_offset(uint64_t _offset_)`.

    **`offset`** (`uint64_t`): Offset to set.

- **uint64_t at_npu::NPUGeneratorImpl::current_seed()**

    Obtains the current random seed for `NPUGeneratorImpl`. The return type is `uint64_t`. The behavior is the same as that of `at::CUDAGeneratorImpl::current_seed()`.

- **uint64_t at_npu::NPUGeneratorImpl::get_offset()**

    Obtains the current offset value for `NPUGeneratorImpl`. The return type is `uint64_t`. The behavior is the same as that of `at::CUDAGeneratorImpl::get_offset()`.

- **uint64_t at_npu::NPUGeneratorImpl::seed()**

    Generates and returns a new random seed for `NPUGeneratorImpl`. The return type is `uint64_t`. The behavior is the same as that of `at::CUDAGeneratorImpl::seed()`.

- **void at_npu::NPUGeneratorImpl::set_state(const c10::TensorImpl& new_state)**

    Sets the specified state for `NPUGeneratorImpl`. The behavior is the same as that of `void at::CUDAGeneratorImpl::set_state(const c10::TensorImpl& _new_state_)`.

    **`new_state`** (`TensorImpl`): State to set. This state must be validated by `at::detail::check_rng_state`.

- **c10::intrusive_ptr\<c10::TensorImpl> at_npu::NPUGeneratorImpl::get_state() const**

    Obtains the generator state for `NPUGeneratorImpl`. The return type is `c10::intrusive_ptr<c10::TensorImpl>`. The behavior is the same as that of `c10::intrusive_ptr<c10::TensorImpl> at::CUDAGeneratorImpl::get_state()`.

- **void at_npu::NPUGeneratorImpl::set_philox_offset_per_thread(uint64_t offset)**

    Sets the Philox offset for each thread for `NPUGeneratorImpl`. This offset is used for `curandStatePhilox4_32_10`. The behavior is the same as that of `void at::CUDAGeneratorImpl::set_philox_offset_per_thread(uint64_t _offset_)`.

    **`offset`** (`uint64_t`): Philox offset to set.

- **uint64_t at_npu::NPUGeneratorImpl::philox_offset_per_thread()**

    Obtains the Philox offset for each thread for `NPUGeneratorImpl`. The return type is `uint64_t`. The behavior is the same as that of `uint64_t at::CUDAGeneratorImpl::philox_offset_per_thread()`.

- **at_npu::PhiloxNpuState at_npu::NPUGeneratorImpl::philox_npu_state(uint64_t increment)**

    Captures the Philox NPU state for `NPUGeneratorImpl`. The return type is `at_npu::PhiloxNpuState`. The behavior is the same as that of `at::PhiloxCudaState at::CUDAGeneratorImpl::philox_cuda_state(uint64_t _increment_)`.

    **`increment`** (`uint64_t`): Philox offset increment.

- **std::pair\<uint64_t, uint64_t> at_npu::NPUGeneratorImpl::philox_engine_inputs(uint64_t increment)**

    Obtains the `philox_engine` inputs for `NPUGeneratorImpl`. The return type is `std::pair<uint64_t, uint64_t>`, which contains the random seed and Philox offset value. The behavior is the same as that of `std::pair<uint64_t, uint64_t> at::CUDAGeneratorImpl::philox_engine_inputs(uint64_t _increment_)`.

    **`increment`** (`uint64_t`): Philox offset increment.

- **c10::DeviceType at_npu::NPUGeneratorImpl::device_type()**

    Obtains the device type for `NPUGeneratorImpl`. The return type is `c10::DeviceType`. The behavior is the same as that of `c10::DeviceType at::CUDAGeneratorImpl::device_type()`.

The following member functions are removed in PyTorch 2.5.1 and later. They remain available in earlier versions.

- **void at_npu::NPUGeneratorImpl::capture_prologue(int64_t* offset_extragraph)**

    Starts graph capture for `NPUGraph` and sets the extragraph offset.

    `offset_extragraph` (`int64_t*`): Pointer to the integer that stores the extragraph offset.

- **`uint64_t at_npu::NPUGeneratorImpl::capture_epilogue()`**

    Ends graph capture for `NPUGeneratorImpl` and returns the size of the reserved region, `offset_extragraph`, as a `uint64_t`. The behavior is the same as that of `uint64_t at::CUDAGeneratorImpl::capture_epilogue()`.

The following member functions are added in PyTorch 2.5.1 and later.

- **`void at_npu::NPUGeneratorImpl::graphsafe_set_state(const c10::intrusive_ptr<c10::GeneratorImpl>& state)`**

    Sets the expected random number generator state for `aclgraph` during graph capture. The behavior is the same as that of `void at::CUDAGeneratorImpl::graphsafe_set_state(const c10::intrusive_ptr<c10::GeneratorImpl>& state)`.

    **`state`** (`c10::intrusive_ptr<c10::GeneratorImpl>`): Random number generator state to set.
- **`c10::intrusive_ptr<c10::GeneratorImpl> at_npu::NPUGeneratorImpl::graphsafe_get_state() const`**

    Queries the random number generator object for `aclgraph` during graph capture. The return type is `c10::intrusive_ptr<c10::GeneratorImpl>`.

    The returned pointer refers to a `c10::GeneratorImpl` object. The behavior is the same as that of `c10::intrusive_ptr<c10::GeneratorImpl> at::CUDAGeneratorImpl::graphsafe_get_state()`.
- **`void at_npu::NPUGeneratorImpl::register_graph(c10_npu::NPUGraph* graph)`**

    Registers an `aclgraph` graph object with `NPUGeneratorImpl` for centralized management. The behavior is the same as that of `void at::CUDAGeneratorImpl::register_graph(CUDAGraph* graph)`.
- **`void at_npu::NPUGeneratorImpl::unregister_graph(c10_npu::NPUGraph* graph)`**

    Removes an `aclgraph` graph object from `NPUGeneratorImpl`. This function is called when the graph object is destroyed. The behavior is the same as that of `void at::CUDAGeneratorImpl::unregister_graph(CUDAGraph* graph)`.
