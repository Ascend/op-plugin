# (beta) struct c10_npu::NPUEvent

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

`NPUEvent` is an event class that implements NPU device event management functions. It can monitor device progress, measure timing accurately, and synchronize NPU streams.

## Definition File

`torch_npu/csrc/core/npu/NPUEvent.h`

## Member Functions

- **c10_npu::NPUEvent::NPUEvent()**

    Constructs an empty `NPUEvent`. The behavior is the same as that of `at::cuda::CUDAEvent::CUDAEvent()`.

- **c10_npu::NPUEvent::NPUEvent(unsigned int flags)**

    Constructs an `NPUEvent` with the specified flags. The behavior is the same as that of `at::cuda::CUDAEvent::CUDAEvent(unsigned int _flags_)`.

    **`flags`** (`unsigned int`): Required for this overload. Passes the value to CANN's `aclrtCreateEventWithFlag`. For example, `ACL_EVENT_SYNC` creates a synchronization event. When the parameterless constructor is used, `ACL_EVENT_SYNC` is selected if the runtime supports the extended event creation API; otherwise, `ACL_EVENT_DEFAULT` is used.

- **c10_npu::NPUEvent::\~NPUEvent()**

    Destroys the `NPUEvent` object. The behavior is the same as that of `at::cuda::CUDAEvent::~CUDAEvent()`.

- **c10_npu::NPUEvent::NPUEvent(c10_npu::NPUEvent&& other)**

    Move-constructs an `NPUEvent` from another event. The behavior is the same as that of `at::cuda::CUDAEvent::CUDAEvent(at::cuda::CUDAEvent&& _other_)`.

    **`other`** (`NPUEvent`): Event to move.

- **c10_npu::NPUEvent::operator aclrtEvent()**

    Converts `NPUEvent` to `aclrtEvent`. The behavior is the same as that of `at::cuda::CUDAEvent::operator cudaEvent_t()`.

- **c10::optional\<at::Device> c10_npu::NPUEvent::device()**

    Obtains the device associated with `NPUEvent`. The return type is `c10::optional<at::Device>`. The behavior is the same as that of `c10::optional<at::Device> at::cuda::CUDAEvent::device()`.

- **bool c10_npu::NPUEvent::isCreated()**

    Queries whether `NPUEvent` has been created. The return type is `bool`. `true` indicates that the event has been created. The behavior is the same as that of `bool at::cuda::CUDAEvent::isCreated()`.

- **c10::DeviceIndex c10_npu::NPUEvent::device_index()**

    Obtains the device ID associated with `NPUEvent`. The return type is `c10::DeviceIndex`. The behavior is the same as that of `c10::DeviceIndex at::cuda::CUDAEvent::device_index()`.

- **aclrtEvent c10_npu::NPUEvent::event()**

    Obtains the underlying ACL event for `NPUEvent`. The return type is `aclrtEvent`. The behavior is the same as that of `cudaEvent_t at::cuda::CUDAEvent::event()`.

- **bool c10_npu::NPUEvent::query()**

    Queries whether all work submitted to `NPUEvent` has completed. The return type is `bool`. `true` indicates that all submitted work has completed. The behavior is the same as that of `bool at::cuda::CUDAEvent::query()`.

- **void c10_npu::NPUEvent::record()**

    Records `NPUEvent` on the current stream. The behavior is the same as that of `void at::cuda::CUDAEvent::record()`.

- **void c10_npu::NPUEvent::record(const c10_npu::NPUStream& stream)**

    Records `NPUEvent` on the specified stream. The behavior is the same as that of `void at::cuda::CUDAEvent::record(const c10::cuda::CUDAStream& _stream_)`.

    **`stream`** (`NPUStream`): Stream on which to record the event.

- **void c10_npu::NPUEvent::recordOnce(const c10_npu::NPUStream& stream)**

    Records `NPUEvent` once on the specified stream if it has not been recorded before. The behavior is the same as that of `void at::cuda::CUDAEvent::recordOnce(const c10::cuda::CUDAStream& _stream_)`.

    **`stream`** (`NPUStream`): Stream on which to record the event.

- **void c10_npu::NPUEvent::block(const c10_npu::NPUStream& stream)**

    Makes the specified stream wait for `NPUEvent` to complete. The behavior is the same as that of `void at::cuda::CUDAEvent::block(const c10::cuda::CUDAStream& _stream_)`.

    **`stream`** (`NPUStream`): Stream that waits for the event to complete.

- **float c10_npu::NPUEvent::elapsed_time(const c10_npu::NPUEvent& other)**

    Returns the time elapsed from the recorded event to `other`, in milliseconds. The return type is `float`. The behavior is the same as that of `float at::cuda::CUDAEvent::elapsed_time(const at::cuda::CUDAEvent& _other_)`.

    **`other`** (`NPUEvent`): End event used to calculate the elapsed time.

- **void c10_npu::NPUEvent::synchronize()**

    Synchronizes `NPUEvent` and waits until the event completes. The behavior is the same as that of `void at::cuda::CUDAEvent::synchronize()`.
