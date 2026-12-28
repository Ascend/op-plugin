# (beta) class c10_npu::NPUStream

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

`NPUStream` is an NPU stream class that implements NPU stream management functions. It represents a linear execution sequence on an NPU device.

## Definition File

`torch_npu/csrc/core/npu/NPUStream.h`

## Member Functions

- **c10_npu::NPUStream::NPUStream(c10::Stream stream)**

    Constructs an NPU stream from the specified stream. The behavior is the same as that of `c10::cuda::CUDAStream::CUDAStream(c10::Stream _stream_)`.

    **`stream`** (`Stream`): Input stream. It must be an NPU stream.

- **c10_npu::NPUStream::NPUStream(Unchecked, c10::Stream stream)**

    Constructs an NPU stream from the specified stream without checking whether it is an NPU stream. The behavior is the same as that of `c10::cuda::CUDAStream::CUDAStream(Unchecked, c10::Stream _stream_)`.

    **`stream`** (`c10::Stream`): Specifies the input stream to wrap.

The overload with `Unchecked` passes `NPUStream::UNCHECKED` as the first argument to directly wrap a stream known to belong to an NPU and skip the device type check.

- **c10_npu::NPUStream::\~NPUStream()**

    Destroys the `NPUStream` object. The behavior is the same as that of `c10::cuda::CUDAStream::~CUDAStream()`.

- **bool c10_npu::NPUStream::operator==(const c10_npu::NPUStream& other)**

    Overloads the `==` operator for `NPUStream`. Returns `true` if the two streams are equal after conversion to `c10::Stream`. The behavior is the same as that of `bool c10::cuda::CUDAStream::operator==(const c10::cuda::CUDAStream& _other_)`.

    **`other`** (`NPUStream`): NPU stream to compare.

- **bool c10_npu::NPUStream::operator!=(const c10_npu::NPUStream& other)**

    Overloads the `!=` operator for `NPUStream`. Returns `true` if the two streams are not equal after conversion to `c10::Stream`. The behavior is the same as that of `bool c10::cuda::CUDAStream::operator!=(const c10::cuda::CUDAStream& _other_)`.

    **`other`** (`NPUStream`): NPU stream to compare.

- **c10_npu::NPUStream::operator aclrtStream()**

    Converts `NPUStream` to `aclrtStream`. The behavior is the same as that of `c10::cuda::CUDAStream::operator cudaStream_t()`.

- **c10_npu::NPUStream::operator c10::Stream()**

    Converts `NPUStream` to `c10::Stream`. The behavior is the same as that of `c10::cuda::CUDAStream::operator c10::Stream()`.

- **c10::DeviceType c10_npu::NPUStream::device_type()**

    Obtains the device type of `NPUStream`. The return type is `c10::DeviceType`. The behavior is the same as that of `c10::DeviceType c10::cuda::CUDAStream::device_type()`.

- **c10::DeviceIndex c10_npu::NPUStream::device_index()**

    Obtains the device ID of `NPUStream`. The return type is `c10::DeviceIndex`. The behavior is the same as that of `c10::DeviceIndex c10::cuda::CUDAStream::device_index()`.

- **c10::Device c10_npu::NPUStream::device()**

    Obtains the device associated with `NPUStream`. The return value is a `c10::Device` guaranteed to represent an NPU device. The behavior is the same as that of `c10::Device c10::cuda::CUDAStream::device()`.

- **c10::StreamId c10_npu::NPUStream::id()**

    Obtains the stream ID of `NPUStream`. The return type is `c10::StreamId`. The behavior is the same as that of `c10::StreamId c10::cuda::CUDAStream::id()`.

- **bool c10_npu::NPUStream::query()**

    Queries whether `NPUStream` has completed all submitted work. The return type is `bool`. `true` indicates that all submitted work has completed. The behavior is the same as that of `bool c10::cuda::CUDAStream::query()`.

- **void c10_npu::NPUStream::synchronize()**

    Synchronizes `NPUStream` and blocks until all submitted work completes. The behavior is the same as that of `void c10::cuda::CUDAStream::synchronize()`.

- **aclrtStream c10_npu::NPUStream::stream()**

    Obtains the underlying `aclrtStream` for `NPUStream`. The return type is `aclrtStream`. The behavior is the same as that of `cudaStream_t c10::cuda::CUDAStream::stream()`.

- **c10::Stream c10_npu::NPUStream::unwrap()**

    Obtains the underlying `c10::Stream` for `NPUStream`. The return type is `c10::Stream`. The behavior is the same as that of `c10::Stream c10::cuda::CUDAStream::unwrap()`.

- **struct c10::StreamData3 c10_npu::NPUStream::pack3()**

    Packs `NPUStream` into a `c10::StreamData3` structure. The return type is `c10::StreamData3`. The behavior is the same as that of `struct c10::StreamData3 c10::cuda::CUDAStream::pack3()`.

- **c10_npu::NPUStream c10_npu::NPUStream::unpack3(c10::StreamId stream_id, c10::DeviceIndex device_index, c10::DeviceType device_type)**

    Unpacks an `NPUStream` from a `c10::StreamData3` structure. The return type is `NPUStream`. The behavior is the same as that of `c10::cuda::CUDAStream c10::cuda::CUDAStream::unpack3(c10::StreamId _stream_id_, c10::DeviceIndex _device_index_, c10::DeviceType _device_type_)`.

    **`stream_id`** (`StreamId`): Stream ID stored in the `c10::StreamData3` structure.

    **`device_index`** (`DeviceIndex`): Stored device ID in the `c10::StreamData3` structure.

    **`device_type`** (`DeviceType`): Stored device type in the `c10::StreamData3` structure.

- **void c10_npu::NPUStream::setDataPreprocessStream(bool is_data_preprocess_stream)**

    Sets or clears the data preprocessing flag for the current NPU stream of the calling thread on the current device.

    **`is_data_preprocess_stream`** (`bool`): `true` marks the current stream as a data preprocessing stream. `false` clears the flag.

- **bool c10_npu::NPUStream::isDataPreprocessStream()**

    Queries the data preprocessing flag of the current NPU stream for the calling thread on the current device. The return type is `bool`. Returns `true` if the current stream is marked as a data preprocessing stream.

- **aclrtStream c10_npu::NPUStream::stream(const bool need_empty)**

    Obtains the underlying `aclrtStream` for `NPUStream`. The return type is `aclrtStream`. The `need_empty` parameter controls whether the task queue is cleared before the stream is returned.

    **`need_empty`** (`bool`): `false` returns the current stream directly. `true` ensures that the task queue associated with the current stream is cleared before the stream is returned.

- **bool c10_npu::NPUStream::getRepoStopFlag()**

    Returns the stop flag of the task queue for the current NPU stream of the calling thread on the current device. The return type is `bool`.

- **bool c10_npu::NPUStream::isSyncLaunchStream() const**

    Returns whether this stream uses synchronous dispatch. The return type is `bool`. External streams return `false`.
