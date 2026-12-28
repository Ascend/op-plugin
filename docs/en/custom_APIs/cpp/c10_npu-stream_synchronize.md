# c10_npu::stream_synchronize

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->

## Function

Synchronizes an NPU stream. This function is identical to `c10::cuda::stream_synchronize`.

## Definition File

torch_npu/csrc/core/npu/NPUFunctions.h

## Prototype

```cpp
void stream_synchronize(aclrtStream stream)
```

## Parameters

**`stream`** (`aclrtStream`): Required. Pass in a valid NPU stream handle that needs to be synchronized. For example, you can get the stream handle of the current device through `c10_npu::getCurrentNPUStream().stream()`.

## Return Values

None

## Constraints

None

## Example

```cpp
// Obtain the NPU stream for the current device and wait for all submitted tasks on the stream to complete.
auto stream = c10_npu::getCurrentNPUStream();
c10_npu::stream_synchronize(stream.stream());
```
