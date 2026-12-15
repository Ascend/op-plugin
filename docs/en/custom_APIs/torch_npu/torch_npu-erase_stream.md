# torch_npu.erase_stream

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas training products</term>: Supported
<!-- end id3 -->

## Function

- Removes the marker indicating that a `Tensor` has been used by a stream, which was added to the memory pool by using `record_stream`.

- Memory between multiple streams can be reused. By default, the memory pool is marked through `record_stream` to prevent memory that should not be reused from being returned to the pool prematurely, which could cause conflicts. The memory pool, during each memory allocation, uses events on the device to check whether the operators have finished executing, allowing safe memory release. However, this combination of host and device mechanisms can have side effects: if the host issues commands much faster than the device can execute them, it may lead to higher peak memory usage, because when the host queries, the device has not yet finished execution.

- The current API provides an `erase_stream` capability, which achieves early return to the memory pool by actively erasing and releasing memory after the event wait. Since subsequent operators are guaranteed to execute only after the event wait, the memory released early back to the memory pool will not be trampled by the subsequent operators.

## Prototype

```python
torch_npu.erase_stream(tensor, stream) -> None
```

## Parameters

- **`tensor`** (`Tensor`): Required. Tensor from which the marker needs to be removed.
- **`stream`** (`torch_npu.npu.Stream`): Required. Stream to which the removed marker belongs.

## Return Values

`None`

No value is returned.

## Constraints

This API must be used in combination with an event wait to ensure that the marker is removed only after the operator execution is complete, thereby avoiding memory corruption.

## Example

```python
# Record an Event on a computation stream, register a wait on another stream, and then remove the association between the tensor and the recorded stream.
import torch
import torch_npu
stream1 = torch_npu.npu.Stream()
stream2 = torch_npu.npu.Stream()
event = torch_npu.npu.Event()
with torch_npu.npu.stream(stream2):
    matrix1 = torch.ones(1000, 1000, device='npu')
    matrix2 = torch.ones(1000, 1000, device='npu')
    tensor1 = torch.matmul(matrix1, matrix2)
    data_ptr1 = tensor1.data_ptr()
    print(data_ptr1)
    tensor1.record_stream(stream1)
    event.record(stream2)  # Record event
    event.wait(stream1)    # Wait for the event to complete, ensuring the operation has finished
    torch_npu.erase_stream(tensor1, stream1)
    del tensor1
    tensor2 = torch.ones(1000, 1000, device='npu')
    print(tensor2.data_ptr())
```

The output example is as follows:

```text
20616943637504
20616943637504
```
