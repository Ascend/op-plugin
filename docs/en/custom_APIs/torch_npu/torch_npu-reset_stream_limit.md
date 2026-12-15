# torch.npu.reset_stream_limit

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->

## Function

Resets the device resource limit of a specified stream to the default configuration after the [torch.npu.set_stream_limit](torch_npu-set_stream_limit.md) API has been used to set a custom device resource limit for that stream. The default Device resource limits can then be queried by calling the [torch.npu.get_stream_limit](torch_npu-get_stream_limit.md) API.

## Prototype

```python
torch.npu.reset_stream_limit(stream) -> None
```

## Parameters

**`stream`** (`torch_npu.npu.Stream`): Required. Stream for resetting the resource limit.

## Return Values

`None`

No value is returned.

## Constraints

None

## Example

 ```python
 # First set the maximum number of Cube and Vector cores for the stream, then clear the custom limits for that stream.
 import torch
 import torch_npu

 cube_num = 12
 vector_num = 24
 torch.npu.set_stream_limit(torch.npu.current_stream(), cube_num, vector_num)
 torch.npu.reset_stream_limit(torch.npu.current_stream())
 ```
