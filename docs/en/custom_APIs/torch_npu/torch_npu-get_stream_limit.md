# torch.npu.get_stream_limit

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

- Obtains the device resource limits of a specified stream.
- If the `torch.npu.set_stream_limit` API is not called to set device resource limits, then the device resource limits obtained by calling this API have the following priority: the device resource limits of the current process (set by calling the `torch.npu.set_device_limit` API) > the hardware default resource limits.
- Currently, the supported resource types are Cube Core and Vector Core.

## Prototype

```python
torch.npu.get_stream_limit(stream) ->Dict
```

## Parameters

**`stream`** (`torch_npu.npu.Stream`): Required. Stream for resource limit control.

## Return Values

`Dict`

Returns the number of Cube Core and Vector Core cores for `stream`.

## Constraints

None

## Example

 ```python
 # Set the computation core limits for the specified stream, then query the limits. In this example, 12 and 20 are the Cube and Vector core counts, respectively.
 import torch
 import torch_npu

 torch.npu.set_stream_limit(torch.npu.current_stream(),12,20)
 print(torch.npu.get_stream_limit(torch.npu.current_stream()))
 ```

 The output example is as follows:

 ```text
 {"cube_core_num":12, "vector_core_num":20}
 ```
