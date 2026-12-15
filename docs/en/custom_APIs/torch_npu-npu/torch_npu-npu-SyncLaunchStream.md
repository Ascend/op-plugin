# torch_npu.npu.SyncLaunchStream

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
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Creates a synchronous delivery `NPUStream`. Tasks delivered on this stream no longer use the `taskqueue` for asynchronous delivery. In cluster scenarios, when a device fails and other devices save checkpoints, this synchronous stream can be used for checkpoint saving.

## Prototype

```python
torch_npu.npu.SyncLaunchStream(device)
```

## Parameters

**`device`** (`torch.device`, `int`, or `str`): Optional. Specifies the NPU that creates the stream. Device numbers can be expressed as integers or 'npu:0'. The default value is `None` or the current device is used when passing a negative integer.

## Return Values

For a created `NPUStream`, tasks issued on this stream no longer use `taskqueue` for asynchronous dispatch.

## Constraints

- Since it is no longer issued to the `taskqueue`, the issuance performance of this stream is lower compared to ordinary streams. You are advised to create a synchronous `NPUStream` when some devices fail during cluster training and other devices save checkpoints.
- The synchronous stream pool supports up to four streams. Creating more than four streams causes streams to be reused cyclically from the pool.

## Example

```python
import torch
import torch_npu
# Create a synchronous dispatch stream on the current NPU device.
s = torch_npu.npu.SyncLaunchStream()
with torch.npu.stream(s):
    tensor1 = torch.randn(4).npu()
    tensor2 = tensor1 + tensor1
    # Wait for the computation already issued on this stream to complete.
    s.synchronize()
```
