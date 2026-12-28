# torch_npu.npu.ExternalEvent().reset()

> [!NOTICE]  
> This API has been deprecated. When reusing a legacy `ExternalEvent`, reset the event according to the constraints of this API. On platforms that support native external events, new code can use `torch.npu.Event(external=True)` instead and does not need to call `reset()`.

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2 inference products</term>: Supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Supported
<!-- end id7 -->

## Function

Resets the flag set when the `record` task completes in Event reuse scenarios.

## Prototype

```python
torch_npu.npu.ExternalEvent().reset(stream=None) -> None
```

## Parameters

**`stream`** (`torch_npu.npu.Stream`): Optional. Specifies the stream used to deliver the event reset task. The default value is `None`, which means using the current NPU stream.

## Return Values

None

## Constraints

- This API is asynchronous. A successful call indicates only that the task has been delivered, not that it has completed.
- API call sequence: `torch_npu.npu.ExternalEvent().wait()` -> `torch_npu.npu.ExternalEvent().reset()` -> `torch_npu.npu.ExternalEvent().record()` or `torch_npu.npu.ExternalEvent().record()` -> `torch_npu.npu.ExternalEvent().wait()` -> `torch_npu.npu.ExternalEvent().reset()`.

## Example

```python
import torch
import torch_npu

torch.npu.set_device(0)

event = torch.npu.ExternalEvent()
default_stream = torch_npu.npu.current_stream()
stream = torch.npu.Stream()

# Register on the current stream and wait until another stream records this event.
event.wait(default_stream)
# Reset the event on the current stream to the unrecorded state.
event.reset(default_stream)
# Record events on another stream so that the waiting party can continue execution after the events arrive.
event.record(stream)
```
