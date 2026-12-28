# (beta) torch_npu.npu.Event().recorded_time()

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

Obtains the time when an NPU `Event` object is recorded on the device.

## Prototype

```python
torch_npu.npu.Event().recorded_time() -> int
```

## Parameters

This member function can be called only on NPU `Event` objects.

- **`enable_timing`** (`bool`, default `False`): Parameter passed when creating the `Event` object. When set to `True`, event timing is enabled and `recorded_time()` returns a microsecond-level timestamp. When set to `False`, calling `recorded_time()` raises a `RuntimeError`.

## Return Values

- **int**: The timestamp when the event is recorded, in microseconds.

- If the `Event` has not been recorded, calling it will throw a `RuntimeError`.

## Constraints

When an `Event` object is created, the `enable_timing` parameter must be set to `True`.

## Example

```python
import torch
import torch_npu

event = torch_npu.npu.Event(enable_timing=True)
# First record the Event with timing enabled, then read its recorded timestamp (microseconds).
event.record()
res = event.recorded_time()
print(res)  # Integer timestamp in microseconds.
```
