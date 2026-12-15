# (beta) c10_npu::warning_state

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

Returns a reference to the synchronous debug state object, of type `c10_npu::WarningState&`. Calling `get_sync_debug_mode()` on this object returns the current warning level, of type `SyncDebugMode`. Valid values are `L_DISABLED` (no warning), `L_WARN` (warning), and `L_ERROR` (error).

## Definition File

torch_npu/csrc/core/npu/NPUFunctions.h

## Prototype

```cpp
c10_npu::WarningState& c10_npu::warning_state()
```
