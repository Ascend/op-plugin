# (beta) torch_npu.npu.is_autocast_enabled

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
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

Checks whether autocast is available.

## Prototype

```python
torch_npu.npu.is_autocast_enabled()
```

## Return Values

`bool`. True indicates that NPU automatic mixed precision is enabled. False indicates that it is not.

## Example

```python
import torch
import torch_npu
# Check whether NPU autocast is currently enabled.
enabled = torch_npu.npu.is_autocast_enabled()
print(enabled)
```
