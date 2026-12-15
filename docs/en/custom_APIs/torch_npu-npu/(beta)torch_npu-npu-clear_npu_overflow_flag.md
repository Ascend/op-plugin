# (beta) torch\_npu.npu.clear\_npu\_overflow\_flag

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="310p" id2 -->
- <term>Atlas inference products</term>: Supported
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas training products</term>: Supported
<!-- end id3 -->

## Function

Clears the NPU overflow detection flag.

## Prototype

```python
torch_npu.npu.clear_npu_overflow_flag()
```

## Constraints

Only effective in saturation mode. In `INF_NAN` mode, the API only issues a warning and then returns directly without performing zeroing. You are advised to use [torch_npu.npu.utils.npu_check_overflow](./(beta)torch_npu-npu-utils-npu_check_overflow.md)

## Example

```python
import torch
import torch_npu

# Starting from the largest finite value of torch.float16, the next addition will exceed the representable range of this type.
a = torch.full((1,), torch.finfo(torch.float16).max, dtype=torch.float16, device="npu")
a = a + a
if torch_npu.npu.get_npu_overflow_flag():
    torch_npu.npu.clear_npu_overflow_flag()
```
