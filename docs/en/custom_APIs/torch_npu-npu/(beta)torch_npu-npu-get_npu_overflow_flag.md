# (beta) torch\_npu.npu.get\_npu\_overflow\_flag

## Supported Products

<!-- npu="910" id1 -->
- <term>Atlas training products</term>: Supported
<!-- end id1 -->

## Function

Checks whether there is numerical overflow during the NPU computation process.

## Prototype

```python
torch_npu.npu.get_npu_overflow_flag()
```

## Return Values

A `bool` value. `True` indicates that the current NPU overflow status has been set, while `False` indicates that it has not been set.

## Example

```python
import torch
import torch_npu
# Starting from the largest finite value of torch.float16, the next addition will exceed the representable range of this type.
a = torch.full((1,), torch.finfo(torch.float16).max, dtype=torch.float16, device="npu")
a = a + a
ret = torch_npu.npu.get_npu_overflow_flag()
print(ret)  # Reads the floating-point overflow flag after addition.
```
