# torch_npu.empty_with_swapped_memory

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

Allocates a special tensor whose device is reported as NPU but whose actual memory resides on the host.

## Prototype

```python
torch_npu.empty_with_swapped_memory(size, *, dtype=None, device=None) -> Tensor
```

## Parameters

- **`size`** (`List[int]`): Required. Defines the shape of the output tensor as a sequence of integers, passed as a list or tuple.
- **`dtype`** (`torch.dtype`): Optional. Data type of the generated `Tensor`. The default value is `None`, indicating that the global default `dtype` type is used.
- **`device`** (`torch.device`): Optional. Device information of the generated `Tensor`. The default value is `None`, indicating that the current default device is used.

## Return Values

`Tensor`

Special `Tensor` generated.

## Constraints

- Graph mode is not supported by this API.

- The special `Tensor` requested by this API currently only supports the following operators.
    - `Tensor.fill_`
    - `Tensor.zero_`
    - `Tensor.mul_`
    - `torch_npu.npu_apply_adam_w`
    - `torch_npu.npu_hans_encode`
    - `torch_npu.npu_hans_decode`

- When the installed CANN version is 8.5.0 or later and the Ascend HDK version is 26.0.rc1 or later, the special tensor allocated by this API supports direct printing.
- When the installed CANN version is earlier than 8.5.0 or the Ascend HDK version is earlier than 26.0.rc1, direct printing is not supported for the special tensor allocated by this API. In this case, a warning log is printed. To view the value, convert it to a regular tensor through `mul_` before printing.

## Example

Single-operator call

```python
# Create an object identified as an NPU tensor at runtime, with the underlying memory actually located on the Host.
import torch
import torch_npu
swapped_tensor = torch_npu.empty_with_swapped_memory([2, 2], dtype=torch.float32, device=torch.device("npu:0"))
tmp_tensor = swapped_tensor.fill_(3.14)
out = torch.empty_like(swapped_tensor).fill_(1).mul_(tmp_tensor)
print(out)
```

The output example is as follows:

```text
tensor([[3.1400, 3.1400],
        [3.1400, 3.1400]], device='npu:0')
```
