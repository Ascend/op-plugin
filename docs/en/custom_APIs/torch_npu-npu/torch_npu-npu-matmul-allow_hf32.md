# torch_npu.npu.matmul.allow_hf32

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

Enables support for the HF32 data type for matmul operators.

> [!NOTICE]
>
> When enabled, matrix multiplication operators that support HF32 can use HF32 computation for FP32 inputs. This may improve performance and may increase numerical error. FP16 and BF16 inputs are not affected by this switch. The default value is `False`. If numerical precision is critical, set this switch to `False`.

The `torch_npu.npu.matmul.allow_hf32` feature and its usage are similar to `torch.backends.cuda.matmul.allow_tf32`. For details on the functionality of `torch.backends.cuda.matmul.allow_tf32`, please refer to [PyTorch's allow_tf32 feature description](https://pytorch.org/docs/stable/backends.html#torch.backends.cuda.matmul.allow_tf32).

## Prototype

```python
torch_npu.npu.matmul.allow_hf32 = bool
```

## Parameters

The `allow_hf32` parameter is of type `bool`. Valid values are `True` and `False`. `True` enables HF32 support for matmul operators, and `False` disables it. The default value is `False`.

## Return Values

`bool`

## Example

```python
# Query the current state, enable and disable HF32 for matmul in order, and read the actual state after each setting.
import torch
import torch_npu
print(torch_npu.npu.matmul.allow_hf32)
torch_npu.npu.matmul.allow_hf32=True
print(torch_npu.npu.matmul.allow_hf32)
torch_npu.npu.matmul.allow_hf32=False
print(torch_npu.npu.matmul.allow_hf32)
```

The output example is as follows:

```text
False
True
False
```
