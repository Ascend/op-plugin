# torch_npu.npu.conv.allow_hf32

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

Enables the capability to support the HF32 data type for convolution operators.

> [!NOTICE]
>
> When enabled, convolution operators that support HF32 can use HF32 computation for FP32 inputs. This may improve performance and may increase numerical error. FP16 and BF16 inputs are not affected by this switch. The default value is `True`. If numerical precision is critical, set this switch to `False`.

The functionality and calling method of `torch_npu.npu.conv.allow_hf32` are similar to those of `torch.backends.cudnn.allow_tf32`. For details about `torch.backends.cudnn.allow_tf32`, see [https://pytorch.org/docs/stable/backends.html\#torch.backends.cudnn.allow_tf32](https://pytorch.org/docs/stable/backends.html#torch.backends.cudnn.allow_tf32).

## Prototype

```python
torch_npu.npu.conv.allow_hf32: bool
```

## Parameters

Boolean configuration attribute with no return value. Assign a value directly to modify it. The default value is `True`.

## Example

```python
import torch
import torch_npu
print(torch_npu.npu.conv.allow_hf32)
# Disable hf32 for convolution operators.
torch_npu.npu.conv.allow_hf32=False
print(torch_npu.npu.conv.allow_hf32)
torch_npu.npu.conv.allow_hf32=True
print(torch_npu.npu.conv.allow_hf32)
```

The output example is as follows:

```text
True
False
True
```
