# (beta) torch_npu.npu.config.allow_internal_format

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

Controls whether to use private formats. When set to `True`, private formats are allowed. When set to `False`, applying any private format tensors is not allowed, preventing the circulation of private formats in adapter layers.

This configuration directly affects the behavior of the following APIs:

- `torch_npu.npu_format_cast`/`torch_npu.npu_format_cast_`/`at_npu::native::npu_format_cast`: When set to `False`, conversion to private formats is not supported, and the target private format will automatically downgrade to the corresponding base format, with data and shape remaining unchanged. When set to `True`, it truly converts to the private format.
- Convolutional operators (mainly affecting `torch.nn.Conv1d` and `torch.nn.Conv2d`, `torch.nn.Conv3d` is not affected): This affects the implementation path of convolutional operators. When set to `False` and JIT compilation is disabled, convolutional operators are implemented via aclnn operators. Otherwise, they are implemented via aclop operators. You are advised to set it to `False` in most cases to avoid triggering online compilation.

## Prototype

```python
torch_npu.npu.config.allow_internal_format = bool
```

## Parameters

Enter a `bool` value. Valid values are `True` and `False`. `True` allows private formats. `False` prevents applying for tensors in any private format.

<!-- npu="A3,910b" id6 -->
- Atlas A2 Training products/Atlas A3 Training products default value is `False`.
<!-- end id6 -->
<!-- npu="910,310p" id7 -->
- The default value for Atlas inference products/Atlas training products is `True`.
<!-- end id7 -->
<!-- npu="950" id8 -->
- Ascend 950DT products default value is `False`, and only `False` is supported.
<!-- end id8 -->

## Constraints

After setting, only tensors created afterward will follow this configuration; tensors that have already been created will not be affected.

## Example

```python
import torch
import torch_npu
torch_npu.npu.config.allow_internal_format = False
```
