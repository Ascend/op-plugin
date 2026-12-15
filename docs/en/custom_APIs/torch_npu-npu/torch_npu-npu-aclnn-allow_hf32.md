# torch_npu.npu.aclnn.allow_hf32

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

Sets or query whether the Conv class operator supports hf32.

## Prototype

```python
torch_npu.npu.aclnn.allow_hf32:bool
```

## Parameters

`bool`: Enables or disables support for the hf32 attribute. Valid values are `True` and `False`. The default value is `True`.

## Return Values

A boolean indicator indicating whether `allow_hf32` is enabled. The default value is `True`.

## Example

```python
>>> import torch
>>> import torch_npu
>>> res = torch_npu.npu.aclnn.allow_hf32
>>> print(res)
True
>>> torch_npu.npu.aclnn.allow_hf32 = False
>>> res = torch_npu.npu.aclnn.allow_hf32
>>> print(res)
False
>>> torch_npu.npu.aclnn.allow_hf32 = True
>>> res = torch_npu.npu.aclnn.allow_hf32
>>> print(res)
True
```
