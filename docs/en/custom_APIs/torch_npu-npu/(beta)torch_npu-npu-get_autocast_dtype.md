# (beta) torch_npu.npu.get_autocast_dtype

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

Returns the target data type currently used by NPU automatic mixed precision (`AMP`). The default is `torch.float16`. You can change it by calling `torch_npu.npu.set_autocast_dtype`.

## Prototype

```python
torch_npu.npu.get_autocast_dtype()
```

## Return Values

`torch.dtype`: The target data type for the current AMP, the default value is `torch.float16`.

## Example

```python
import torch
import torch_npu

# Read the data type currently used by NPU autocast for computation.
current_dtype = torch_npu.npu.get_autocast_dtype()
print(current_dtype)

```
