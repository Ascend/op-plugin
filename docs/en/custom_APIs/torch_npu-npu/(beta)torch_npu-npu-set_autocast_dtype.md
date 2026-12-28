# (beta) torch_npu.npu.set_autocast_dtype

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

Sets the data types supported by the device in the AMP scenario.

## Prototype

```python
torch_npu.npu.set_autocast_dtype(dtype)
```

## Parameters

**`dtype`** (`torch.dtype`): Required. Specifies the target data type for AMP, such as `torch.float16`. You can call `torch.npu.get_amp_supported_dtype()` to query the AMP data types supported by the current device.

## Example

```python
import torch
import torch_npu
# Set the target data type of NPU autocast to float16.
torch_npu.npu.set_autocast_dtype(torch.float16)
```
