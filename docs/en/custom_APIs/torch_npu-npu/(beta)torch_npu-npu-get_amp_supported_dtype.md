# (beta) torch_npu.npu.get_amp_supported_dtype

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

Obtains the data types supported by NPU automatic mixed precision (AMP). A device may support more than one data type.

## Prototype

```python
torch_npu.npu.get_amp_supported_dtype()
```

## Return Values

**List**(`torch.dtype`)

## Example

```python
import torch
import torch_npu

# Query and print the list of data types currently supported by NPU automatic mixed precision.
supported_dtypes = torch_npu.npu.get_amp_supported_dtype()
print(f"AMP data types supported by NPU: {supported_dtypes}")

```
