# (beta) torch_npu.npu.check_uce_in_memory

> [!NOTICE]  
> This API is a reserved API and is not supported at present.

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

Provides an API for detecting the type of faulty memory address, for MindCluster to make decisions on fault recovery strategies. Its function is to determine the type of faulty memory address when an on-chip memory fault occurs in a UCE.

> [!CAUTION]  
> The functionality of this API relies on PyTorch's memory management mechanism. It can only be used when PYTORCH_NO_NPU_MEMORY_CACHING is not configured, that is, when the memory reuse mechanism is enabled. If `export PYTORCH_NO_NPU_MEMORY_CACHING=1`, which disables the memory reuse mechanism, this API cannot be used.

## Prototype

```python
torch_npu.npu.check_uce_in_memory(device_id:int)
```

## Parameters

**`device_id`** (`int`): Required. Specifies the logical NPU device number to query. The value range is `[0, torch.npu.device_count() - 1]`. For example, `0` indicates logical device 0.

## Return Values

- 0: No UCE fault address.
- 1: The UCE fault address is a memory address not used by TorchNPU.
- 2: The UCE fault address is the temporary memory address used by TorchNPU.
- 3: The UCE fault address is the resident memory address used by TorchNPU.

## Constraints

The passed `device_id` must be valid.

## Example

 ```python
 import torch,torch_npu
 torch.npu.set_device(0)
 # Query the UCE memory address ownership of device 0. Returning 0 indicates no UCE fault address.
 torch_npu.npu.check_uce_in_memory(0)
 ```
