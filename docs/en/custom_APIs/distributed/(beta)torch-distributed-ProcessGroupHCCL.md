# (beta) torch.distributed.ProcessGroupHCCL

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

Creates a `ProcessGroupHCCL` object and returns it.

## Prototype

```python
torch_npu._C._distributed_c10d.ProcessGroupHCCL(store, rank, size, timeout=datetime.timedelta(seconds=1800)) -> ProcessGroupHCCL
```

## Parameters

- **`store`** (`torch.distributed.Store`): Required. Used for exchanging communication initialization information between processes, such as a `PrefixStore` object.
- **`rank`** (`int`): Required. The rank of the current process within the group, ranging from `0` to `size - 1`.
- **`size`** (`int`): Required. Total number of processes in the group, must be a positive integer.
- **`timeout`** (`datetime.timedelta`): Optional. Communication timeout, default value is `datetime.timedelta(seconds=1800)`.

## Return Values

Returns the HCCL backend object, of type `torch_npu._C._distributed_c10d.ProcessGroupHCCL`, which inherits from `torch.distributed.Backend`.
