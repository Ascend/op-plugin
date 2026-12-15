# c10d_npu::ProcessGroupHCCL::batch_isend_irecv

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->

## Function

Submits asynchronous send and receive operations as a batch. Returns a `Work` object representing the entire batch.

## Definition File

torch_npu/csrc/distributed/ProcessGroupHCCL.hpp

## Prototype

```cpp
c10::intrusive_ptr<c10d::Work> batch_isend_irecv(std::vector<std::string>& op_type, std::vector<at::Tensor>& tensors, std::vector<int64_t> remote_rank_list)
```

## Parameters

- **`op_type`** (`std::vector<std::string>&`): Required. Operation sequence. Each element in the vector is either `isend` or `irecv`, specifying the communication operation type for the corresponding tensor.
- **`tensors`** (`std::vector<at::Tensor>&`): Required. Tensors to send or receive. The number of tensors must match the number of operations in `op_type`.
- **`remote_rank_list`** (`std::vector<int64_t>`): Required. Rank of the peer in the current process group for each operation. The value range is `[0, process group size)`, and the number of elements must match that of `op_type`.

## Return Values

`c10::intrusive_ptr<c10d::Work>`

Represents all `isend` and `irecv` tasks. Since they are asynchronous operations, work is returned. Before reading the tensor, execute `work->wait()` to ensure that `batch_isend_irecv` is complete.

## Constraints

None
