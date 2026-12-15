# (beta) torch_npu.distributed.all_to_all_vc

## Supported Products

<!-- npu="910b" id1 -->
- <term>Atlas A2 training products/Atlas 800I A2</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id3 -->

## Function

Variable-length all-to-all communication implemented based on the HCCL `HcclAlltoAllVC` API. This API is driven by a global `[world_size][world_size]` count matrix `send_count_matrix`, where `world_size` is the number of processes in the group, and `send_count_matrix[i][j]` indicates the number of elements sent from rank i to rank j. All ranks pass in the same complete matrix, and the sent and received data are arranged consecutively in the buffer according to the target/source rank.

## Prototype

```python
torch_npu.distributed.all_to_all_vc(output, input, send_count_matrix, group=None, async_op=False) -> Optional[torch.distributed.distributed_c10d.Work]
```

## Parameters

- **`output`** (`Tensor`): Required. The output tensor used to receive data, the number of elements must be equal to the sum of elements in the columns received by this rank (the sum of the entire column in `send_count_matrix` with the current rank as the column index).
- **`input`** (`Tensor`): Required. Input tensor used to send data. The number of elements must be equal to the sum of the send row of the current rank (the row corresponding to the current rank in `send_count_matrix`). The sent data is arranged contiguously in `input` by destination rank.
- **`send_count_matrix`** (`List[List[int]]`): Required. A global `[world_size][world_size]` square matrix. `send_count_matrix[i][j]` indicates the number of elements sent from rank i to rank j. All ranks must provide the same complete matrix.
    - An error occurs when the number of rows does not equal the number of processes in the group: `ValueError: send_count_matrix must have {world_size} rows (group size), got {actual number of rows}`.
    - An error occurs when it is not a square matrix (a row length does not equal the number of processes in the group): `ValueError: send_count_matrix must be a square [{world_size}][{world_size}] matrix`.
    - An error occurs when negative elements are present: `RuntimeError: sendCountMatrix[i][j]=<value> is negative; counts must be non-negative`.
    - If the sum of the send row of the current rank is inconsistent with the number of elements in `input`: `RuntimeError: input numel (...) must equal send row sum (...)`.
    - If the sum of the receive column of the current rank is inconsistent with the number of elements in `output`: `RuntimeError: output numel (...) must equal recv col sum (...)`.
- **`group`** (`torch.distributed.distributed_c10d.ProcessGroup`): Optional. Distributed process group. The default value is `None`, which indicates the default process group (the global process group containing all processes).
- **`async_op`** (`bool`): Optional. Specifies whether to call asynchronously. Default value: `False`. A value of True indicates an asynchronous call, the API returns immediately, communication occurs in the background, and the caller can use the returned work handle to call `wait()` to wait for communication to complete; a value of False indicates a synchronous call, the API blocks until communication is complete and then returns.

## Return Values

When `async_op=True`, it returns a handle for the ongoing computation, and the actual computation result is written to `output`. When `async_op=False`, it blocks until the communication is complete and then returns None.

## Constraints

- `input` and `output` must be contiguous tensors on the NPU and must have the same dtype.

- In-place operations are not supported: `input` and `output` cannot point to the same memory address (HCCL requires that the addresses configured for recvBuf and sendBuf be different).

- `send_count_matrix` is a `[world_size][world_size]` square matrix with non-negative elements. The sum of the row sent by this rank equals the number of elements in `input`, and the sum of the received column equals the number of elements in `output`.

## Example

Create the `test.py` file and save it.

Two ranks use the same count matrix. Each rank concatenates and sends data in the order of the target ranks and allocates the receive buffer according to its own column in the count matrix.

```python
import os
import torch
import torch_npu
import torch.distributed as dist
dist.init_process_group(backend="hccl")
rank = int(os.getenv('LOCAL_RANK'))
torch.npu.set_device(rank)
send_count_matrix = [[1, 3], [2, 1]]
send_vals = []
for j in range(2):
    send_vals += [rank * 10 + j] * send_count_matrix[rank][j]
recv_total = sum(send_count_matrix[i][rank] for i in range(2))
input_tensor = torch.tensor(send_vals, dtype=torch.float32).npu()
output_tensor = torch.zeros(recv_total, dtype=torch.float32).npu()
torch_npu.distributed.all_to_all_vc(
    output_tensor,
    input_tensor,
    send_count_matrix,
    async_op=False
)
```

After the communication is completed, the output of rank 0 is `[0, 10, 10]`, and the output of rank 1 is `[1, 1, 1, 11]`.

Run the following command:

```bash
torchrun --nproc-per-node=2 test.py
```
