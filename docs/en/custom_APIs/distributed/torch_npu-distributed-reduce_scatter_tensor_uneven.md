# (beta) torch_npu.distributed.reduce_scatter_tensor_uneven

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products/Atlas 800I A2</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->

## Function

Performs reduction across ranks and distributes the results, supporting zero-copy and unequal splits. The native API can be found at [torch.distributed.reduce_scatter_tensor](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.reduce_scatter_tensor).

## Prototype

```python
torch_npu.distributed.reduce_scatter_tensor_uneven(output, input, input_split_sizes=None, op=dist.ReduceOp.SUM, group=None, async_op=False) -> Optional[torch.distributed.distributed_c10d.Work]
```

## Parameters

- **`output`** (`Tensor`): Required. Output tensor that receives the reduced data for this rank. The size of dimension 0 must be `input_split_sizes[rank]`, and the other dimensions are the same as `input`. For equal-length splits, the size of dimension 0 is `input.size(0) // world_size`.
- **`input`** (`Tensor`): Required. Input tensor providing the source data. The shape of `input` corresponds to the concatenation of `output` tensors across all ranks.
- **`input_split_sizes`** (`List[int]`): Optional. The split sizes along dimension 0 of the input tensor. The default value `None` indicates an equal split, in which case the size of dimension 0 must be divisible by the number of processes in the `group`. When provided explicitly, the length of the array must equal the number of processes in the group, and the sum of its elements must equal `input.size(0)`.
    - If the sum of `input_split_sizes` does not match the size of dimension 0 of `input`, a `RuntimeError` is raised: "Split sizes doesn't match total dim 0 size."
    - If the number of elements in `input_split_sizes` does not match the size of `group`, a `RuntimeError` is raised: "Number of tensor splits not equal to group size."
- **`op`** (`torch._C._distributed_c10d.ReduceOp.ReduceOpType`): Optional. Reduction method. Available options include `dist.ReduceOp.SUM` (sum, default), `MIN` (minimum), `MAX` (maximum), and `AVG` (average, using a float tensor).
- **`group`** (`torch.distributed.distributed_c10d.ProcessGroup`): Optional. The process group for distributed communication. The default value is `None`.
- **`async_op`** (`bool`): Optional. Specifies whether to execute the operation asynchronously. The default value is `False`.

## Return Values

When `async_op=True`, a work handle is returned, and you can call `wait()` to wait for the communication to complete. When `async_op=False`, it waits for the communication to complete and then returns `None`. The result is written to `output`.

## Constraints

<!-- npu="950" id4 -->
- For Ascend 950DT products, `input` and `output` support `torch.bfloat16`, `torch.float16`, `torch.float32`, `torch.int8`, and `torch.int32` data types.
<!-- end id4 -->

- This API can be used only in single-server scenarios.

- The sum of `input_split_sizes` must equal the size of dimension 0 of `input`. The number of elements in `input_split_sizes` must match the size of the `group`.

## Example

Create the test.py file and save it.

Two ranks output tensors of results with lengths of 2 and 3 respectively. Each rank provides inputs of the same shape, using the default summation operation.

```python
import os
import torch
import torch_npu
import torch.distributed as dist
dist.init_process_group(backend="hccl")
rank = int(os.getenv('LOCAL_RANK'))
torch.npu.set_device(rank)
input_split_sizes = [2, 3]
input_tensor = torch.ones(sum(input_split_sizes), dtype=torch.int32).npu()
output_tensor = torch.zeros(input_split_sizes[rank], dtype=torch.int32).npu()
torch_npu.distributed.reduce_scatter_tensor_uneven(
    output_tensor,
    input_tensor,
    input_split_sizes=input_split_sizes,
    async_op=False
)
```

After the communication is completed, the output of rank 0 is `[2, 2]`, and the output of rank 1 is `[2, 2, 2]`.

Run the following command:

```bash
torchrun --nproc-per-node=2 test.py
```
