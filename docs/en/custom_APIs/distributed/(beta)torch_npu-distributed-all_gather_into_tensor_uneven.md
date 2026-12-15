# (beta) torch_npu.distributed.all_gather_into_tensor_uneven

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

Collects inputs from each rank into an output tensor, supporting zero-copy and non-uniform splits. See the native API at [torch.distributed.all_gather_into_tensor](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.all_gather_into_tensor)

## Prototype

```python
torch_npu.distributed.all_gather_into_tensor_uneven(output, input, output_split_sizes =None, group=None, async_op=False) -> torch.distributed.distributed_c10d.Work
```

## Parameters

- **`output`** (`Tensor`): Output tensor, used to receive computed data.
- **input** (`Tensor`): The input tensor used to provide computational data. The size of the 0th dimension of `input` must equal the element value at the current rank position in `output_split_sizes` (when `output_split_sizes` is specified), while other dimensions have no special constraints.
- **`output_split_sizes`** (`List[int]`): The split array for the 0th dimension of the output tensor, default value is `None`. The number of elements needs to match the size of the currently called `group`. The sum of the elements needs to match the size of the 0th dimension of the output.
    - An error occurs when the sum of `output_split_sizes` elements does not match dimension 0 of `output`: `RuntimeError`: Split sizes doesn't match total dim 0 size.
    - An error occurs when the number of `output_split_sizes` elements does not match the size of `group`: `RuntimeError`: Number of tensor splits not equal to group size.
- **`group`** (`torch.distributed.distributed_c10d.ProcessGroup`): Distributed process group, default value `None`.
- **`async_op`** (`bool`): Specifies whether to enable asynchronous calls. Default value: `False`.

## Return Values

Returns a `torch.distributed.distributed_c10d.Work` handle for asynchronous calls, and `None` for synchronous calls. The `output` shape is the shape of `input` concatenated across all devices.

## Constraints

<!-- npu="950" id4 -->
- For the Ascend 950DT products, `input` and `output` support `torch.bfloat16`, `torch.float16`, `torch.float32`, `torch.int8`, `torch.int32`, `torch.bool`, `torch.float8_e8m0fnu` data types.
<!-- end id4 -->

- This API can be used only in single-server scenarios.

- The sum of the `output_split_sizes` elements equals the 0th dimension of `output`. The number of elements in `output_split_sizes` equals the size of `group`.

## Example

Create the test.py file and save it.

Two ranks provide one-dimensional tensors of lengths 2 and 3 respectively. All ranks allocate outputs using the same splitting size.

```python
import os
import torch
import torch_npu
import torch.distributed as dist

dist.init_process_group(backend="hccl")
rank = int(os.getenv('LOCAL_RANK'))
torch.npu.set_device(rank)

output_split_sizes = [2, 3]
input_tensors = [torch.tensor([1, 2], dtype=torch.int32).npu(), torch.tensor([4, 5, 6], dtype=torch.int32).npu()]
output_tensor = torch.zeros(sum(output_split_sizes), dtype=torch.int32).npu()

torch_npu.distributed.all_gather_into_tensor_uneven(
    output_tensor,
    input_tensors[rank],
    output_split_sizes=output_split_sizes,
    async_op=False
)
```

After the communication is completed, the `output_tensor` of both ranks contains `[1, 2, 4, 5, 6]`.

Run the following command:

```bash
torchrun --nproc-per-node=2 test.py
```
