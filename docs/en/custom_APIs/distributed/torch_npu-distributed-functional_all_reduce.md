# (beta) torch_npu.distributed.functional_all_reduce

> [!NOTICE]  
> This API is new in this version. For specific dependency requirements, see [API Change Description](https://gitcode.com/Ascend/pytorch/blob/v2.15.0-26.3.0/docs/en/release_notes.md#api-change-description) in the Release Notes.

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->

## Function

Performs reduction on the corresponding elements of the input tensors from each rank within the specified communication group, and returns the reduction result on each rank.

- Automatically allocate output tensors, using separate send and receive buffers for underlying communication.
- Oriented towards CCU_MS forward communication scenarios. The communication operator is deployed on the Collective Communication Unit (CCU) and uses the Memory Slice (MS) mode, transferring communication data via on-chip buffers.
- Supports Eager mode and NPUGraph_EX compilation mode.
- The returned results support automatic waiting, and only `sum` supports automatic differentiation.

## Prototype

```python
torch_npu.distributed.functional_all_reduce(
    self,
    reduceOp,
    group,
    tag="",
    *,
    premul_factor=None,
) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Required. A dense input tensor on the NPU. The inputs at each rank must satisfy the shape and dtype consistency requirements for the same AllReduce operation. Supported dtypes are listed in the constraint specifications.
- **`reduceOp`** (`str`): Required. Type of reduction, case-insensitive.
    - `"sum"`: Sum the corresponding elements.
    - `"avg"`: Calculate the average of the corresponding elements. Integer results are truncated toward zero.
    - `"min"`: Takes the minimum value of the corresponding elements.
    - `"max"`: Take the maximum value of the corresponding elements.
    - `"premul_sum"`: The input of this rank is first multiplied by `premul_factor`, and then the premultiplied results of each rank are summed.
    - Throw a `TypeError` when a ReduceOp object is passed in.
- **group**: Required. Specifies the already created HCCL communication group. Supports ProcessGroup, communication group name, one-dimensional DeviceMesh, and the form of specifying Mesh dimensions via `(DeviceMesh, int)`. When using the default process group, explicitly pass `torch.distributed.group.WORLD`. Passing `None` will raise a `ValueError`.
- **`tag`** (`str`): Optional. Default value is '""". In compatible rank list call forms, used together with rank lists to find communication groups. This call form has been deprecated in the companion PyTorch. When passing ProcessGroup, communication group names, or DeviceMesh, use their associated existing communication groups.
- **premul_factor** (`int`, `float`): Optional keyword argument, default value is `None`, representing the premultiplication factor of `"premul_sum"`.
    - The parameter `"premul_sum"` must be provided. If it is missing, a `RuntimeError` will be thrown.
    - The parameters `'sum'`, `'avg'`, `'min'`, `'max'` should be omitted; providing a numeric multiplier will raise a `RuntimeError`.
    - When a bool, tensor, or other type is passed in, a `TypeError` is thrown.

## Return Values

`Tensor`

Returns the reduced result, whose shape, dtype, and device are consistent with `self`, and the output storage is independently allocated.

> [!NOTE]
>
> Communication is performed asynchronously, and the communication may not be completed when the function returns. When the returned tensor is used for subsequent computation, the functional communication mechanism will establish the necessary wait dependencies.

## Constraints

**Data Types and Supported Protocol Operations**

| Input Dtype | Supported Forward Reduction Operations |
| --- | --- |
| `torch.float16`, `torch.float32`, `torch.bfloat16` | `"sum"`, `"avg"`, `"min"`, `"max"`, `"premul_sum"` |
| `torch.int16`, `torch.int32`, `torch.uint8`, `torch.bool` | `"sum"`, `"avg"`, `"min"`, `"max"` |
| `torch.complex64` | `"sum"`, `"avg"` |

- `bool` and `uint8` are represented using INT32 for communication, `complex64` uses an FP32 real-value view, and the original type is restored upon return.
- When the plural input is an unresolved conjugate view, `resolve_conj()` must be called first.
- Only `sum` supports backward computation. Other reductions will throw a `RuntimeError` when a backward request is made. The backward of `sum` aggregates gradients through the standard functional communication path.

**Communication Configuration**

- Use the HCCL communication group, and set `HCCL_OP_EXPANSION_MODE=CCU_MS` before initializing the communicator.
- The `hccl_op_expansion_mode` configuration of the process group must remain at the default value, and `HCCL_DETERMINISTIC=strict` will be rejected.
- The operating environment must meet the hardware, topology, and resource requirements of CCU_MS. HCCL may choose a fallback path based on the actual operating conditions.
- The communication group must provide an unpackaged HCCL backend. ProcessGroupWrapper created with `TORCH_DISTRIBUTED_DEBUG=DETAIL` will be rejected.
- Empty tensors and single-rank calls still follow device and configuration checks, and these scenarios may not generate actual communication tasks.

**Input Usage Responsibility**

Ordinary protocols use inputs that meet communication requirements as the data to be sent. Necessary formatting, continuity, and dtype conversion may allocate temporary storage, and `"premul_sum"` will separately allocate the premultiplied result.

The caller must ensure that the input and its aliases remain valid and stable until the communication is completed. When it is necessary to isolate the original data or modify the original input in advance, pass `self.clone()` at the call site. When NPU OpHook is enabled, the callback may access the caller's storage, and the callback should remain read-only, or the input should be pre-copied by the caller.

## Example

In the Ascend 950DT standalone 8-rank environment, create the following file test.py and save it.

```python
import os

import torch
import torch.distributed as dist
import torch_npu
from torch_npu.distributed import functional_all_reduce


def reduce_sum(value):
    return functional_all_reduce(
        value.clone(), "sum", dist.group.WORLD
    )


local_rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(local_rank)
dist.init_process_group(backend="hccl")

try:
    rank = dist.get_rank()
    x = torch.full(
        (4,),
        float(rank + 1),
        device=f"npu:{local_rank}",
        requires_grad=True,
    )

    y = reduce_sum(x)
    y.sum().backward()
    print(rank, "sum:", y.detach().cpu())
    print(rank, "gradient:", x.grad.cpu())

    z = functional_all_reduce(
        x.detach().clone(),
        "premul_sum",
        dist.group.WORLD,
        premul_factor=0.5,
    )
    print(rank, "premul_sum:", z.cpu())

    compiled = torch.compile(
        reduce_sum, backend="npugraph_ex", fullgraph=True
    )
    print(rank, "compiled sum:", compiled(x.detach()).cpu())
finally:
    dist.destroy_process_group()
```

Run the following command:

```bash
HCCL_OP_EXPANSION_MODE=CCU_MS TORCH_DISTRIBUTED_DEBUG=OFF \
torchrun --standalone --nproc-per-node=8 test.py
```

Under 8 rank conditions, the `"sum"` of each rank and the compiled `"sum"` output elements should be `36`, the `"premul_sum"` output elements should be `18`, and the input gradient elements should be `8`. This example demonstrates the usage of the API, and the running results are subject to actual device execution.
