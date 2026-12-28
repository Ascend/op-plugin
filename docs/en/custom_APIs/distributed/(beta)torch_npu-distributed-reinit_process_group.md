# (beta) torch_npu.distributed.reinit_process_group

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

Rebuilds the `ProcessGroup` collective communication domain.

## Prototype

```python
torch_npu.distributed.reinit_process_group(group: Optional[ProcessGroup] = None, rebuild_link: bool = True) -> Optional[ProcessGroup]
```

## Parameters

- **`group`** (`Optional[ProcessGroup]`): Optional. Specifies the initialized process group. The default value `None` indicates using the default process group.
- **`rebuild_link`** (`bool`): Optional. Default value is `True`, destroys the old communication connections of the specified HCCL process groups for rebuilding. When set to `False`, it restores the communication connections of the HCCL process groups already registered on the current device.

## Return Values

Returns the specified process group when `rebuild_link=True`, and returns `None` when `rebuild_link=False`.

## Constraints

You must call `torch.distributed.init_process_group` to initialize the ProcessGroup communication domain before calling this API.

## Example

```python
# Each process first initializes an HCCL group, then recreates the communication group. It then performs a sum on an all-ones tensor on each rank.
import os
import torch
import torch.distributed as dist
import multiprocessing as mp
import torch_npu
def _do_allreduce(rank, world_size):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29688'
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl',
                            world_size=world_size,
                            rank=rank)
    # Rebuild group
    torch_npu.distributed.reinit_process_group()
    a = torch.ones(2,2,device=f"npu:{rank}")
    dist.all_reduce(a)
def _multiprocess(world_size,f):
    ctx = mp.get_context('spawn')
    ps = []
    for i in range(world_size):
        p = ctx.Process(target=f, args=(i,world_size))
        p.start()
        ps.append(p)
    for p in ps:
        p.join()
if __name__ == '__main__':
    _multiprocess(4, _do_allreduce)
```
