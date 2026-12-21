# torch.distributed.distributed_c10d._world.default_pg._get_backend(torch.device("npu")).get_hccl_comm_name

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id4 -->

## 功能说明

从初始化完成的集合通信域中获取集合通信域名称。

## 函数原型

```python
torch.distributed.distributed_c10d._world.default_pg._get_backend(torch.device("npu")).get_hccl_comm_name(rankid, init_comm=True) -> str
```

此接口为PyTorch的ProcessGroup类，backend为NPU backend的方法。ProcessGroup可以为default_pg，也可以为`torch.distributed.distributed_c10d.new_group`创建的非default_pg。

> [!NOTICE]  
> 调用该接口时，需要保证当前current device被设置为正确。

## 参数说明

- **rankid** (`int`)：必选参数，集合通信对应device的rankid。传入的rankid为全局的rankid，多机之间device具有唯一的rankid。

- **init_comm** (`bool`)：可选参数，默认值为True。当值为True时，调用`get_hccl_comm_name`会在HCCL还未完成初始化的情况下完成初始化，并返回集合通信域名称。当值为False时，调用`get_hccl_comm_name`在HCCL还未完成初始化时，不会进行初始化（包括申请内存资源等操作），并返回空字符串。

> [!NOTE]  
> HCCL初始化会申请内存资源，造成内存使用量上升，默认申请内存大小为Send buffer与Recv buffer各200MB，共400MB。buffer大小受环境变量HCCL_BUFFSIZE控制。

## 返回值说明

`str`

代表string类型的集合通信域的名称。

## 约束说明

- 使用该接口前确保`init_process_group`已被调用，且初始化的backend为HCCL。
- PyTorch 2.1.0及以后版本与PyTorch 2.1.0之前的版本对该接口调用方式不同，见[调用示例](#section14459801435)。

## 调用示例<a name="section14459801435"></a>

以下示例为两个rank初始化HCCL进程组。每个rank选择对应的NPU，按PyTorch版本获取HCCL通信域名称。

```python
import torch
import torch_npu
import torch.multiprocessing as mp
import os
from torch.distributed.distributed_c10d import _get_default_group
import torch.distributed as dist
def example(rank, world_size):
    torch.npu.set_device("npu:" + str(rank))
    dist.init_process_group("hccl", rank=rank, world_size=world_size)
    try:
        default_pg = _get_default_group()
        if torch.__version__ >= torch.torch_version.TorchVersion("2.1.0"):
            hcomm_info = default_pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        else:
            hcomm_info = default_pg.get_hccl_comm_name(rank)
        print(hcomm_info)
    finally:
        dist.destroy_process_group()
def main():
    world_size = 2
    mp.spawn(example,
            args=(world_size, ),
            nprocs=world_size,
            join=True)
if __name__ == "__main__":
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ.setdefault("MASTER_PORT", "29505")
    main()
```

两个rank打印同一集合通信域的名称，例如`group_name_0`。实际名称由运行环境分配。
