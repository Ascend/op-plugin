# Distributed接口列表

本文档列出适配后的分布式接口及其说明，涵盖HCCL通信后端可用性判断、集合通信域名称获取、ProcessGroupHCCL创建与集合通信域重建，以及非等长切分、变长all-to-all等集合通信接口，适用于使用PyTorch分布式并行计算的开发人员。

**表1** Distributed API

| API名称 | 说明 |
| --- | --- |
| [（beta）torch.distributed.is_hccl_available](（beta）torch-distributed-is_hccl_available.md) | 判断HCCL通信后端是否可用，用法可参考[torch.distributed.is_nccl_available](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.is_nccl_available)。 |
| [torch.distributed.distributed_c10d._world.default_pg._get_backend(torch.device("npu")).get_hccl_comm_name](torch-distributed-distributed_c10d.md) | 从初始化完成的集合通信域中获取集合通信域名称。 |
| [（beta）torch.distributed.ProcessGroupHCCL](（beta）torch-distributed-ProcessGroupHCCL.md) | 创建一个ProcessGroupHCCL对象并返回。 |
| [（beta）torch_npu.distributed.reinit_process_group](（beta）torch_npu-distributed-reinit_process_group.md) | 重新构建ProcessGroup集合通信域。 |
| [（beta）torch_npu.distributed.reduce_scatter_tensor_uneven](torch_npu-distributed-reduce_scatter_tensor_uneven.md) | 在各rank间执行规约并分发结果，支持零拷贝和非等长切分。原生接口见[torch.distributed.reduce_scatter_tensor](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.reduce_scatter_tensor)。 |
| [（beta）torch_npu.distributed.all_gather_into_tensor_uneven](（beta）torch_npu-distributed-all_gather_into_tensor_uneven.md) | 将各rank的输入收集到输出张量，支持零拷贝和非等长切分。原生接口见 [torch.distributed.all_gather_into_tensor](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.all_gather_into_tensor)。 |
| [（beta）torch_npu.distributed.all_to_all_vc](torch_npu-distributed-all_to_all_vc.md) | 基于HCCL HcclAlltoAllVC接口实现的变长all-to-all通信。 |
| [（beta）torch_npu.distributed.functional_all_reduce](torch_npu-distributed-functional_all_reduce.md) | 在指定通信组内，对各rank输入Tensor的对应元素执行规约，并在每个rank返回规约结果。 |
