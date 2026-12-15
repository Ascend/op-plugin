# Distributed APIs

This document lists the adapted distributed APIs and their descriptions, covering the availability check of the HCCL communication backend, the acquisition of collective communication domain names, the creation of ProcessGroupHCCL and the reconstruction of collective communication domains, as well as collective communication APIs such as unequal splitting and variable-length all-to-all, suitable for developers using PyTorch distributed parallel computing.

**Table 1** Distributed APIs

| API Name | Description |
| --- | --- |
| [(beta) torch.distributed.is_hccl_available]((beta)torch-distributed-is_hccl_available.md) | Determines whether the HCCL communication backend is available. Usage can refer to [torch.distributed.is_nccl_available](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.is_nccl_available). |
| [torch.distributed.distributed_c10d._world.default_pg._get_backend(torch.device("npu")).get_hccl_comm_name](torch-distributed-distributed_c10d.md) | Get the collective communication domain name from the initialized collective communication domain. |
| [(beta) torch.distributed.ProcessGroupHCCL]((beta)torch-distributed-ProcessGroupHCCL.md) | Creates a ProcessGroupHCCL object and returns it. |
| [(beta) torch_npu.distributed.reinit_process_group]((beta)torch_npu-distributed-reinit_process_group.md) | Rebuilds the ProcessGroup collective communication domain. |
| [(beta) torch_npu.distributed.reduce_scatter_tensor_uneven](torch_npu-distributed-reduce_scatter_tensor_uneven.md) | Perform reduction and distribute results among ranks, supporting zero-copy and uneven splitting. The native API can be found at [torch.distributed.reduce_scatter_tensor](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.reduce_scatter_tensor). |
| [(beta) torch_npu.distributed.all_gather_into_tensor_uneven]((beta)torch_npu-distributed-all_gather_into_tensor_uneven.md) | Gathers inputs from each rank into an output tensor, supporting zero-copy and uneven splitting. The native API can be found at [torch.distributed.all_gather_into_tensor](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.all_gather_into_tensor). |
| [(beta) torch_npu.distributed.all_to_all_vc](torch_npu-distributed-all_to_all_vc.md) | Variable-length all-to-all communication implemented based on the HCCL HcclAlltoAllVC API. |
| [(beta) torch_npu.distributed.functional_all_reduce](torch_npu-distributed-functional_all_reduce.md) | Performs a reduction on the corresponding elements of each rank's input tensor within the specified communication group, and returns the reduction result on each rank. |
