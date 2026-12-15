# torch_npu.utils APIs

This page lists the asynchronous saving, tensor fusion, floating-point operation statistics, and thread CPU affinity APIs provided by `torch_npu.utils`.

**Table 1** torch_npu.utils APIs

| API Name | Description |
| --- | --- |
| [(beta) torch_npu.utils.save_async]((beta)torch_npu-utils-save_async.md) | Asynchronously saves an object to a specified file. |
| [(beta) torch_npu.utils.npu_combine_tensors]((beta)torch_npu-utils-npu_combine_tensors.md) | Applies NPU-based tensor fusion operations, combining multiple tensors on the NPU into a new memory-contiguous tensor, where accessing the original tensors actually accesses the corresponding offset addresses of the new fused tensor. |
| [(beta) torch_npu.utils.get_part_combined_tensor]((beta)torch_npu-utils-get_part_combined_tensor.md) | Obtain a local tensor from a fused tensor combined by torch_npu.utils.npu_combine_tensors based on element offset and number of elements. |
| [(beta) torch_npu.utils.is_combined_tensor_valid]((beta)torch_npu-utils-is_combined_tensor_valid.md) | Verify whether all tensors in a list belong to the same combined tensor after being merged by torch_npu.utils.npu_combine_tensors. |
| [(beta) torch_npu.utils.FlopsCounter]((beta)torch_npu-utils-FlopsCounter.md) | Counts floating-point operations (FLOPs) for common Cube operators such as MM, BMM, AllgatherMM, ReduceScatterMM, and FA, recording the operation counts with and without recomputation separately. This class uses the singleton pattern. |
| [torch_npu.utils.set_thread_affinity](torch_npu-utils.set_thread_affinity.md) | Set the CPU pinning range of the current thread. |
| [torch_npu.utils.reset_thread_affinity](torch_npu-utils.reset_thread_affinity.md) | Restore the current thread's CPU binding range to the main thread range. |
| [torch_npu.utils.get_cann_version](torch_npu-utils-get_cann_version.md) | Get the version number of CANN or related components in the current environment. |
