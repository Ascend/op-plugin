# torch_npu.utils接口列表

本页列出`torch_npu.utils`提供的异步保存、Tensor融合、浮点运算量统计和线程绑核接口。

**表1** torch_npu.utils API

| API名称 | 说明 |
| --- | --- |
| [（beta）torch_npu.utils.save_async](（beta）torch_npu-utils-save_async.md) | 异步将对象保存到指定文件。 |
| [（beta）torch_npu.utils.npu_combine_tensors](（beta）torch_npu-utils-npu_combine_tensors.md) | 应用基于NPU的Tensor融合操作，将NPU上的多个Tensor融合为内存连续的一个新Tensor，访问原Tensor时实际访问新融合Tensor的对应偏移地址。 |
| [（beta）torch_npu.utils.get_part_combined_tensor](（beta）torch_npu-utils-get_part_combined_tensor.md) | 根据元素偏移和元素数量，从经过torch_npu.utils.npu_combine_tensors融合后的融合Tensor中获取局部Tensor。 |
| [（beta）torch_npu.utils.is_combined_tensor_valid](（beta）torch_npu-utils-is_combined_tensor_valid.md) | 校验Tensor列表中的Tensor是否全部属于同一个经过torch_npu.utils.npu_combine_tensors融合后的融合Tensor。 |
| [（beta）torch_npu.utils.FlopsCounter](（beta）torch_npu-utils-FlopsCounter.md) | 用于统计MM、BMM、AllgatherMM、ReduceScatterMM和FA等Cube类算子的浮点运算量（FLOPs），分别记录含重计算和不含重计算的运算次数。该类采用单例模式。 |
| [torch_npu.utils.set_thread_affinity](torch_npu-utils.set_thread_affinity.md) | 设置当前线程的绑核区间。 |
| [torch_npu.utils.reset_thread_affinity](torch_npu-utils.reset_thread_affinity.md) | 恢复当前线程的绑核区间为主线程区间。 |
| [torch_npu.utils.get_cann_version](torch_npu-utils-get_cann_version.md) | 获取当前环境CANN或相关组件的版本号。 |
