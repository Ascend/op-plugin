# torch_npu.optim APIs

This document summarizes the 10 fused optimizer APIs provided by torch_npu.optim, explaining the function and compatibility of each API one by one. It is suitable for users who need to improve model training performance using tensor fusion.

**Table 1** torch_npu.optim APIs

| API Name | Description |
| --- | --- |
| [torch_npu.optim.NpuFusedOptimizerBase](torch_npu-optim-NpuFusedOptimizerBase.md) | Base class for fused optimizers, responsible for merging parameters and gradients, clearing gradients, and other common operations. |
| [torch_npu.optim.NpuFusedSGD](torch_npu-optim-NpuFusedSGD.md) | A high-performance SGD optimizer implemented through tensor fusion, with core functionality compatible with torch.optim.SGD. |
| [torch_npu.optim.NpuFusedAdadelta](torch_npu-optim-NpuFusedAdadelta.md) | High-performance Adadelta optimizer implemented through tensor fusion, with core functionality compatible with torch.optim.Adadelta. |
| [torch_npu.optim.NpuFusedLamb](torch_npu-optim-NpuFusedLamb.md) | High-performance Lamb optimizer implemented through tensor fusion. Lamb (Layer-wise Adaptive Moments optimizer for Batch training) is an extended version of Adam (Adaptive Moment Estimation optimizer). |
| [torch_npu.optim.NpuFusedAdam](torch_npu-optim-NpuFusedAdam.md) | A high-performance Adam optimizer implemented through tensor fusion, with core functionality compatible with torch.optim.Adam. |
| [torch_npu.optim.NpuFusedAdamW](torch_npu-optim-NpuFusedAdamW.md) | A high-performance AdamW (Adam with decoupled Weight decay) optimizer implemented through tensor fusion, which is an improved version of Adam (Adaptive Moment Estimation) optimizer. |
| [torch_npu.optim.NpuFusedAdamP](torch_npu-optim-NpuFusedAdamP.md) | High-performance AdamP optimizer implemented through tensor fusion. |
| [torch_npu.optim.NpuFusedBertAdam](torch_npu-optim-NpuFusedBertAdam.md) | A high-performance BertAdam optimizer implemented through tensor fusion. |
| [torch_npu.optim.NpuFusedRMSprop](torch_npu-optim-NpuFusedRMSprop.md) | High-performance RMSprop optimizer implemented through tensor fusion, with core functionality compatible with torch.optim.RMSprop. |
| [torch_npu.optim.NpuFusedRMSpropTF](torch_npu-optim-NpuFusedRMSpropTF.md) | A high-performance RMSpropTF optimizer implemented through tensor fusion. RMSpropTF is a variant of RMSprop provided in the timm library (pytorch-image-models). Its implementation aligns with the behavior of TensorFlow's RMSprop (hence the suffix 'TF') and differs from torch.optim.RMSprop in details such as initialization method, epsilon addition position, and momentum update order, while being compatible with the core functionality of torch.optim.RMSprop. |
