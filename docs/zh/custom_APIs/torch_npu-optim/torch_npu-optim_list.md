# torch_npu.optim接口列表

本文档汇总torch_npu.optim提供的10个融合优化器接口，逐一说明各接口的功能与兼容性，适用于需要以张量融合方式提升模型训练性能的用户查阅。

**表1** torch_npu.optim API

| API名称 | 说明 |
| --- | --- |
| [torch_npu.optim.NpuFusedOptimizerBase](torch_npu-optim-NpuFusedOptimizerBase.md) | 融合优化器的基类，负责参数和梯度的合并、梯度清零等公共操作。 |
| [torch_npu.optim.NpuFusedSGD](torch_npu-optim-NpuFusedSGD.md) | 通过张量融合实现的高性能SGD优化器，核心功能和torch.optim.SGD兼容。 |
| [torch_npu.optim.NpuFusedAdadelta](torch_npu-optim-NpuFusedAdadelta.md) | 通过张量融合实现的高性能Adadelta优化器，核心功能和torch.optim.Adadelta兼容。 |
| [torch_npu.optim.NpuFusedLamb](torch_npu-optim-NpuFusedLamb.md) | 通过张量融合实现的高性能Lamb优化器，Lamb（Layer-wise Adaptive Moments optimizer for Batch training，逐层自适应矩优化器）是Adam（Adaptive Moment Estimation，自适应矩估计优化器）的扩展版本。 |
| [torch_npu.optim.NpuFusedAdam](torch_npu-optim-NpuFusedAdam.md) | 通过张量融合实现的高性能Adam优化器，核心功能和torch.optim.Adam兼容。 |
| [torch_npu.optim.NpuFusedAdamW](torch_npu-optim-NpuFusedAdamW.md) | 通过张量融合实现的高性能AdamW（Adam with decoupled Weight decay，解耦权重衰减的Adam）优化器，是Adam（Adaptive Moment Estimation，自适应矩估计优化器）的改进版本。 |
| [torch_npu.optim.NpuFusedAdamP](torch_npu-optim-NpuFusedAdamP.md) | 通过张量融合实现的高性能AdamP优化器。 |
| [torch_npu.optim.NpuFusedBertAdam](torch_npu-optim-NpuFusedBertAdam.md) | 通过张量融合实现的高性能BertAdam优化器。 |
| [torch_npu.optim.NpuFusedRMSprop](torch_npu-optim-NpuFusedRMSprop.md) | 通过张量融合实现的高性能RMSprop优化器，核心功能和torch.optim.RMSprop兼容。 |
| [torch_npu.optim.NpuFusedRMSpropTF](torch_npu-optim-NpuFusedRMSpropTF.md) | 通过张量融合实现的高性能RMSpropTF优化器，RMSpropTF是timm库（pytorch-image-models）中提供的RMSprop变体，其实现对齐TensorFlow版RMSprop的行为（故后缀为“TF”），与torch.optim.RMSprop在初始化方式、epsilon加入位置、动量更新顺序等细节上存在差异，核心功能和torch.optim.RMSprop兼容。 |
