# torch_npu.contrib接口列表

本文档汇总torch_npu.contrib提供的高频亲和接口列表，覆盖融合注意力、IoU系列计算、量化模块与bbox编码等场景，可直接替换模型中对应的原生写法，无需自行实现接口或引入第三方库，适用于在NPU上进行模型适配的开发者。

**表1** torch_npu.contrib API

| API名称 | 原生函数/参考链接 | 说明 |
| --- | --- | --- |
| [（beta）torch_npu.contrib.npu_fused_attention](（beta）torch_npu-contrib-npu_fused_attention.md) | - | BERT自注意力的融合实现。 |
| [（beta）torch_npu.contrib.Prefetcher](（beta）torch_npu-contrib-Prefetcher.md) | - | NPU设备上的数据预取器，主要用于优化数据加载流程，提升训练效率。 |
| [（beta）torch_npu.contrib.BiLSTM](（beta）torch_npu-contrib-BiLSTM.md) | - | 将NPU兼容的双向LSTM操作应用于输入序列。 |
| [（beta）torch_npu.contrib.NpuFairseqDropout](（beta）torch_npu-contrib-NpuFairseqDropout.md) | - | 在NPU设备上使用FairseqDropout。 |
| [（beta）torch_npu.contrib.npu_giou](（beta）torch_npu-contrib-npu_giou.md) | - | 提供NPU版本的GIoU计算接口。 |
| [（beta）torch_npu.contrib.npu_ptiou](（beta）torch_npu-contrib-npu_ptiou.md) | - | 提供NPU版本的PTIoU计算操作。 |
| [（beta）torch_npu.contrib.npu_iou](（beta）torch_npu-contrib-npu_iou.md) | - | 计算两组检测框之间的交并比。 |
| [（beta）torch_npu.contrib.function.fuse_add_softmax_dropout](（beta）torch_npu-contrib-function-fuse_add_softmax_dropout.md) | [self.dropout()/nn.functional.softmax()/torch.add](https://gitee.com/link?target=https://github.com/huggingface/transformers/blob/7999ec125fc31428ed6879bf01bb013483daf704/src/transformers/models/bert/modeling_bert.py#L346) | 先将原始注意力分数乘以1 / sqrt(attn_head_size)，再与掩码相加，沿最后一维计算softmax并应用dropout。 |
| [（beta）torch_npu.contrib.function.npu_diou](（beta）torch_npu-contrib-function-npu_diou.md) | [def bboxes_diou()](https://gitee.com/link?target=https://arxiv.org/abs/1902.09630) | 该接口用于实现基于NPU的DIoU（距离交并比）计算。 |
| [（beta）torch_npu.contrib.function.npu_ciou](（beta）torch_npu-contrib-function-npu_ciou.md) | [def bboxes_ciou()](https://gitee.com/link?target=https://arxiv.org/abs/1902.09630) | 基于NPU的CIoU操作，计算预测边界框与真实边界框之间的CIoU（Complete Intersection over Union）分数。 |
| [（beta）torch_npu.contrib.module.NpuCachedDropout](（beta）torch_npu-contrib-module-NpuCachedDropout.md) | [class FairseqDropout()](https://gitee.com/link?target=https://github.com/facebookresearch/fairseq/blob/e0884db9a7ce83670e21af39bf785b616ce5e3e3/fairseq/modules/fairseq_dropout.py#L16) | 在NPU设备上使用FairseqDropout。 |
| [（beta）torch_npu.contrib.module.MultiheadAttention](（beta）torch_npu-contrib-module-MultiheadAttention.md) | [class MultiheadAttention()](https://gitee.com/link?target=https://github.com/facebookresearch/fairseq/blob/e0884db9a7ce83670e21af39bf785b616ce5e3e3/fairseq/modules/multihead_attention.py#L64) | Multi-head attention（多头注意力），将输入映射到多个注意力子空间并行计算注意力后拼接输出，本接口为torch_npu.contrib提供的多头注意力模块适配版本。 |
| [（beta）torch_npu.contrib.function.npu_single_level_responsible_flags](（beta）torch_npu-contrib-function-npu_single_level_responsible_flags.md) | [def single_level_responsible_flags()](https://github.com/open-mmlab/mmdetection/blob/master/mmdet/core/anchor/anchor_generator.py#L831) | 使用NPU算子在单个特征图中生成锚点的responsible flags（有效标志）。 |
| [（beta）torch_npu.contrib.function.npu_bbox_coder_encode_xyxy2xywh](（beta）torch_npu-contrib-function-npu_bbox_coder_encode_xyxy2xywh.md) | [bbox2delta](https://github.com/open-mmlab/mmdetection/blob/v2.28.2/mmdet/core/bbox/coder/delta_xywh_bbox_coder.py#L118) | 计算从候选框到真值框的中心位置和宽高偏移，并按means和stds归一化。 |
| [（beta）torch_npu.contrib.function.npu_fast_condition_index_put](（beta）torch_npu-contrib-function-npu_fast_condition_index_put.md) | 无原函数，主要功能语句：input1[condition] = value，请查看测试用例。 | 使用NPU亲和写法替换bool型index_put函数中的原生写法。 |
| [（beta）torch_npu.contrib.function.matmul_transpose](（beta）torch_npu-contrib-function-matmul_transpose.md) | [torch.matmul()](https://gitee.com/link?target=https://github.com/huggingface/transformers/blob/d6eeb871706db0d64ab9ffd79f9545d95286b536/src/transformers/models/bert/modeling_bert.py#L331) | 使用NPU自定义算子替换原生写法，以提高性能。 |
| [（beta）torch_npu.contrib.function.npu_multiclass_nms](（beta）torch_npu-contrib-function-npu_multiclass_nms.md) | [def multiclass_nms()](https://gitee.com/link?target=https://github.com/open-mmlab/mmdetection/blob/master/mmdet/core/post_processing/bbox_nms.py#L7) | 执行多类别的非极大值抑制（NMS）计算。 |
| [（beta）torch_npu.contrib.function.npu_batched_multiclass_nms](（beta）torch_npu-contrib-function-npu_batched_multiclass_nms.md) | [def fast_nms()](https://github.com/open-mmlab/mmdetection/blob/master/mmdet/core/post_processing/bbox_nms.py#L98) | 执行批量多类别的非极大值抑制（NMS）计算。 |
| [（beta）torch_npu.contrib.function.roll](（beta）torch_npu-contrib-function-roll.md) | [torch.roll()](https://gitee.com/link?target=https://pytorch.org/docs/stable/generated/torch.roll.html) | 使用NPU亲和写法替换Swin Transformer中的原生roll。 |
| [（beta）torch_npu.contrib.module.ChannelShuffle](（beta）torch_npu-contrib-module-ChannelShuffle.md) | [def channel_shuffle()](https://github.com/pytorch/vision/blob/main/torchvision/models/shufflenetv2.py#L28) | 应用NPU兼容的通道Shuffle操作。 |
| [（beta）torch_npu.contrib.module.LabelSmoothingCrossEntropy](（beta）torch_npu-contrib-module-LabelSmoothingCrossEntropy.md) | [class LabelSmoothingCrossEntropy()](https://gitee.com/link?target=https://arxiv.org/pdf/1512.00567.pdf) | 使用NPU API计算Label Smoothing Cross Entropy。 |
| [（beta）torch_npu.contrib.module.ModulatedDeformConv](（beta）torch_npu-contrib-module-ModulatedDeformConv.md) | [class ModulatedDeformConv2dFunction()](https://gitee.com/link?target=https://github.com/open-mmlab/mmcv/blob/master/mmcv/ops/modulated_deform_conv.py) | 应用基于NPU的Modulated Deformable 2D卷积操作。 |
| [（beta）torch_npu.contrib.module.NpuDropPath](（beta）torch_npu-contrib-module-NpuDropPath.md) | [class DropPath()](https://gitee.com/link?target=https://github.com/rwightman/pytorch-image-models/blob/e7f0db866412b9ae61332c205270c9fc0ef5083c/timm/models/layers/drop.py#L160) | 用于在NPU上实现随机深度。 |
| [（beta）torch_npu.contrib.module.Focus](（beta）torch_npu-contrib-module-Focus.md) | [class Focus()](https://gitee.com/link?target=https://github.com/ultralytics/yolov5/blob/4d05472d2b50108c0fcfe9208d32cb067a6e21b0/models/common.py#L227) | 使用NPU亲和写法替换YOLOv5中的原生Focus。 |
| [（beta）torch_npu.contrib.module.PSROIPool](（beta）torch_npu-contrib-module-PSROIPool.md) | [class PSROIPool()](https://gitee.com/link?target=https://github.com/RebornL/RFCN-pytorch.1.0/blob/master/lib/model/roi_layers/ps_roi_pool.py) | 对输入特征图中的感兴趣区域执行位置敏感池化，得到固定空间尺寸的特征。 |
| [（beta）torch_npu.contrib.module.ROIAlign](（beta）torch_npu-contrib-module-ROIAlign.md) | [class ROIAlign()](https://gitee.com/link?target=https://github.com/facebookresearch/detectron2/blob/master/detectron2/layers/roi_align.py#L7) | 使用NPU API进行ROIAlign。 |
| [（beta）torch_npu.contrib.function.npu_bbox_coder_decode_xywh2xyxy](（beta）torch_npu-contrib-function-npu_bbox_coder_decode_xywh2xyxy.md) | [delta2bbox](https://github.com/open-mmlab/mmdetection/blob/v2.28.2/mmdet/core/bbox/coder/delta_xywh_bbox_coder.py#L164) | 将预测偏移量应用到基础框，得到 (x1, y1, x2, y2) 格式的边界框。 |
| [（beta）torch_npu.contrib.function.npu_bbox_coder_encode_yolo](（beta）torch_npu-contrib-function-npu_bbox_coder_encode_yolo.md) | [YOLOBBoxCoder.encode](https://github.com/open-mmlab/mmdetection/blob/v2.28.2/mmdet/core/bbox/coder/yolo_bbox_coder.py#L27)| 根据基础框、真值框和步长计算YOLO边界框回归偏移量。 |
| [（beta）torch_npu.contrib.module.npu_modules.DropoutWithByteMask](（beta）torch_npu-contrib-module-npu_modules-DropoutWithByteMask.md) | - | 应用NPU兼容的DropoutWithByteMask操作。 |
| [（beta）torch_npu.contrib.function.dropout_with_byte_mask](（beta）torch_npu-contrib-function-dropout_with_byte_mask.md) | - | 应用NPU兼容的dropout_with_byte_mask操作，仅支持NPU设备。 |
| [torch_npu.contrib.module.LinearQuant](torch_npu-contrib-module-LinearQuant.md) | - | LinearQuant是对torch_npu.npu_quant_matmul接口的封装类，完成A8W8、A4W4量化算子的矩阵乘计算。 |
| [torch_npu.contrib.module.LinearWeightQuant](torch_npu-contrib-module-LinearWeightQuant.md) | - | LinearWeightQuant是对torch_npu.npu_weight_quant_batchmatmul接口的封装类，完成矩阵乘计算中的weight输入和输出的量化操作，支持pertensor、perchannel、pergroup多场景量化。 |
| [torch_npu.contrib.module.QuantConv2d](torch_npu-contrib-module-QuantConv2d.md) | - | 为用户提供Conv2d算子量化相关功能。 |
