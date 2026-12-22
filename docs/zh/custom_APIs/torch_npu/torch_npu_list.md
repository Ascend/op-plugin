# torch_npu接口列表

本文档汇总torch_npu常用自定义接口，覆盖Tensor创建与计算类操作，适用于需要查询自定义接口功能与用法的开发者。

**表1** torch_npu API

| API名称 | 说明 |
| --- | --- |
| [（beta）torch_npu._npu_dropout](（beta）torch_npu-_npu_dropout.md) | 此接口根据默认NPU随机数生成器的种子和偏移量生成dropout掩码，调用时无需传入种子。 |
| [（beta）torch_npu.fast_gelu](（beta）torch_npu-fast_gelu.md) | 快速高斯误差线性单元激活函数（Fast Gaussian Error Linear Units activation function），对输入的每个元素计算FastGelu。 |
| [（beta）torch_npu.npu_alloc_float_status](（beta）torch_npu-npu_alloc_float_status.md) | 申请一个专门用于存储浮点运算状态标志的Tensor。 |
| [（beta）torch_npu.npu_anchor_response_flags](（beta）torch_npu-npu_anchor_response_flags.md) | 根据真值框中心在特征图中的网格位置，标记对应网格内的所有基准锚框。 |
| [（beta）torch_npu.npu_batch_nms](（beta）torch_npu-npu_batch_nms.md) | 以批量处理方式对每个类别的检测框进行非极大值抑制（Non-Maximum Suppression，NMS），从而去除冗余检测框，输出保留下来的检测框及其对应的类别和得分。 |
| [（beta）torch_npu.npu_bert_apply_adam](（beta）torch_npu-npu_bert_apply_adam.md) | 针对BERT模型，获取Adam优化器的计算结果。 |
| [（beta）torch_npu.npu_bmmV2](（beta）torch_npu-npu_bmmV2.md) | 计算self与mat2的矩阵乘积，支持FakeTensor模式。 |
| [（beta）torch_npu.npu_bounding_box_decode](（beta）torch_npu-npu_bounding_box_decode.md) | 根据rois和deltas生成边界框，即自定义Faster R-CNN算子。 |
| [（beta）torch_npu.npu_bounding_box_encode](（beta）torch_npu-npu_bounding_box_encode.md) | 计算锚点框到对应真值框的中心位置和大小偏移，即自定义Faster R-CNN算子。 |
| [（beta）torch_npu.npu_ciou](（beta）torch_npu-npu_ciou.md) | 基于NPU的CIoU操作，计算预测边界框与真实边界框之间的CIoU（Complete Intersection over Union）损失。 |
| [（beta）torch_npu.npu_clear_float_status](（beta）torch_npu-npu_clear_float_status.md) | 清除溢出检测相关标志位。 |
| [（beta）torch_npu.npu_confusion_transpose](（beta）torch_npu-npu_confusion_transpose.md) | 融合reshape和transpose运算。 |
| [（beta）torch_npu.npu_conv3d](（beta）torch_npu-npu_conv3d.md) | 在由多个输入平面组成的输入图像上应用一个3D卷积。 |
| [（beta）torch_npu.npu_deformable_conv2d](（beta）torch_npu-npu_deformable_conv2d.md) | 使用预期输入计算变形卷积（deformable convolution）的输出。 |
| [（beta）torch_npu.npu_diou](（beta）torch_npu-npu_diou.md) | 该接口用于实现基于NPU的DIoU（距离交并比）计算。 |
| [（beta）torch_npu.npu_format_cast](（beta）torch_npu-npu_format_cast.md) | 修改input的数据格式为目标格式，修改后的新张量不会替换原有张量。 |
| [（beta）torch_npu.npu_format_cast_](（beta）torch_npu-npu_format_cast_.md) | 原地修改input的数据格式为目标格式。 |
| [（beta）torch_npu.npu_get_float_status](（beta）torch_npu-npu_get_float_status.md) | 获取溢出检测结果。 |
| [（beta）torch_npu.npu_giou](（beta）torch_npu-npu_giou.md) | 首先计算两个框的最小封闭面积和IoU，然后计算封闭区域中不属于两个框的面积占封闭面积的比例，最后从IoU中减去这个比例，得到GIoU。 |
| [（beta）torch_npu.npu_grid_assign_positive](（beta）torch_npu-npu_grid_assign_positive.md) | 执行正样本分配计算，根据IoU阈值将检测框分配给GT。 |
| [（beta）torch_npu.npu_indexing](（beta）torch_npu-npu_indexing.md) | 以begin为起始索引，end为结束索引，strides为步长，对输入张量进行切片。 |
| [（beta）torch_npu.npu_iou](（beta）torch_npu-npu_iou.md) | 根据ground-truth和预测框计算交并比（IoU）或前景交叉比（IoF）。 |
| [（beta）torch_npu.npu_linear](（beta）torch_npu-npu_linear.md) | 对输入执行线性变换。 |
| [（beta）torch_npu.npu_lstm](（beta）torch_npu-npu_lstm.md) | 计算LSTM（长短期记忆网络）前向传播。 |
| [（beta）torch_npu.npu_max](（beta）torch_npu-npu_max.md) | 沿dim指定的维度计算最大值，语义与torch.max类似，并针对NPU设备做了优化实现。 |
| [（beta）torch_npu.npu_nms_rotated](（beta）torch_npu-npu_nms_rotated.md) | 对旋转框执行非极大值抑制，按分数和框间IoU筛选，返回选中框的索引及有效数量。|
| [（beta）torch_npu.npu_nms_v4](（beta）torch_npu-npu_nms_v4.md) | 对候选框执行非极大值抑制，按分数阈值和框间IoU筛选，返回选中框的索引及有效数量。 |
| [（beta）torch_npu.npu_nms_with_mask](（beta）torch_npu-npu_nms_with_mask.md) | 生成值0或1，用于NMS算子确定有效位。 |
| [（beta）torch_npu.npu_one_hot](（beta）torch_npu-npu_one_hot.md) | 返回一个one-hot张量，input中每个元素的值v作为类别索引：输出在one_hot维（深度为depth）索引v处填充on_value，其余位置填充off_value。input应为整数索引张量，元素取值建议在[0, depth)范围内，越界的元素对应的输出全部填充off_value。|
| [（beta）torch_npu.npu_pad](（beta）torch_npu-npu_pad.md) | 填充张量。 |
| [（beta）torch_npu.npu_ps_roi_pooling](（beta）torch_npu-npu_ps_roi_pooling.md) | 执行Position Sensitive ROI Pooling。 |
| [（beta）torch_npu.npu_ptiou](（beta）torch_npu-npu_ptiou.md) | 根据ground-truth和预测区域计算交并比（IoU）或前景交叉比（IoF）。 |
| [（beta）torch_npu.npu_random_choice_with_mask](（beta）torch_npu-npu_random_choice_with_mask.md) | 获取非零元素的index，混洗后输出。 |
| [（beta）torch_npu.npu_roi_align](（beta）torch_npu-npu_roi_align.md) | 从特征图中获取ROI特征矩阵，即自定义Faster R-CNN算子。 |
| [（beta）torch_npu.npu_rotated_iou](（beta）torch_npu-npu_rotated_iou.md) | 计算旋转框的IoU。 |
| [（beta）torch_npu.npu_rotated_overlaps](（beta）torch_npu-npu_rotated_overlaps.md) | 计算旋转框的重叠面积。 |
| [（beta）torch_npu.npu_sign_bits_pack](（beta）torch_npu-npu_sign_bits_pack.md) | 将一维torch.float16或torch.float32张量按符号位打包为torch.uint8。 |
| [（beta）torch_npu.npu_sign_bits_unpack](（beta）torch_npu-npu_sign_bits_unpack.md) | 将torch.uint8输入按低位到高位的顺序拆包，每个字节解码为8个浮点数，0解码为-1.0，1解码为1.0。 |
| [（beta）torch_npu.npu_slice](（beta）torch_npu-npu_slice.md) | 从张量中提取切片。 |
| [（beta）torch_npu.npu_softmax_cross_entropy_with_logits](（beta）torch_npu-npu_softmax_cross_entropy_with_logits.md) | 计算softmax的交叉熵损失。 |
| [（beta）torch_npu.npu_transpose](（beta）torch_npu-npu_transpose.md) | 返回维度已permute的张量，结果连续。 |
| [（beta）torch_npu.npu_yolo_boxes_encode](（beta）torch_npu-npu_yolo_boxes_encode.md) | 根据YOLO的锚点框（anchor box）和真值框（ground-truth box）生成标注框，此为MMDetection框架下的自定义算子。 |
| [（beta）torch_npu.npu_fused_attention_score](（beta）torch_npu-npu_fused_attention_score.md) | 实现“Transformer attention score”的融合计算逻辑，主要将matmul、transpose、add、softmax、dropout、batchmatmul、permute等计算进行了融合。 |
| [（beta）torch_npu.npu_multi_head_attention](（beta）torch_npu-npu_multi_head_attention.md) | 实现Transformer模块中的MultiHeadAttention计算逻辑。 |
| [（beta）torch_npu.npu_rms_norm](（beta）torch_npu-npu_rms_norm.md) | RMSNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。 |
| [（beta）torch_npu.npu_dropout_with_add_softmax](（beta）torch_npu-npu_dropout_with_add_softmax.md) | 实现axpy_v2、softmax_v2、drop_out_domask_v3功能。 |
| [torch_npu.npu_rms_norm_quant](torch_npu-npu_rms_norm_quant.md) | RmsNormQuant算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。RmsNormQuant算子将RMSNorm算子以及RMSNorm后的Quantize算子融合起来，减少搬入搬出的操作。 |
| [torch_npu.npu_rms_norm_quant_v2](torch_npu-npu_rms_norm_quant_v2.md) | RMSNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。RmsNormQuantV2算子将RMSNorm算子以及RMSNorm后的Quantize算子融合起来，减少搬入搬出操作。同时在RmsNormQuant算子的基础上新增了Rstd的输出。 |
| [torch_npu.npu_rms_norm_dynamic_mx_quant](torch_npu-npu_rms_norm_dynamic_mx_quant.md) | 实现RMSNorm算子与DynamicMxQuant算子融合，先对输入进行RMSNorm归一化，将RMSNorm结果与beta相加后再进行动态MX量化，减少搬入搬出操作。其中RMSNorm是大模型常用的归一化操作，相比LayerNorm其去掉了减去均值的部分。 |
| [torch_npu.npu_rotary_mul](torch_npu-npu_rotary_mul.md) | 实现Rotary Position Embedding (RoPE) 旋转位置编码，通过对输入特征进行二维平面旋转注入位置信息，支持FakeTensor模式。 |
| [torch_npu.npu_scaled_masked_softmax](torch_npu-npu_scaled_masked_softmax.md) | 计算输入张量x经缩放和mask遮蔽后的Softmax结果。 |
| [（beta）torch_npu.npu_swiglu](（beta）torch_npu-npu_swiglu.md) | Swish门控线性单元激活函数，实现张量input的SwiGLU计算。 |
| [torch_npu.npu_group_norm_swish](torch_npu-npu_group_norm_swish.md) | 对输入做组归一化和Swish激活，返回激活结果`y`、各组的均值`mean`和标准差的倒数`rstd`。 |
| [torch_npu.npu_cross_entropy_loss](torch_npu-npu_cross_entropy_loss.md) | 计算输入input和标签target之间的交叉熵损失，此API将原生`CrossEntropyLoss`中的`log_softmax`和`nll_loss`融合，降低计算时使用的内存。|
| [torch_npu.npu_add_quant_gmm_](torch_npu-npu_add_quant_gmm_.md) | 在micro-batch训练场景，需要做micro-batch的梯度累积，会存在大量GroupedMatmul操作接InplaceAdd操作的融合场景。 |
| [torch_npu.npu_add_rms_norm_quant](torch_npu-npu_add_rms_norm_quant.md) | RMSNorm是大模型常用的归一化操作，相比LayerNorm其去掉了减去均值的部分，torch_npu.npu_add_rms_norm_quant算子将RMSNorm前的Add算子以及RMSNorm后的Quantize算子融合起来，减少搬入搬出操作。 |
| [torch_npu.npu_advance_step_flashattn](torch_npu-npu_advance_step_flashattn.md) | 在NPU上实现vLLM库中advance_step_flashattn的功能，在每个生成步骤中原地更新input_tokens、input_positions、seq_lens和slot_mapping。 |
| [torch_npu.npu_all_gather_base_mm](torch_npu-npu_all_gather_base_mm.md) | TP切分（Tensor Parallelism，张量并行）场景下，实现allgather和matmul的融合，实现通信和计算流水并行。 |
| [torch_npu.npu_all_gather_quant_mm](torch_npu-npu_all_gather_quant_mm.md) | 在TP切分场景下，对输入的MM左矩阵x1执行AllGather集合通信后，与右矩阵x2进行MatMul计算，支持量化场景下的反量化计算，并可同时输出AllGather通信结果gatherOut与MatMul计算结果的最大值amaxOut。 |
| [torch_npu.npu_all_to_all_matmul](torch_npu-npu_all_to_all_matmul.md) | 完成AlltoAll通信、Permute（保证通信后地址连续）和Matmul计算的融合，先通信后计算。 |
| [torch_npu.npu_all_to_all_quant_matmul](torch_npu-npu_all_to_all_quant_matmul.md) | 完成量化的Matmul计算、Permute（保证通信后地址连续）和AlltoAll通信的融合，先通信后计算。支持K-C动态量化模式（即pertoken动态-perchannel量化模式）和MX量化模式（即特殊的pergroup-pergroup量化模式）。 |
| [torch_npu.npu_anti_quant](torch_npu-npu_anti_quant.md) | 对张量x进行反量化操作，即将量化后的低精度数据恢复为浮点数。反量化是量化的逆过程，用于将低精度数据（如torch.int8、torch_npu.int4、torch_npu.hifloat8、torch.float8_e4m3fn、torch.float8_e5m2）转换回高精度浮点数。 |
| [torch_npu.npu_anti_mx_quant](torch_npu-npu_anti_mx_quant.md) | 将调用npu_dynamic_mx_quant量化得到的float4/float8的Tensor反量化为torch.float16/torch.bfloat16/torch.float32格式，是npu_dynamic_mx_quant的逆过程。 |
| [torch_npu.npu_attention_to_ffn](torch_npu-npu_attention_to_ffn.md) | 将Attention节点上的数据发往FFN节点。 |
| [torch_npu.npu_attention_update](torch_npu-npu_attention_update.md) | 将各SP域PA算子输出的中间结果lse、local_out两个局部变量更新成全局结果。 |
| [torch_npu.npu_block_sparse_attention](torch_npu-npu_block_sparse_attention.md) | BlockSparseAttention，即稀疏注意力计算，支持块级稀疏模式，通过block_sparse_mask指定每个Q块选择的KV块，实现高效稀疏注意力。 |
| [torch_npu.npu_chunk_gated_delta_rule](torch_npu-npu_chunk_gated_delta_rule.md) | 该接口实现了chunk版本的Gated Delta Rule（GDR）的计算逻辑，是Transformer线性注意力机制的关键算子之一。 |
| [torch_npu.npu_convert_weight_to_int4pack](torch_npu-npu_convert_weight_to_int4pack.md) | 将torch.int32类型的输入Tensor打包为torch_npu.int4存放，每8个torch_npu.int4数据通过一个torch.int32数据承载，并进行交叠排放。 |
| [torch_npu.npu_dynamic_mx_quant_with_dual_axis](torch_npu-npu_dynamic_mx_quant_with_dual_axis.md) | 在输入张量的-1轴和-2轴上同时进行目标数据类型为float4（torch_npu.float4_e1m2fn_x2、torch_npu.float4_e2m1fn_x2）、float8（torch.float8_e4m3fn、torch.float8_e5m2）的MX量化。 |
| [torch_npu.npu_dual_level_quant_matmul](torch_npu-npu_dual_level_quant_matmul.md) | QuantMatmul的二级量化功能，减少精度损失。 |
| [torch_npu.npu_dynamic_quant](torch_npu-npu_dynamic_quant.md) | 对输入的张量进行动态量化，支持pertoken、pertensor、perchannel和MoE（Mixture of Experts，混合专家模型）场景。 |
| [torch_npu.npu_dynamic_quant_asymmetric](torch_npu-npu_dynamic_quant_asymmetric.md) | 对输入的张量进行动态非对称量化，支持pertoken、pertensor、perchannel和MoE（Mixture of Experts，混合专家模型）场景。 |
| [torch_npu.npu_fast_gelu](torch_npu-npu_fast_gelu.md) | 快速高斯误差线性单元激活函数（Fast Gaussian Error Linear Units activation function），对输入的每个元素计算npu_fast_gelu的前向结果。 |
| [torch_npu.npu_ffn](torch_npu-npu_ffn.md) | FFN算子提供MoEFFN和FFN的计算功能。在没有专家分组（`expert_tokens`为空）时是FFN，有专家分组（`expert_tokens`不为空）时是MoEFFN。 |
| [torch_npu.npu_ffn_to_attention](torch_npu-npu_ffn_to_attention.md) | 将FFN Worker节点上的数据发往Attention Worker节点。 |
| [torch_npu.npu_fused_infer_attention_score](torch_npu-npu_fused_infer_attention_score.md) | 适配增量&全量推理场景的Flash Attention算子。 |
| [torch_npu.npu_fused_infer_attention_score_v2](torch_npu-npu_fused_infer_attention_score_v2.md) | 适配增量&全量推理场景的Flash Attention算子，既可以支持全量计算场景（PromptFlashAttention），也可支持增量计算场景（IncreFlashAttention）。当不涉及system prefix、左padding、kv量化参数合一、pertensor全量化的场景，推荐使用本接口，否则使用老接口`npu_fused_infer_attention_score`。 |
| [torch_npu.npu_fused_matmul](torch_npu-npu_fused_matmul.md) | 矩阵乘与通用向量计算融合，减少数据搬运提升性能。 |
| [torch_npu.npu_fusion_attention](torch_npu-npu_fusion_attention.md) | 实现“Transformer Attention Score”的融合计算。 |
| [torch_npu.npu_fusion_attention_v2](torch_npu-npu_fusion_attention_v2.md) | 训练场景下，使用Flash Attention算法实现self-attention（自注意力）的融合计算，支持非varlen（BSH、SBH、BSND、BNSD）与varlen（TND）两种场景，支持query/key的RoPE扩展输入（query_rope, key_rope）、每个注意力头的偏置sink，以及GQA（grouped-query attention）等特性。 |
| [torch_npu.npu_fusion_attention_v3](torch_npu-npu_fusion_attention_v3.md) | 实现“Transformer Attention Score”的融合计算，支持图模式。 |
| [torch_npu.npu_gelu](torch_npu-npu_gelu.md) | 计算高斯误差线性单元（GELU）激活函数。 |
| [torch_npu.npu_gelu_mul](torch_npu-npu_gelu_mul.md) | 当输入张量的最后一维为32B对齐场景时，使用该API可对输入张量进行GELU与MUL结合的复合计算操作以提高算子性能，若最后一维为非32B对齐场景时，建议走小算子拼接逻辑。 |
| [torch_npu.npu_group_norm_silu](torch_npu-npu_group_norm_silu.md) | 对输入张量input依次执行GroupNorm和SiLU激活，返回三个张量：out（SiLU激活后的输出）、meanOut（归一化均值）、rstdOut（归一化标准差的倒数）。 |
| [torch_npu.npu_group_quant](torch_npu-npu_group_quant.md) | 对输入的张量进行分组量化操作。 |
| [torch_npu.npu_grouped_dynamic_mx_quant](torch_npu-npu_grouped_dynamic_mx_quant.md) | 根据传入的分组索引的起始值（group_index）对输入x按组进行分组，以基本块（blocksize）为粒度，对数据执行目标数据类型为float8（torch.float8_e4m3fn、torch.float8_e5m2）或float4（torch_npu.float4_e2m1fn_x2、torch_npu.float4_e1m2fn_x2）的动态MX量化，并输出量化尺度mxscale（torch.float8_e8m0fnu）。 |
| [torch_npu.npu_grouped_matmul](torch_npu-npu_grouped_matmul.md) | npu_grouped_matmul是一种对多个矩阵乘法（matmul）操作进行分组计算的高效方法。 |
| [torch_npu.npu_grouped_matmul_add](torch_npu-npu_grouped_matmul_add.md) | 实现分组矩阵乘累加（GroupedMatmulAdd）计算，每组矩阵乘的维度大小可以不同，基本功能为矩阵乘加。 |
| [torch_npu.npu_grouped_matmul_add_](torch_npu-npu_grouped_matmul_add_.md) | 在micro-batch训练场景，需要做micro-batch的梯度累加，会存在大量GroupedMatmul操作接InplaceAdd操作的融合场景。本算子（GroupedMatmulAdd）在非量化场景中将上述算子融合起来，以提高网络性能。 |
| [torch_npu.npu_grouped_matmul_finalize_routing](torch_npu-npu_grouped_matmul_finalize_routing.md) | GroupedMatMul和MoeFinalizeRouting的融合算子，其中，GroupedMatMul负责分专家计算，MoeFinalizeRouting负责按路由关系回填并聚合GroupedMatMul结果，两者串联形成完整的MoE输出路径。 |
| [torch_npu.npu_grouped_matmul_swiglu_quant](torch_npu-npu_grouped_matmul_swiglu_quant.md) | 融合GroupedMatmul（分组矩阵乘）、dequant（反量化）、SwiGLU（Swish门控线性单元激活函数）和quant（量化）四个计算环节，主要供DeepSeek模型使用，相比小算子组合可提升性能，weight需以FRACTAL_NZ格式传入。 |
| [torch_npu.npu_grouped_matmul_swiglu_quant_v2](torch_npu-npu_grouped_matmul_swiglu_quant_v2.md) | torch_npu.npu_grouped_matmul_swiglu_quant_v2是一种融合分组矩阵乘法（GroupedMatmul）、SwiGLU、量化（quant）的计算方法。 |
| [torch_npu.npu_incre_flash_attention](torch_npu-npu_incre_flash_attention.md) | 增量Flash Attention（IFA）实现。 |
| [torch_npu.npu_kv_quant_sparse_flash_attention](torch_npu-npu_kv_quant_sparse_flash_attention.md) | kv_quant_sparse_flash_attention在sparse_flash_attention的基础上支持了Per-Token-Head-Tile-128量化输入。随着大模型上下文长度的增加，Sparse Attention的重要性与日俱增，这一技术通过“只计算关键部分”大幅减少计算量，然而会引入大量的离散访存，造成数据搬运时间增加，进而影响整体性能。 |
| [torch_npu.npu_kronecker_quant](torch_npu-npu_kronecker_quant.md) | 推理场景下，对输入张量依次进行两次矩阵乘法，并对矩阵乘结果量化至torch_npu.int4类型或torch_npu.float4_e2m1fn_x2类型。 |
| [torch_npu.npu_lightning_indexer](torch_npu-npu_lightning_indexer.md) | lightning_indexer基于一系列操作得到每一个token对应的Top-k个位置。 |
| [torch_npu.npu_matmul_all_to_all](torch_npu-npu_matmul_all_to_all.md) | 完成Matmul计算、Permute（保证通信后地址连续）和AlltoAll通信的融合，先计算后通信。 |
| [torch_npu.npu_mla_prolog](torch_npu-npu_mla_prolog.md) | 推理场景下，Multi-Head Latent Attention（MLA）前处理的计算操作。 |
| [torch_npu.npu_mla_prolog_v2](torch_npu-npu_mla_prolog_v2.md) | 推理场景下，Multi-Head Latent Attention（MLA）前处理的计算操作。 |
| [torch_npu.npu_mla_prolog_v3](torch_npu-npu_mla_prolog_v3.md) | 推理场景下，Multi-Head Latent Attention（MLA）前处理的计算操作。v3版本相比v2新增query_norm和dequant_scale_q_norm输出、pertoken-pergroup量化模式、尺度校正因子、多种cache_mode格式支持及多个量化配置参数，并调整cache_index为可选参数。 |
| [torch_npu.npu_mm_all_reduce_base](torch_npu-npu_mm_all_reduce_base.md) | TP切分（Tensor Parallelism，张量并行）场景下，实现mm和all_reduce的融合，融合算子内部实现计算和通信流水并行。 |
| [torch_npu.npu_mm_reduce_scatter_base](torch_npu-npu_mm_reduce_scatter_base.md) | TP切分（Tensor Parallelism，张量并行）场景下，完成Matmul计算和ReduceScatter通信的融合，先计算后通信。 |
| [torch_npu.npu_moe_compute_expert_tokens](torch_npu-npu_moe_compute_expert_tokens.md) | MoE（Mixture of Experts，混合专家模型）计算中，通过二分查找的方式查找每个专家处理的最后一行的位置。 |
| [torch_npu.npu_moe_finalize_routing](torch_npu-npu_moe_finalize_routing.md) | 在MoE计算的最后，合并MoE FFN(Feedforward Neural Network)的输出结果。 |
| [torch_npu.npu_moe_gating_top_k_softmax](torch_npu-npu_moe_gating_top_k_softmax.md) | 在MoE（Mixture of Experts，混合专家模型）架构的门控机制中，用于专家路由计算。对输入`x`做Softmax计算，再做topk操作，以挑选出权重最高的前K个专家。|
| [torch_npu.npu_moe_init_routing](torch_npu-npu_moe_init_routing.md) | MoE的routing计算，根据[torch_npu.npu_moe_gating_top_k_softmax](torch_npu-npu_moe_gating_top_k_softmax.md)的计算结果做routing处理。 |
| [torch_npu.npu_moe_token_permute](torch_npu-npu_moe_token_permute.md) | MoE（Mixture of Experts）的permute计算，根据索引indices将tokens广播并排序。 |
| [torch_npu.npu_moe_token_unpermute](torch_npu-npu_moe_token_unpermute.md) | MoE的unpermute计算，根据sorted_indices存储的下标，获取permuted_tokens中存储的输入数据；如果存在probs数据，permuted_tokens会与probs相乘；最后进行累加求和，并输出计算结果。 |
| [torch_npu.npu_prefetch](torch_npu-npu_prefetch.md) | 提供网络权重预取功能，用于在计算执行前将指定的权重数据预先加载到L2 Cache中，减少算子访问这些权重时的访存等待时间。 |
| [torch_npu.npu_prompt_flash_attention](torch_npu-npu_prompt_flash_attention.md) | 全量FA（Flash Attention）实现。 |
| [torch_npu.npu_quant_gmm_alltoallv](torch_npu-npu_quant_gmm_alltoallv.md) | 实现路由专家GroupedMatmul和AlltoAllv的融合，先计算后通信，同时与共享专家MatMul计算并行融合。 |
| [torch_npu.npu_quant_lightning_indexer](torch_npu-npu_quant_lightning_indexer.md) | QuantLightningIndexer是推理场景下SparseFlashAttention（SFA）的前处理计算模块，用于选出关键的稀疏token，并对输入query和key进行量化实现存8算8，获取最大收益。 |
| [torch_npu.npu_quant_matmul](torch_npu-npu_quant_matmul.md) | 完成量化的矩阵乘计算，最小支持输入维度为2维，最大支持输入维度为6维。 |
| [torch_npu.npu_quant_matmul_all_to_all](torch_npu-npu_quant_matmul_all_to_all.md) | 完成量化的Matmul计算、Permute（保证通信后地址连续）和AlltoAll通信的融合，先计算后通信。支持K-C量化模式（即pertoken-perchannel量化模式）和MX量化模式（即特殊的pergroup-pergroup量化模式）。 |
| [torch_npu.npu_quant_matmul_gelu](torch_npu-npu_quant_matmul_gelu.md) | 完成量化的矩阵乘和GELU激活函数的融合计算，支持A8W8和A4W4量化。 |
| [torch_npu.npu_quant_matmul_reduce_sum](torch_npu-npu_quant_matmul_reduce_sum.md) | 完成量化的分组矩阵计算，然后所有组的矩阵计算结果相加后输出。 |
| [torch_npu.npu_quant_mm_reduce_scatter](torch_npu-npu_quant_mm_reduce_scatter.md) | 融合MatMul（矩阵乘）与ReduceScatter（规约散射）集合通信计算，对入参x1（self）、x2进行矩阵乘（可选加bias、反量化）计算后，按卡数对M轴切分并进行ReduceScatter通信，常用于MoE等分布式场景（MC2）。 |
| [torch_npu.npu_quant_scatter](torch_npu-npu_quant_scatter.md) | 先将updates进行量化，然后将updates中的值按指定的轴axis和索引indices更新self中的值，并将结果保存到输出Tensor，self本身的数据不变。 |
| [torch_npu.npu_quant_scatter_](torch_npu-npu_quant_scatter_.md) | 先将updates进行量化，然后将updates中的值按指定的轴axis和索引indices更新self中的值，self中的数据被改变。 |
| [torch_npu.npu_quantize](torch_npu-npu_quantize.md) | 对输入的张量进行量化处理。 |
| [torch_npu.npu_recurrent_gated_delta_rule](torch_npu-npu_recurrent_gated_delta_rule.md) | 该接口实现了变步长Recurrent Gated Delta Rule（RGDR）的计算逻辑，是Transformer线性注意力机制的关键算子之一。 |
| [torch_npu.npu_scatter_nd_update](torch_npu-npu_scatter_nd_update.md) | 将updates中的值按指定的索引indices更新input中的值，并将结果保存到输出Tensor，input本身的数据不变。 |
| [torch_npu.npu_scatter_nd_update_](torch_npu-npu_scatter_nd_update_.md) | 将updates中的值按指定的索引indices更新input中的值，并将结果保存到输出Tensor，input中的数据被改变。 |
| [torch_npu.npu_sparse_flash_attention](torch_npu-npu_sparse_flash_attention.md) | sparse_flash_attention（SFA）是针对大序列长度推理场景的高效注意力计算模块，该模块通过“只计算关键部分”大幅减少计算量，然而会引入大量的离散访存，造成数据搬运时间增加，进而影响整体性能。 |
| [torch_npu.npu_sparse_lightning_indexer_grad_kl_loss](torch_npu-npu_sparse_lightning_indexer_grad_kl_loss.md) | 该接口实现了npu_lightning_indexer的反向功能，并融合了Loss的计算。 |
| [torch_npu.npu_top_k_top_p](torch_npu-npu_top_k_top_p.md) | 对原始输入logits进行top-k和top-p采样过滤。 |
| [torch_npu.npu_top_k_top_p_sample](torch_npu-npu_top_k_top_p_sample.md) | 根据输入词频logits、top_k/top_p/min_ps采样参数、随机采样权重分布q，进行topK-topP-minP-Sample采样计算，输出每个batch的最大词频logits_select_idx，以及topK-topP采样后的词频分布logits_top_kp_select。 |
| [torch_npu.npu_scatter_pa_cache](torch_npu-npu_scatter_pa_cache.md) | 更新keyCache中指定位置的key。 |
| [torch_npu.npu_scatter_pa_kv_cache](torch_npu-npu_scatter_pa_kv_cache.md) | 更新KvCache中指定位置的key和value。 |
| [torch_npu.npu_gather_pa_kv_cache](torch_npu-npu_gather_pa_kv_cache.md) | 从分页KVCache中收集每个token的key和value并写入目标key、value张量。 |
| [torch_npu.npu_trans_quant_param](torch_npu-npu_trans_quant_param.md) | 完成量化计算参数scale数据类型的转换，将torch.float32数据按照bit位存储进一个torch.int64数据里。 |
| [torch_npu.npu_weight_quant_batchmatmul](torch_npu-npu_weight_quant_batchmatmul.md) | 对量化权重`weight`反量化后与`x`做矩阵乘。传入`quant_scale`时再量化输出。支持的量化模式因产品而异，MX模式仅支持Ascend 950PR&950DT系列产品。 |
| [torch_npu.npu_weight_quant_preprocess](torch_npu-npu_weight_quant_preprocess.md) | 该接口针对Matmul类算子的伪量化参数进行预处理。 |
| [torch_npu.scatter_update](torch_npu-scatter_update.md) | 将updates中的值按指定的轴axis和索引indices更新data中的值，并将结果保存到输出Tensor，data本身的数据不变。 |
| [torch_npu.scatter_update_](torch_npu-scatter_update_.md) | 将updates中的值按指定的轴axis和索引indices更新data中的值，并将结果保存到输出Tensor，data本身的数据被改变。 |
| [torch_npu.empty_with_swapped_memory](torch_npu-empty_with_swapped_memory.md) | 申请一个设备信息为NPU且实际内存在Host侧的Tensor。 |
| [torch_npu.erase_stream](torch_npu-erase_stream.md) | tensor通过record_stream在内存池上添加标记后，该标记已被stream使用，可以通过该接口移除该标记。 |
| [torch_npu.npu_gather_sparse_index](torch_npu-npu_gather_sparse_index.md) | 从输入张量的第0维（最外层维度），按照index中的下标序号提取元素，保存到输出张量中。 |
| [torch_npu.npu_moe_distribute_combine](torch_npu-npu_moe_distribute_combine.md) | 先进行ReduceScatterV通信，再进行AlltoAllV通信，最后将接收的数据整合（乘权重再相加）。 |
| [torch_npu.npu_moe_distribute_dispatch](torch_npu-npu_moe_distribute_dispatch.md) | 需与[torch_npu.npu_moe_distribute_combine](torch_npu-npu_moe_distribute_combine.md)配套使用，完成MoE的并行部署下的token dispatch与combine。对token数据先进行量化（可选），再进行EP（Expert Parallelism）域的alltoallv通信，再进行TP（Tensor Parallelism）域的allgatherv通信（可选）。 |
| [torch_npu.npu_moe_distribute_combine_v2](torch_npu-npu_moe_distribute_combine_v2.md) | 需与[torch_npu.npu_moe_distribute_dispatch_v2](torch_npu-npu_moe_distribute_dispatch_v2.md)配套使用，相当于按npu_moe_distribute_dispatch_v2算子收集数据的路径原路返回。 |
| [torch_npu.npu_moe_distribute_dispatch_v2](torch_npu-npu_moe_distribute_dispatch_v2.md) | 需与[torch_npu.npu_moe_distribute_combine_v2](torch_npu-npu_moe_distribute_combine_v2.md)或[torch_npu.npu_moe_distribute_combine_add_rms_norm](torch_npu-npu_moe_distribute_combine_add_rms_norm.md)配套使用，完成MoE的并行部署下的token dispatch_v2与combine_v2。 |
| [torch_npu.npu_moe_gating_top_k](torch_npu-npu_moe_gating_top_k.md) | MoE计算中，对输入x做Sigmoid、Softmax或者SqrtSoftplus计算，对计算结果分组进行排序，最后根据分组排序的结果选取前k个专家。 |
| [torch_npu.npu_moe_init_routing_v2](torch_npu-npu_moe_init_routing_v2.md) | MoE（Mixture-of-Experts）的routing计算，根据[torch_npu.npu_moe_gating_top_k_softmax](torch_npu-npu_moe_gating_top_k_softmax.md)的计算结果做routing处理，支持不量化、动态量化、静态量化、MXFP8、HIF8、MXFP4、FP8 PerGroup、FP8 PerBlock和torch_npu.int4动态量化模式。 |
| [torch_npu.npu_swiglu_quant](torch_npu-npu_swiglu_quant.md) | 在SwiGLU激活函数后添加quant操作，实现输入x的SwiGluQuant计算，支持torch.int8或torch_npu.int4量化输出，支持MoE场景和非MoE场景（group_index为空），支持分组量化，支持动态/静态量化。 |
| [torch_npu.npu_dequant_swiglu_quant](torch_npu-npu_dequant_swiglu_quant.md) | 对张量x做dequant反量化+SwiGLU+quant量化操作，同时支持分组。 |
| [torch_npu.npu_swiglu_mx_quant](torch_npu-npu_swiglu_mx_quant.md) | 在Swish门控线性单元（SwiGLU）激活函数后接DynamicMxQuant（动态MX量化）操作，对输入x完成SwiGLU激活后量化输出。接口支持MoE分组场景与多种SwiGLU计算模式。 |
| [torch_npu.npu_kv_rmsnorm_rope_cache](torch_npu-npu_kv_rmsnorm_rope_cache.md) | 融合了MLA（Multi-head Latent Attention）结构中RMSNorm归一化计算与RoPE（Rotary Position Embedding）位置编码以及更新KVCache的ScatterUpdate操作。 |
| [torch_npu.npu_kv_rmsnorm_rope_cache_v2](torch_npu-npu_kv_rmsnorm_rope_cache_v2.md) | 融合MLA的RMSNorm、RoPE和KV Cache更新。原地更新两个缓存，返回RoPE和RMSNorm结果，并可显式指定两个缓存的数据类型。 |
| [torch_npu.npu_interleave_rope](torch_npu-npu_interleave_rope.md) | 针对单输入x进行旋转位置编码。 |
| [torch_npu.npu_mrope](torch_npu-npu_mrope.md) | 推理场景下将sin、cos以预计算cache形式传入，对query、key做旋转式位置嵌入（RoPE）。 |
| [torch_npu.npu_moe_re_routing](torch_npu-npu_moe_re_routing.md) | MoE网络中，进行AlltoAll操作从其他卡上拿到需要计算的token后，将token按照专家顺序重新排列。 |
| [torch_npu.matmul_checksum](torch_npu-matmul_checksum.md) | 提供基于原生torch.matmul和Tensor.matmul接口的AI Core硬件故障检测接口。 |
| [torch_npu.npu_alltoallv_gmm](torch_npu-npu_alltoallv_gmm.md) | MoE（Mixture of Experts，混合专家模型）网络中，完成路由专家AlltoAllv、Permute、GroupedMatMul融合并实现与共享专家MatMul并行融合，先通信后计算。 |
| [torch_npu.npu_gmm_alltoallv](torch_npu-npu_gmm_alltoallv.md) | MoE网络中，完成路由专家GroupedMatMul、AlltoAllv融合并实现与共享专家MatMul并行融合，先计算后通信。 |
| [torch_npu.npu_alltoallv_quant_gmm](torch_npu-npu_alltoallv_quant_gmm.md) | 实现路由专家AlltoAllv和GroupedMatMul的融合，先通信后计算，同时与共享专家MatMul计算并行融合。 |
| [torch_npu.npu_moe_distribute_combine_add_rms_norm](torch_npu-npu_moe_distribute_combine_add_rms_norm.md) | 完成moe_distribute_combine+add+rms_norm融合。需与[torch\_npu.npu\_moe\_distribute\_dispatch\_v2](torch_npu-npu_moe_distribute_dispatch_v2.md)配套使用，相当于按npu\_moe\_distribute\_dispatch\_v2算子收集数据的路径原路返回后对数据进行add\_rms\_norm操作。 |
| [torch_npu.npu_transpose_batchmatmul](torch_npu-npu_transpose_batchmatmul.md) | 完成张量input与张量weight的矩阵乘计算。 |
| [torch_npu.npu_moe_update_expert](torch_npu-npu_moe_update_expert.md) | 本API支持负载均衡和专家剪枝功能。经过映射后的专家表和mask可传入MoE层进行数据分发和处理。 |
| [torch_npu.npu_dynamic_block_quant](torch_npu-npu_dynamic_block_quant.md) | 对输入张量，通过给定的row_block_size和col_block_size将输入划分成多个数据块，以数据块为基本粒度进行量化。 |
| [torch_npu.npu_dynamic_mx_quant](torch_npu-npu_dynamic_mx_quant.md) | 目标数据类型为float4、float8的动态MX量化。在给定的轴axis上，根据每block_size个数，计算出这组数对应的量化尺度mxscale，然后对这组数每一个除以mxscale，根据round_mode转换到对应的dst_type，得到量化结果y。通过scale_alg选择mxscale的计算算法。 |
| [torch_npu.npu_dynamic_block_mx_quant](torch_npu-npu_dynamic_block_mx_quant.md) | 对输入变量，以基本块（32*32）为单位进行MX量化并转换为目标数据类型。 |
| [torch_npu.npu_gelu_quant](torch_npu-npu_gelu_quant.md) | 对张量进行GELU（Gaussian Error Linear Unit，高斯误差线性单元）激活操作，再对结果进行静态/动态量化。 |
| [torch.npu.set_device_limit](torch_npu-set_device_limit.md) | 设置一个进程内指定Device执行算子时所使用的Cube和Vector核数。 |
| [torch.npu.get_device_limit](torch_npu-get_device_limit.md) | 通过该接口，获取指定Device上的资源限制。 |
| [torch.npu.set_stream_limit](torch_npu-set_stream_limit.md) | 设置指定Stream的Device资源限制。 |
| [torch.npu.reset_stream_limit](torch_npu-reset_stream_limit.md) | 调用[torch.npu.set_stream_limit](torch_npu-set_stream_limit.md)接口设置指定Stream的Device资源限制后，可调用本接口重置指定Stream的Device资源限制，恢复默认配置，此时可通过[torch.npu.get_stream_limit](torch_npu-get_stream_limit.md) 接口查询默认的Device资源限制。 |
| [torch.npu.get_stream_limit](torch_npu-get_stream_limit.md) | 通过该接口，获取指定Stream的Device资源限制。 |
| [torch_npu.npu_moe_token_permute_with_routing_map](torch_npu-npu_moe_token_permute_with_routing_map.md) | MoE（Mixture of Experts）的permute计算，将token和expert的标签作为routing_map传入，根据routing_map将tokens和可选probs广播后排序。 |
| [torch_npu.npu_moe_token_unpermute_with_routing_map](torch_npu-npu_moe_token_unpermute_with_routing_map.md) | 对经过permute计算处理的permuted_tokens，根据sorted_indices和routing_map累加回原unpermuted_tokens，支持drop_and_pad填充模式。 |
| [torch_npu.npu_sim_exponential_](torch_npu-npu_sim_exponential_.md) | 根据参数lambd生成指数分布随机数，并原地填充至输入张量input。 |
| [torch_npu.npu_dense_lightning_indexer_softmax_lse](torch_npu-npu_dense_lightning_indexer_softmax_lse.md) | 是npu_dense_lightning_indexer_grad_kl_loss接口的前置接口，通过把Lightning Indexer组件的Softmax求最大值和求和运算提前来降低接口的显存占用。 |
| [torch_npu.npu_dense_lightning_indexer_grad_kl_loss](torch_npu-npu_dense_lightning_indexer_grad_kl_loss.md) | 计算Lightning Indexer训练预热阶段的反向梯度，并融合KL散度损失的计算。 |
| [torch_npu.batch_norm_reduce](torch_npu-batch_norm_reduce.md) | 该接口用于按BatchNorm通道维对输入Tensor进行归约，计算通道维以外维度上的元素和sum与平方和square_sum。 |
| [torch_npu.npu_apply_adam_w](torch_npu-npu_apply_adam_w.md) | 实现AdamW优化器的参数更新计算。AdamW在Adam的基础上将权重衰减（weight decay）与梯度更新解耦，直接作用于待优化参数，常用于大模型训练场景下的参数优化。 |
| [torch_npu.npu_add_rms_norm](torch_npu-npu_add_rms_norm.md) | 将Add计算与RMSNorm归一化融合，常用于大模型中将残差连接后的张量进行归一化处理。 |
| [torch_npu.npu_add_rms_norm_v2](torch_npu-npu_add_rms_norm_v2.md) | AddRmsNorm算子是Add算子和RMSNorm算子的融合，其中RMSNorm算子是大模型常用的归一化操作，相比LayerNorm算子，去掉了减去均值的部分。 |
| [torch_npu.npu_add_rms_norm_cast](torch_npu-npu_add_rms_norm_cast.md) | RMSNorm算子是大模型常用的归一化操作，AddRmsNormCast算子将AddRmsNorm后的Cast算子融合起来，减少搬入搬出操作。 |
| [torch_npu.npu_add_rms_norm_dynamic_quant](torch_npu-npu_add_rms_norm_dynamic_quant.md) | RMSNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。DynamicQuant算子则是为输入张量进行对称动态量化的算子。AddRmsNormDynamicQuant算子将RMSNorm前的Add算子和RMSNorm归一化输出后的1个或2个DynamicQuant算子融合起来，减少搬入搬出操作。 |
| [torch_npu.npu_add_rms_norm_dynamic_mx_quant](torch_npu-npu_add_rms_norm_dynamic_mx_quant.md) | RMSNorm算子是大模型常用的归一化操作，相比LayerNorm算子，其去掉了减去均值的部分。DynamicMxQuant算子则是在尾轴上按blocksize分组进行动态MX量化的算子。AddRmsNormDynamicMxQuant算子将RMSNorm前的Add算子和对RMSNorm输出执行动态MX量化的DynamicMxQuant算子融合起来，减少搬入搬出操作。 |
| [torch_npu.npu_fused_floyd_attention](torch_npu-npu_fused_floyd_attention.md) | 训练场景下，npu_fused_floyd_attention相较于传统Flash Attention(npu_fusion_attention)主要是计算QK/PV注意力时，会额外将维度(seq)作为batch轴处理，从而将注意力计算转换为批量矩阵乘法(batchMatmul)。 |
| [torch_npu.npu_masked_causal_conv1d](torch_npu-npu_masked_causal_conv1d.md) | 在hidden层的token之间进行带mask的因果一维分组卷积操作。 |
| [torch_npu.npu_clipped_swiglu](torch_npu-npu_clipped_swiglu.md) | 带截断的Swish门控线性单元激活函数，实现x的变体SwiGLU计算。 |
| [torch_npu.npu_rotate_quant](torch_npu-npu_rotate_quant.md) | npu_rotate_quant是一种融合旋转（Rotate）和量化（Quant）的计算方法。该方法适用于需要对输入数据进行旋转变换后进行量化的场景，融合算子在底层能够对部分过程并行，达到性能优化的效果。 |
| [torch_npu.save_npugraph_tensor](torch_npu-save_npugraph_tensor.md) | aclgraph模式下，由于原生PyTorch的torch.save函数包含同步处理，在torch.compile时会触发断图，并且无法被aclgraph捕获，导致图模式下无法观察aclgraph模式执行过程中的Tensor数据。当前接口提供了类似原生PyTorch的torch.save接口特性且不影响aclgraph捕获、重放的Tensor dump能力，允许将aclgraph中间节点的Tensor数据、数据类型、shape信息保存到指定二进制文件中以便用户观察aclgraph的执行过程中的Tensor数据，以快速定位问题。 |
| [torch_npu.print_npugraph_tensor](torch_npu-print_npugraph_tensor.md) | aclgraph模式下，由于原生Python的print函数包含同步处理，在torch.compile时会触发断图，并且无法被aclgraph捕获，导致aclgraph模式下无法使用print接口观察执行过程中的Tensor数据。该接口提供了类似原生Python的print接口特性且不影响aclgraph捕获、重放的Tensor打印能力，允许将aclgraph中间节点的tensor数据、数据类型、shape信息直接打印出来，以便用户观察aclgraph的执行过程中的tensor数据，以快速定位问题。 |
| [torch_npu.npu_apply_rotary_pos_emb](torch_npu-apply_rotary_pos_emb.md) | 为提升推理网络性能，将query和key两路算子融合为单路，在旋转位置编码计算中直接对结果执行原地更新。 |
| [torch_npu.npu_add_quant_matmul_](torch_npu-npu_add_quant_matmul_.md) | 在micro-batch训练场景，需要做micro-batch的梯度累积，会存在大量QuantBatchMatmul操作接InplaceAdd操作的场景。 |
| [torch_npu.npu_dynamic_dual_level_mx_quant](torch_npu-npu_dynamic_dual_level_mx_quant.md) | 实现目的数据类型为FLOAT4类的MX量化。只对输入张量的尾轴量化，其他轴均按合轴处理。 |
| [torch_npu.npu_fused_causal_conv1d](torch_npu-npu_fused_causal_conv1d.md) | 对序列执行因果1维卷积，沿序列维度使用缓存数据（长度为卷积核宽度减1）对各序列头部进行padding，确保输出依赖当前及历史输入；卷积完成后，将当前序列部分数据更新到缓存；在因果一维卷积输出的基础上，将原始输入加到输出上以实现残差连接。 |
| [torch_npu.npu_grouped_dynamic_block_quant](torch_npu-npu_grouped_dynamic_block_quant.md) | 根据传入的分组索引的累积结束位置（group_list）对各个group以基本块的粒度进行量化，量化为（FP8/HiF8），并输出量化尺度scale（torch.float32）。 |
| [torch_npu.npu_mhc_post](torch_npu-npu_mhc_post.md) | 对mHC\(Manifold-Constrained Hyper-Connections\)架构中第$l$层输出$h_l^{out}$进行Post Mapping，对第$l$层的输入$x_l$进行Res Mapping，然后对二者进行残差连接，得到第$(l+1)$层的输入$x_{l+1}$。当`h_res`传入`None`时，跳过Res Mapping，直接进行残差相加。 |
| [torch_npu.npu_mhc_pre](torch_npu-npu_mhc_pre.md) | 基于一系列计算得到mHC(Manifold-Constrained Hyper-Connections)架构中hidden层的H<sup>res</sup>和H<sup>post</sup>投影矩阵，以及Atten层或MLP层的输入矩阵h<sup>in</sup>。 |
| [torch_npu.npu_mhc_sinkhorn](torch_npu-npu_mhc_sinkhorn.md) | 对mHC架构中的H′<sub>res</sub>矩阵（即网络中mHC层的输入数据）执行Sinkhorn迭代归一化变换，最终得到双随机矩阵H<sub>res</sub>，支持输出迭代过程中的中间归一化结果（norm_out）和求和结果（sum_out），用于反向梯度计算。 |
| [torch_npu.npu_transpose_quant_batchmatmul](torch_npu-npu_transpose_quant_batchmatmul.md) | 完成张量x1与张量x2量化的矩阵乘计算。仅支持三维的Tensor传入。Tensor支持转置，转置序列根据传入的序列进行变更。perm_x1代表张量x1的转置序列，perm_x2代表张量x2的转置序列，按转置序列重排后，第一维是batch维度，其余两维用于矩阵乘法。 |
| [torch_npu.npu_fused_linear_online_max_sum](torch_npu-npu_fused_linear_online_max_sum.md) | 词表并行场景下融合矩阵乘与交叉熵前处理算子。功能等价于Megatron的MatMul与fused_vocab_parallel_cross_entropy的实现，支持vocabulary_size维度切分融合MatMul与CELoss。本接口为通信前部分，需与npu_fused_cross_entropy_loss_with_max_sum配合使用。 |
| [torch_npu.npu_fused_cross_entropy_loss_with_max_sum](torch_npu-npu_fused_cross_entropy_loss_with_max_sum.md) | 词汇表并行场景下交叉熵计算模块的一部分，解决超大规模词汇表下的内存和计算效率问题。本接口为计算Loss与Softmax结果的部分，需配合npu_fused_linear_online_max_sum使用。在多卡场景下，需先对logits_max和sum_exp_logits执行全局通信（all-reduce），再调用本接口。 |
| [torch_npu.npu_fused_linear_cross_entropy_loss_with_max_sum_backward](torch_npu-npu_fused_linear_cross_entropy_loss_with_max_sum_backward.md) | 词表并行场景下交叉熵损失计算的梯度算子。用于计算叶子节点input和weight的梯度。需要获得npu_fused_linear_online_max_sum和npu_fused_cross_entropy_loss_with_max_sum的相关输出作为本接口输入。支持高性能模式（传入Softmax）和省显存模式（传入logits_max和sum_exp_logits）。 |
