# （beta）torch_npu.npu_multi_head_attention

> [!NOTICE]  
> 该接口已废弃，底层算子Kernel实现不再维护，性能、精度等指标无法保障，不建议使用该接口。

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

实现Transformer模块中的MultiHeadAttention计算逻辑。

## 函数原型

```python
torch_npu.npu_multi_head_attention(query, key, value, query_weight, key_weight, value_weight, attn_mask, out_proj_weight, query_bias, key_bias, value_bias, out_proj_bias, dropout_mask, attn_head_num, attn_dim_per_head, src_len, tgt_len, dropout_prob, softmax_use_float) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)
```

## 参数说明

下文的E为`attn_head_num * attn_dim_per_head`，batch为批大小。

- **query**（`Tensor`）：必选参数，形状为 (batch × tgt_len, attn_head_num × attn_dim_per_head)。仅支持`torch.float16`。
- **key**（`Tensor`）：必选参数，形状为 (batch × src_len, attn_head_num × attn_dim_per_head)。仅支持`torch.float16`。
- **value**（`Tensor`）：必选参数，形状为 (batch × src_len, attn_head_num × attn_dim_per_head)。仅支持`torch.float16`。
- **query_weight**（`Tensor`）：必选参数，查询投影权重，形状为 (E, E)。仅支持`torch.float16`。
- **key_weight**（`Tensor`）：必选参数，键投影权重，形状为 (E, E)。仅支持`torch.float16`。
- **value_weight**（`Tensor`）：必选参数，值投影权重，形状为 (E, E)。仅支持`torch.float16`。
- **attn_mask**（`Tensor`）：必选参数，形状为 (batch, attn_head_num, tgt_len, src_len) 的注意力掩码。仅支持`torch.float16`。
- **out_proj_weight**（`Tensor`）：必选参数，输出投影权重，形状为 (E, E)。仅支持`torch.float16`。
- **query_bias**（`Tensor`）：查询投影偏置。允许传None，传入张量时其形状为 (E,)。仅支持`torch.float16`。
- **key_bias**（`Tensor`）：键投影偏置。允许传None，传入张量时其形状为 (E,)。仅支持`torch.float16`。
- **value_bias**（`Tensor`）：值投影偏置。允许传None，传入张量时其形状为 (E,)。仅支持`torch.float16`。
- **out_proj_bias**（`Tensor`）：输出投影偏置。允许传None，传入张量时其形状为 (E,)。仅支持`torch.float16`。
- **dropout_mask**（`Tensor`）：仅支持`torch.float16`。
- **attn_head_num**（`int`）：必选参数，注意力头数量。
- **attn_dim_per_head**（`int`）：必选参数，每个注意力头的特征维度。
- **src_len**（`int`）：必选参数，源序列长度。
- **tgt_len**（`int`）：必选参数，目标序列长度。
- **dropout_prob**（`float`）：必选参数，注意力权重的丢弃概率。常规推理取`0`。
- **softmax_use_float**（`bool`）：必选参数，是否以float32精度计算softmax。

## 返回值说明

- **y**（`Tensor`）：经输出投影的注意力结果，形状为`(batch * tgt_len, E)`，数据类型为`torch.float16`。
- **dropout_mask**（`Tensor`）：按位打包的dropout掩码，形状为`(batch * attn_head_num * tgt_len * src_len // 8,)`，数据类型为`torch.uint8`。
- **query_res**（`Tensor`）：query投影后的分头张量，形状为`(batch, attn_head_num, tgt_len, attn_dim_per_head)`，数据类型为`torch.float16`。
- **key_res**（`Tensor`）：key投影后的分头张量，形状为`(batch, attn_head_num, src_len, attn_dim_per_head)`，数据类型为`torch.float16`。
- **value_res**（`Tensor`）：value投影后的分头张量，形状和数据类型与`key_res`相同。
- **attn_scores**（`Tensor`）：注意力分数的中间结果，形状为`(batch, attn_head_num, tgt_len, src_len)`。`softmax_use_float=True`时数据类型为`torch.float32`，否则为`torch.float16`。
- **attn_res**（`Tensor`）：注意力权重的中间结果，形状与`attn_scores`相同，数据类型为`torch.float16`。
- **context**（`Tensor`）：输出投影前的注意力上下文，形状为`(batch * tgt_len, E)`，数据类型为`torch.float16`。

## 约束说明

`attn_head_num`：需16整数倍对齐。
`attn_dim_per_head`：需16整数倍对齐。
`src_len`：需16整数倍对齐。
`tgt_len`：需16整数倍对齐。

## 调用示例

以8个样本、16个注意力头的张量演示一次前向计算。示例使用相同的源序列和目标序列长度，每个注意力头包含64维。主要输出为投影后的注意力结果，其他返回值的含义见上文。

```python
import torch
import torch_npu
import numpy as np
 
batch = 8
attn_head_num = 16
attn_dim_per_head = 64
src_len = 64
tgt_len = 64
dropout_prob = 0.0
softmax_use_float = True
 
weight_col = attn_head_num * attn_dim_per_head
query = torch.from_numpy(np.random.uniform(-1, 1, (batch * tgt_len, weight_col)).astype("float16")).npu()
key = torch.from_numpy(np.random.uniform(-1, 1, (batch * src_len, weight_col)).astype("float16")).npu()
value = torch.from_numpy(np.random.uniform(-1, 1, (batch * src_len, weight_col)).astype("float16")).npu()
query_weight = torch.from_numpy(np.random.uniform(-1, 1, (weight_col, weight_col)).astype("float16")).npu()
key_weight = torch.from_numpy(np.random.uniform(-1, 1, (weight_col, weight_col)).astype("float16")).npu()
value_weight = torch.from_numpy(np.random.uniform(-1, 1, (weight_col, weight_col)).astype("float16")).npu()
out_proj_weight = torch.from_numpy(np.random.uniform(-1, 1, (weight_col, weight_col)).astype("float16")).npu()
attn_mask = torch.from_numpy(np.random.uniform(-1, 1, (batch, attn_head_num, tgt_len, src_len)).astype("float16")).npu()
query_bias = torch.from_numpy(np.random.uniform(-1, 1, (weight_col,)).astype("float16")).npu()
key_bias = torch.from_numpy(np.random.uniform(-1, 1, (weight_col,)).astype("float16")).npu()
value_bias = torch.from_numpy(np.random.uniform(-1, 1, (weight_col,)).astype("float16")).npu()
out_proj_bias = torch.from_numpy(np.random.uniform(-1, 1, (weight_col,)).astype("float16")).npu()
dropout_mask = torch.from_numpy(np.random.uniform(-1, 1, (weight_col,)).astype("float16")).npu()
            
npu_result, npu_dropout_mask, npu_query_res, npu_key_res, npu_value_res, npu_attn_scores, npu_attn_res, npu_context = torch_npu.npu_multi_head_attention (query, key, value, query_weight, key_weight, value_weight, attn_mask, out_proj_weight, query_bias, key_bias, value_bias, out_proj_bias,  dropout_mask, attn_head_num, attn_dim_per_head, src_len, tgt_len, dropout_prob, softmax_use_float)
 
print(npu_result)
 
 
 
```

一次运行的输出：

```text
tensor([[ 623.5000,   75.5000,  307.0000,  ...,   25.3125, -418.7500,
           35.9688],
        [-254.2500, -165.6250,  176.2500,  ...,   87.3750,   78.0000,
           65.2500],
        [ 233.2500,  207.3750,  324.7500,  ...,   38.6250, -264.2500,
          153.7500],
        ...,
        [-110.2500,  -92.5000,  -74.0625,  ...,  -68.0625,  195.6250,
         -157.6250],
        [ 300.0000, -184.6250,   -6.0039,  ...,  -15.7969, -299.0000,
          -93.1875],
        [  -2.5996,   36.8750,  100.0625,  ...,  112.7500,  202.0000,
         -166.3750]], device='npu:0', dtype=torch.float16)
```
