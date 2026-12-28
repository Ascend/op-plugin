# (beta) torch_npu.npu_multi_head_attention

> [!NOTICE]  
> This API has been deprecated. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Implements the computation logic of MultiHeadAttention in the Transformer module.

## Prototype

```python
torch_npu.npu_multi_head_attention(query, key, value, query_weight, key_weight, value_weight, attn_mask, out_proj_weight, query_bias, key_bias, value_bias, out_proj_bias, dropout_mask, attn_head_num, attn_dim_per_head, src_len, tgt_len, dropout_prob, softmax_use_float) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)
```

## Parameters

In the following, E is `attn_head_num * attn_dim_per_head`, and batch is the batch size.

- **`query`** (`Tensor`): Required. The shape is `(batch × tgt_len, attn_head_num × attn_dim_per_head)`. Only `torch.float16` is supported.
- **`key`** (`Tensor`): Required. The shape is `(batch × src_len, attn_head_num × attn_dim_per_head)`. Only `torch.float16` is supported.
- **`value`** (`Tensor`): Required. The shape is `(batch × src_len, attn_head_num × attn_dim_per_head)`. Only `torch.float16` is supported.
- **`query_weight`** (`Tensor`): Required. Query projection weight. The shape is `(E, E)`. Only `torch.float16` is supported.
- **`key_weight`** (`Tensor`): Required. Key projection weight. The shape is `(E, E)`. Only `torch.float16` is supported.
- **`value_weight`** (`Tensor`): Required. Value projection weight. The shape is `(E, E)`. Only `torch.float16` is supported.
- **`attn_mask`** (`Tensor`): Required. Attention mask. The shape is `(batch, attn_head_num, tgt_len, src_len)`. Only `torch.float16` is supported.
- **`out_proj_weight`** (`Tensor`): Required. Output projection weight. The shape is `(E, E)`. Only `torch.float16` is supported.
- **query_bias** (`Tensor`): Query projection bias. Can be None. When a tensor is provided, its shape is (E,). Only `torch.float16` is supported.
- **key_bias** (`Tensor`): Key projection bias. Can be None. If a tensor is provided, its shape should be (E,). Only `torch.float16` is supported.
- **value_bias** (`Tensor`): Value projection bias. Can be None. When a tensor is provided, its shape should be (E,). Only `torch.float16` is supported.
- **out_proj_bias** (`Tensor`): Output projection bias. Can be None. If a tensor is provided, its shape should be (E,). Only `torch.float16` is supported.
- **dropout_mask** (`Tensor`): Only supports `torch.float16`.
- **`attn_head_num`** (`int`): Required. Number of attention heads.
- **`attn_dim_per_head`** (`int`): Required. Feature dimension of each attention head.
- **`src_len`** (`int`): Required. Source sequence length.
- **`tgt_len`** (`int`): Required. Target sequence length.
- **`dropout_prob`** (`float`): Required. The dropout probability of attention weights. Use `0` for regular inference.
- **`softmax_use_float`** (`bool`): Required. Specifies whether to compute softmax in float32 precision.

## Return Values

- **`y`** (`Tensor`): Attention output after output projection, with shape `(batch * tgt_len, E)` and data type `torch.float16`.
- **`dropout_mask`** (`Tensor`): Bit-packed dropout mask with shape `(batch * attn_head_num * tgt_len * src_len // 8,)` and data type `torch.uint8`.
- **`query_res`** (`Tensor`): Query tensor after projection and head splitting, with shape `(batch, attn_head_num, tgt_len, attn_dim_per_head)` and data type `torch.float16`.
- **`key_res`** (`Tensor`): Key tensor after projection and head splitting, with shape `(batch, attn_head_num, src_len, attn_dim_per_head)` and data type `torch.float16`.
- **`value_res`** (`Tensor`): Value tensor after projection and head splitting, with the same shape and data type as `key_res`.
- **`attn_scores`** (`Tensor`): Intermediate result of attention scores, with shape `(batch, attn_head_num, tgt_len, src_len)`. When `softmax_use_float=True`, the data type is `torch.float32`; otherwise, it is `torch.float16`.
- **`attn_res`** (`Tensor`): Intermediate result of attention weights, with the same shape as `attn_scores` and data type `torch.float16`.
- **`context`** (`Tensor`): Attention context before output projection, with shape `(batch * tgt_len, E)` and data type `torch.float16`.

## Constraints

`attn_head_num`: Must be aligned to a multiple of 16.
`attn_dim_per_head`: must be aligned to a multiple of 16.
`src_len`: Needs to be aligned to a multiple of 16.
`tgt_len`: Must be aligned to multiples of 16.

## Example

Demonstrate a forward pass with a tensor of 8 samples and 16 attention heads. The example uses the same source and target sequence lengths, with each attention head containing 64 dimensions. The main output is the projected attention result, and the meanings of the other returned values are described above.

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

Output of one run:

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
