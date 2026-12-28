# torch_npu.npu_quant_lightning_indexer

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 inference products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 inference products</term>: Supported
<!-- end id3 -->

## Function

- Description: QuantLightningIndexer is the preprocessing computation module of SparseFlashAttention (SFA) in inference scenarios. It is used to select key sparse tokens and quantize the input query and key to implement 8-bit storage and 8-bit computation for maximum benefit.

- Formulas:
    $$out = \text{Top-}k\left\{[1]_{1\times g}@\left[(W@[1]_{1\times S_{k}})\odot\text{ReLU}\left(\left(Scale_Q@Scale_K^T\right)\odot\left(Q_{index}^{INT8}@{\left(K_{index}^{INT8}\right)}^T\right)\right)\right]\right\}$$
    The main computation process is as follows:
    1. Multiply the input parameter `query` of a token ($Q_{index}^{INT8}\in\R^{g\times d}$) by the given context `key` ($K_{index}^{INT8}\in\R^{S_{k}\times d}$) to obtain the correlation.
    2. Multiply the correlation result by the dequantization coefficients `query_dequant_scale` ($Scale_Q$) and `key_dequant_scale` ($Scale_K^T$) corresponding to `query` and `key`, and filter out invalid negative correlation signals through the $ReLU$ activation function to obtain the correlation score vector of the current token and all preceding tokens.
    3. After multiplying the result by the weight coefficient `weights` ($W$), select the top $Top-k$ index values along the g direction to obtain the output $out$, which serves as the input of SparseFlashAttention.

## Prototype

```python
torch_npu.npu_quant_lightning_indexer(query, key, weights, query_dequant_scale, key_dequant_scale, query_quant_mode, key_quant_mode, *, actual_seq_lengths_query=None, actual_seq_lengths_key=None, block_table=None, layout_query='BSND', layout_key='BSND', sparse_count=2048, sparse_mode=3, pre_tokens=2**63-1, next_tokens=2**63-1,
query_dtype=None, key_dtype=None) -> Tensor
```

## Parameters
>
> [!NOTE]
>
> - Meanings of the dimensions of the parameters query, key, weights, query_dequant_scale, and key_dequant_scale: B (Batch Size) indicates the batch size of input samples, S (Sequence Length) indicates the sequence length of input samples, H (Head Size) indicates the size of the hidden layer, N (Head Num) indicates the number of heads, D (Head Dim) indicates the minimum unit size of the hidden layer and satisfies D=H/N, and T indicates the cumulative sum of the sequence lengths of input samples of all batches.
> - S1 and S2 respectively indicate the sequence lengths of the input samples of query and key, N1 and N2 respectively indicate the numbers of heads corresponding to query and key, and k indicates the number of indices selected at the end. The D value of the parameter query is equal to that of the parameter key, which is 128. T1 and T2 respectively indicate the cumulative sums of the sequence lengths of the input samples of query and key.
>
- **`query`** (`Tensor`): Required. Input index query, $Q_{index}^{INT8}\in\R^{g\times d}$ in the formula. Non-contiguous tensors are not supported. The data layout can be ND. The data type can be `torch.int8`, `torch.float8_e4m3fn`, or `torch_npu.hifloat8`. When `layout_query` is `"BSND"`, the shape of this parameter is `(B, S1, N1, D)`. When `layout_query` is `"TND"`, the shape is `(T1, N1, D)`. `N1` can be [1, 64].

- **`key`** (`Tensor`): Required. Input index key, $K_{index}^{INT8}\in\R^{S_k\times d}$ in the formula. Non-contiguous tensors are supported along axis 0 when `layout_key` is `PA_BSND`. The data layout can be `ND`. The data type can be `torch.int8`, `torch.float8_e4m3fn`, or `torch_npu.hifloat8`. When `layout_key` is `PA_BSND`, the shape must be `[block_count, block_size, N2, D]`, where `block_count` represents the total number of blocks in Paged Attention, and `block_size` represents the number of tokens in a block. The value of `block_size` must be a multiple of `16` and can be at most `1024`. When `layout_key` is `BSND`, the shape must be `[B, S2, N2, D]`. When `layout_key` is `TND`, the shape must be `[T2, N2, D]`. The value of `N2` must be `1`.

- **`weights`** (`Tensor`): Required. Weight coefficient, $W$ in the formula. Non-contiguous tensors are not supported. The data layout can be `ND`. The data type can be `torch.float16` or `torch.bfloat16`. The shape can be `[B, S1, N1]` or `[T, N1]`.

- **`query_dequant_scale`** (`Tensor`): Required. Dequantization scale $Scale_Q$ of the Index Query. Non-contiguous tensors are not supported. The data layout can be $ND$, the data type can be `torch.float16` or `torch.float32`, and the supported input shapes are [B,S1,N1] and [T,N1].

- **`key_dequant_scale`** (`Tensor`): Required. Representing the dequantization coefficient of the Index Key, $Scale_K^T$ in the formula. When `layout_key` is `PA_BSND`, non-contiguousness along axis 0 is supported, the data layout can be $ND$, and the data type can be `torch.float16` or `torch.float32`. When `layout_key` is BSND, the shape is `[B, S2, N2]`. When `layout_key` is TND, the shape is `[T2, N2]`. When `layout_key` is PA_BSND, the shape is `[block_count, block_size, N2]`, where `block_count` is the total number of blocks in Paged Attention, and `block_size` is the number of tokens in one block.

- **`query_quant_mode`** (`int`): Required. Identifies the quantization mode of the input `query`. Currently, only the Per-Token-Head quantization mode is supported, and only 0 can be passed.

- **`key_quant_mode`** (`int`): Required. Quantization mode of the input `key`. Currently, only the Per-Token-Head quantization mode is supported, and only 0 can be passed.

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.

- **`actual_seq_lengths_query`** (`Tensor`): Optional. Number of valid tokens in `query` for different batches. The data type can be `torch.int32`. If seqlen is not specified, `None` can be passed, indicating the same S length as the shape of `query`. The number of valid tokens in each batch for this input should not exceed the S dimension size of `query` and must be no less than 0. A one-dimensional tensor of length B is supported. When `layout_query` is `TND`, this input must be provided, and the number of elements in this input is used as the B value. Each element in this input indicates the total number of tokens in the current batch and all previous batches, that is, a prefix sum. Therefore, the value of a later element must be greater than or equal to that of the previous element. Negative values are not allowed.

- **`actual_seq_lengths_key`** (`Tensor`): Optional. Valid token count of `key` in different batches. The data type can be `torch.int32`. If this parameter is not specified or is set to `None`, its length is identical to the size of the `S` dimension in the shape of `key`. The valid token count for each batch must not exceed the size of the S dimension in `key` and must be greater than or equal to `0`. This parameter must be a 1D tensor of length `B`. When `layout_key` is set to `TND` or `PA_BSND`, this parameter must be provided. When `layout_key` is set to `TND`, each element indicates the prefix sum of token counts across batches, and the value of each element must be greater than or equal to that of the preceding element.

- **`block_table`** (`Tensor`): Optional. Block mapping table used for KV storage in Paged Attention. The data layout can be ND. The data type can be `torch.int32`. In Paged Attention scenarios, `block_table` must be a 2D tensor. Its first dimension must equal `B`, and its second dimension must be no less than `maxBlockNumPerSeq` (the maximum number of blocks corresponding to `actual_seq_lengths_key` across batches). The value of `block_size` must be divisible by `16`, and must be less than or equal to `1024`.

- **`layout_query`** (`str`): Optional. Data layout configuration of the input `query`. Valid values are `BSND` or `TND`. The default value is `BSND`.

- **`layout_key`** (`str`): Optional. Data layout configuration of the input `key`. Valid values are `"PA_BSND"`, `"BSND"`, or `"TND"`. The default value is `"BSND"`. In non-Paged Attention scenarios, the value of this parameter must be identical to that of `layout_query`.

- **`sparse_count`** (`int`): Optional. Number of tokens retained during the Top-K stage. The value range is [1, 2048]. The data type can be `int32`.

- **`sparse_mode`** (`int`): Optional. Mode of sparsity, supporting 0/3, with data type `int32`. When sparse_mode is 0, it represents the `defaultMask` mode. When sparse_mode is 3, it represents the mask of the `rightDownCausal` mode, corresponding to a lower-triangular scenario divided by the top-right vertex.

- **`pre_tokens`** (`int`): Optional. Used for sparse computation, indicating that attention needs to be calculated in relation to the previous few tokens. The data type can be `int64` and only the default value 2**63-1 is supported.

- **`next_tokens`** (`int`): Optional. Used for sparse computation, indicating that attention needs to be calculated in relation to the next few tokens. The data type can be `int64` and only the default value 2**63-1 is supported.

- **`query_dtype`** (`torch.dtype` or `int`): Optional. The default value is `None`, indicating the actual data type passed for the query. Supports `torch.int8`, `torch.float8_e4m3fn`, `torch_npu.hifloat8`.

- **`key_dtype`** (`torch.dtype` or `int`): Optional. The default value is `None`, indicating the actual data type passed for the key, supporting `torch.int8`, `torch.float8_e4m3fn`, `torch_npu.hifloat8`.

## Return Values

`Tensor`

Represents the output Out in the formulas. The data layout can be $ND$. The data type can be `torch.int32`. The output shape [B,S1,N2,k] or [T,N2,k] is supported.

## Constraints

- This API supports graph mode.
- This API requires the result of $W \odot Scale_Q$ to be within the representation range of `torch.float16`.
- The TopK process of this API has undefined behavior for NaN sorting.

<!-- npu="A3" id4 -->
- Atlas A3 inference products:
    - The data type of query and key can be `torch.int8`.
    - Only the data type combination `torch.float16, torch.float16, torch.float16` is supported for weights, query_dequant_scale, and key_dequant_scale.
    - When `layout_key` is PA_BSND, key and key_dequant_scale support non-contiguous 0th axis, and other axes must be contiguous.
<!-- end id4 -->
<!-- npu="950" id5 -->
- Ascend 950PR&950DT products:
    - For query, N1 supports only 8, 16, 24, 32, and 64.
    - The data type of query and key can be `torch.float8_e4m3fn`, `torch_npu.hifloat8`, or `torch.int8`.
    - When the data types of query and key are `torch.float8_e4m3fn`, the supported data types for weights, query_dequant_scale, and key_dequant_scale are `torch.bfloat16, torch.float, torch.float` or `torch.float16, torch.float16, torch.float16`.
    - When the data types of query and key are `torch_npu.hifloat8`, only the data types of weights, query_dequant_scale, and key_dequant_scale as `torch.bfloat16, torch.float, torch.float` are supported.
    - When the data type of query and key is `torch.int8`, only the data type combination `torch.float16, torch.float16, torch.float16` is supported for weights, query_dequant_scale, and key_dequant_scale.
<!-- end id5 -->

## Example

- Single-operator call

    ```python
    # Calculate the candidate position indices for sparse attention using quantized query, key, and their dequantization scales.
    import torch
    import torch_npu
    import numpy as np
    import torch.nn as nn
    import math

    n1 = 64
    n2 = 1
    d = 128
    block_size = 128
    layout_key = "PA_BSND"
    layout_query = "BSND"
    query_quant_mode = 0
    key_quant_mode = 0
    np.random.seed(0)
    # -------------
    b = 24
    t = None
    s1 = 4
    s2 = 512
    act_seq_q = None
    act_seq_k = None
    sparse_mode = 0
    sparse_count = 2048
    max_block_table_num = (s2 + block_size - 1) // block_size
    block_table = torch.tensor([range(b * max_block_table_num)], dtype = torch.int32).reshape(b, -1)
    key = torch.tensor(np.random.uniform(-128, 127, (b * max_block_table_num, block_size, n2, d))).to(torch.int8)
    key_dequant_scale = torch.tensor(np.random.uniform(0, 10, (b * max_block_table_num, block_size, n2)))
    key_dequant_scale = key_dequant_scale.to(torch.float16)
    query = torch.tensor(np.random.uniform(-128, 127, (b, s1, n1, d))).to(torch.int8)
    query_dequant_scale = torch.tensor(np.random.uniform(0, 10, (b, s1, n1))).to(torch.float16)
    weights = torch.tensor(np.random.uniform(0, 0.01, (b, s1, n1))).to(torch.float16)
    actual_seq_lengths_query = torch.tensor(np.random.uniform(s1, s1, (b))).to(torch.int32) \
                                if act_seq_q is None else torch.tensor(act_seq_q).to(torch.int32)
    actual_seq_lengths_key = torch.tensor(np.random.uniform(s2, s2, (b))).to(torch.int32) \
                                if act_seq_k is None else torch.tensor(act_seq_k).to(torch.int32)

    npu_out = torch_npu.npu_quant_lightning_indexer(query.npu(), key.npu(), weights.npu(), query_dequant_scale.npu(),
                                                    key_dequant_scale.npu(),
                                                    actual_seq_lengths_query=actual_seq_lengths_query.npu(),
                                                    actual_seq_lengths_key=actual_seq_lengths_key.npu(),
                                                    block_table=block_table.npu(),
                                                    query_quant_mode=query_quant_mode,
                                                    key_quant_mode=key_quant_mode,
                                                    layout_query=layout_query,
                                                    layout_key=layout_key, sparse_count=sparse_count,
                                                    sparse_mode=sparse_mode)
    ```

- Graph mode call

    ```python
    # Wrap the quantized indexer into a model, compile it with TorchAir, and display the candidate indices for sparse attention.
    import torch
    import torch_npu
    import numpy as np
    import torch.nn as nn
    import math
    import torchair

    n1 = 64
    n2 = 1
    d = 128
    block_size = 128
    layout_key = "PA_BSND"
    layout_query = "BSND"
    query_quant_mode = 0
    key_quant_mode = 0
    np.random.seed(0)
    # -------------
    b = 24
    t = None
    s1 = 4
    s2 = 512
    act_seq_q = None
    act_seq_k = None
    sparse_mode = 0
    sparse_count = 2048
    max_block_table_num = (s2 + block_size - 1) // block_size
    block_table = torch.tensor([range(b * max_block_table_num)], dtype = torch.int32).reshape(b, -1)
    key = torch.tensor(np.random.uniform(-128, 127, (b * max_block_table_num, block_size, n2, d))).to(torch.int8)
    key_dequant_scale = torch.tensor(np.random.uniform(0, 10, (b * max_block_table_num, block_size, n2)))
    key_dequant_scale = key_dequant_scale.to(torch.float16)
    query = torch.tensor(np.random.uniform(-128, 127, (b, s1, n1, d))).to(torch.int8)
    query_dequant_scale = torch.tensor(np.random.uniform(0, 10, (b, s1, n1))).to(torch.float16)
    weights = torch.tensor(np.random.uniform(0, 0.01, (b, s1, n1))).to(torch.float16)
    actual_seq_lengths_query = torch.tensor(np.random.uniform(s1, s1, (b))).to(torch.int32) \
                                if act_seq_q is None else torch.tensor(act_seq_q).to(torch.int32)
    actual_seq_lengths_key = torch.tensor(np.random.uniform(s2, s2, (b))).to(torch.int32) \
                                if act_seq_k is None else torch.tensor(act_seq_k).to(torch.int32)

    class LIQuantNetwork(nn.Module):
        def __init__(self):
            super(LIQuantNetwork, self).__init__()

        def forward(self, query, key, weights, query_dequant_scale, key_dequant_scale, actual_seq_lengths_query=None,
                    actual_seq_lengths_key=None, block_table=None, query_quant_mode=0, key_quant_mode=0,
                    layout_query='BSND', layout_key='BSND', sparse_count=2048, sparse_mode=3):

            out = torch_npu.npu_quant_lightning_indexer(query.npu(), key.npu(), weights.npu(), query_dequant_scale.npu(),
                                                        key_dequant_scale.npu(),
                                                        actual_seq_lengths_query=actual_seq_lengths_query.npu(),
                                                        actual_seq_lengths_key=actual_seq_lengths_key.npu(),
                                                        block_table=block_table.npu(),
                                                        query_quant_mode=query_quant_mode,
                                                        key_quant_mode=key_quant_mode,
                                                        layout_query=layout_query,
                                                        layout_key=layout_key, sparse_count=sparse_count,
                                                        sparse_mode=sparse_mode)
            return out

    from torchair.configs.compiler_config import CompilerConfig
    config = CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    torch._dynamo.reset()
    npu_mode = torch.compile(LIQuantNetwork().npu(), fullgraph=True, backend=npu_backend, dynamic=False)
    npu_out = npu_mode(query, key, weights, query_dequant_scale, key_dequant_scale,
                        actual_seq_lengths_query=actual_seq_lengths_query,
                        actual_seq_lengths_key=actual_seq_lengths_key,
                        block_table=block_table, query_quant_mode=query_quant_mode,
                        key_quant_mode=key_quant_mode, layout_query=layout_query,
                        layout_key=layout_key, sparse_count=sparse_count, sparse_mode=sparse_mode)
    ```
