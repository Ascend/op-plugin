# torch_npu.npu_dense_lightning_indexer_softmax_lse

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->

## Function

- Description: prerequisite API of `npu_dense_lightning_indexer_grad_kl_loss`. It reduces the memory usage of the API by computing the Softmax maximum and sum of the Lightning Indexer component in advance.

- Formulas:

$$
res=\text{AttentionMask}\left(\text{ReduceSum}\left(W\odot\text{ReLU}\left(\tilde{Q}@\tilde{K}^T\right)\right)\right)
$$

$$
maxIndex=\text{max}\left(res\right)
$$

$$
sumIndex=\text{ReduceSum}\left(\text{exp}\left(res-maxIndex\right)\right)
$$

$maxIndex$ and $sumIndex$ are passed as outputs to the API `npu_dense_lightning_indexer_grad_kl_loss` and used as inputs for calculating Softmax.

## Prototype

```python
npu_dense_lightning_indexer_softmax_lse(query_index, key_index, weights, *, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=2**63-1, next_tokens=2**63-1) -> (Tensor, Tensor)
```

## Parameters

- **`query_index`** (`Tensor`): Required. Forward input query of the Lightning Indexer, $\tilde{Q}$ in the formula. The data layout can be $ND$, and the data type can be `torch.bfloat16` or `torch.float16`. The shapes supported are $(B, S1, N1index, D)$ and $(T1, N1index, D)$. Here, B represents the batch size, S1 represents the length of the query sequence, T1 represents the number of merged query tokens, N1index represents the number of index heads, and D represents the feature dimension of each head.

- **`key_index`** (`Tensor`): Required. Forward input key of the Lightning Indexer, $\tilde{K}$ in the formula. The data layout can be ND. The data type can be `torch.bfloat16` or `torch.float16`. The shape can be `(B, S2, N2index, D)` or `(T2, N2index, D)`.

- **`weights`** (`Tensor`): Required. Weight coefficients of the Lightning Indexer, $W$ in the formula. The data layout can be ND. The data type can be `torch.bfloat16`, `torch.float16`, or `torch.float32`. The shape can be `(B, S1, N1index)` or `(T1, N1index)`.

- **`actual_seq_qlen`** (`list[int]`): Optional. Accumulated sum of sequence lengths for each $S$ in the query tensor. This parameter is required in the `TND` scenario. The data type can be `torch.int64`. The data layout can be ND. The default value is `None`.

- **`actual_seq_klen`** (`list[int]`): Optional. Accumulated sum of sequence lengths for each $S$ in the key tensor. This parameter is required in the TND scenario. The data type can be `torch.int64`. The data layout can be ND. The default value is `None`.

- **`layout`** (`str`): Optional. Data layout format of the input `query_index`. Valid values are `BSND` or `TND`. The default value is `BSND`.

- **`sparse_mode`** (`int`): Optional. Sparse mode. The data type can be `int32`, and the default value is `3`. Currently, only mode `3` is supported, which uses a right-bottom aligned causal mask (`rightDownCausal`).

- **`pre_tokens`** (`int`): Optional. Number of preceding tokens to associate in attention computation for sparse computation. The data type can be `int64`. The default value is $2^{63}-1$.

- **`next_tokens`** (`int`): Optional. Number of subsequent tokens to associate in attention computation for sparse computation. The data type can be `int64`. The default value is $2^{63}-1$.

## Return Values

The two returned tensors have the same shape. When `layout` is `BSND`, the shape is `(B, N2index, S1)`; when `layout` is `TND`, the shape is `(N2index, T1)`.

- **`softmax_max_index`**(`Tensor`): Maximum value used in the softmax calculation, $maxIndex$ in the formula. The data layout can be $ND$, and the data type can be `torch.float32`.
- **`softmax_sum_index`**(`Tensor`): Sum used in the softmax calculation, $sumIndex$ in the formula. The data layout can be $ND$, and the data type can be `torch.float32`.

## Constraints

- The data types of the parameters query_index and key_index must be the same.
- When the parameter weights is not `torch.float32`, the data types of the parameters query_index, key_index, and weights must be the same.
- Shape value constraints

| Item | Specification | Description |
|-----------|------------|-----------------|
| B         | 1–256      | -               |
| S1, S2 | 1 to 128K | S1 and S2 can have different lengths. When `layout` is BSND, S1 <= S2. When `layout` is TND, the `actual_seq_qlen` value must be less than or equal to the `actual_seq_klen` value at the same index position, and S1 <= S2 at the same index position. |
| N1index | 8, 16, 32, 64 | - |
| N2index   | 1          | -               |
| D         | 128        | -               |

## Example

- Single-operator call

    ```python
    # gen_inputs constructs the query, key, and weights for the indexer. The API outputs the maximum value of softmax and the sum of exponentials required for subsequent calculations.
    import torch
    import torch_npu

    def gen_inputs(isTnd=False):
        B = 20
        N1 = 32
        N2 = 1
        S1 = 511
        S2 = 2049
        D = 128

        output_dtype = torch.float16
        query_index = torch.randn(B, S1, N1, D, dtype=output_dtype, device=torch.device('npu'))
        key_index = torch.randn(B, S2, N2, D, dtype=output_dtype, device=torch.device('npu'))
        weights = torch.randn(B, S1, N1, dtype=output_dtype, device=torch.device('npu'))
        if isTnd:
            query_index = query_index.reshape(B*S1, N1, D)
            key_index = key_index.reshape(B*S2, N2, D)
            weights = weights.reshape(B*S1, N1)
            layout = 'TND'
            actual_seq_qlen = [S1*(i+1) for i in range(B)]
            actual_seq_klen = [S2*(i+1) for i in range(B)]
        else :
            layout = 'BSND'
            actual_seq_qlen = None
            actual_seq_klen = None

        sparse_mode = 3
        pre_tokens = torch.iinfo(torch.int64).max
        next_tokens = torch.iinfo(torch.int64).max

        return query_index, key_index, weights, actual_seq_qlen, actual_seq_klen, layout, sparse_mode, pre_tokens, next_tokens

    query_index, key_index, weights, actual_seq_qlen, actual_seq_klen, layout, sparse_mode, pre_tokens, next_tokens = gen_inputs(isTnd=False)
    softmax_max_index, softmax_sum_index = torch_npu.npu_dense_lightning_indexer_softmax_lse(
        query_index, 
        key_index, 
        weights, 
        actual_seq_qlen=actual_seq_qlen, 
        actual_seq_klen=actual_seq_klen, 
        layout=layout, 
        sparse_mode=sparse_mode,
        pre_tokens=pre_tokens,
        next_tokens=next_tokens)
    ```
