# torch_npu.npu_sparse_lightning_indexer_grad_kl_loss

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->

## Function

- Description: implements the backward function of npu_lightning_indexer and fuses the loss computation. npu_lightning_indexer is used to select the Top-k items with the highest intrinsic correlation between the `query` and the `key` of Attention and store them in `sparse_indices`, reducing the Attention computation amount in long-sequence scenarios and improving training performance.

- Formulas:

    1. The formula for computing the Top-k value:
        $$
        I_{t,:}=W_{t,:}@ReLU(\tilde{q}_{t,:}@\tilde{K}_{:t,:}^\top)
        $$

        - $W_{t,:}$ is the $weights$ corresponding to the $t$-th token.
        - $\tilde{q}_{t,:}$ is the result of merging the $Q_{index}$ heads for the $t$-th token in the $G$ matrix.
        - $\tilde{K}_{:t,:}$ represents the first $t$ rows of the $K_{index}$ matrix, with all columns retained.

    2. The formula corresponding to the forward Softmax:

        $$
        p_{t,:} = \text{Softmax}(q_{t,:} @ K_{:t,:}^\top/\sqrt{d})
        $$

        - $p_{t,:}$ is the Softmax result corresponding to the $t$-th token.
        - $q_{t,:}$ is the result of concatenating the $G$ query heads for the $t$-th token of the $Q$ matrix.
        - $K_{:t,:}$ represents the first $t$ rows of the $K$ matrix, with all columns retained.

    3. npu_lightning_indexer will be trained separately, and the corresponding Loss function is:
        $$
        Loss{=}\sum_tD_{KL}(p_{t,:}||Softmax(I_{t,:}))
        $$

        Among them, $p_{t,:}$ is the target distribution, obtained by summing the main attention scores across all heads, and then applying L1 regularization after sinks correction along the context direction. $D_{KL}$ is the KL divergence, and its expression is:

        $$
        D_{KL}(a||b){=}\sum_ia_i\mathrm{log}{\left(\frac{a_i}{b_i}\right)}
        $$

    4. The gradient expression of the loss can be obtained by derivation:
        $$
        dI\mathop{{}}\nolimits_{{t,:}}=Softmax \left( I\mathop{{}}\nolimits_{{t,:}} \left) -p\mathop{{}}\nolimits_{{t,:}}\right. \right.
        $$

        The gradients of the weights, query, and key matrices can be computed using the chain rule:
        $$
        dW\mathop{{}}\nolimits_{{t,:}}=dI\mathop{{}}\nolimits_{{t,:}}\text{@} \left( ReLU \left( S\mathop{{}}\nolimits_{{t,:}} \left) \left) \mathop{{}}\nolimits^{\top}\right. \right. \right. \right.
        $$

        $$
        d\mathop{{\tilde{q}}}\nolimits_{{t,:}}=dS\mathop{{}}\nolimits_{{t,:}}@\tilde{K}\mathop{{}}\nolimits_{{:t,:}}
        $$

        $$
        d\tilde{K}\mathop{{}}\nolimits_{{:t,:}}=\left(dS\mathop{{}}\nolimits_{{t,:}} \left) \mathop{{}}\nolimits^{\top}@\tilde{q}\mathop{{}}\nolimits_{{t,:}}\right. \right.
        $$

        In the formula, $S$ is the result of the matrix multiplication of $Q_{index}$ and $K_{index}$.

## Prototype

```python
npu_sparse_lightning_indexer_grad_kl_loss(query, key, query_index, key_index, weights, sparse_indices, softmax_max, softmax_sum, scale_value, *, query_rope=None, key_rope=None, actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3, pre_tokens=2**63-1, next_tokens=2**63-1, sinks=None) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

- **`query`**(`Tensor`): Required. Query in Attention, $q_{t}$ in the formulas. The data layout can be $ND$. The data type can be `torch.bfloat16` or `torch.float16`. The shape can be $(B, S1, N1, D)$ or $(T1, N1, D)$.

- **`key`**(`Tensor`): Required. Key in Attention, $K_{t}$ in the formulas. The data layout can be $ND$. The data type can be `torch.bfloat16` or `torch.float16`. The shape can be $(B, S2, N2, D)$ or $(T2, N2, D)$.

- **`query_index`**(`Tensor`): Required. Input `query` of the forward lightning_indexer, $\tilde{q}_{t}$ in the formulas. The data layout can be $ND$. The data type can be `torch.bfloat16` or `torch.float16`. The shape can be $(B, S1, N1index, D)$ or $(T1, N1index, D)$.

- **`key_index`**(`Tensor`): Required. Input `key` of the forward lightning_indexer, $\tilde{K}_{t}$ in the formulas. The data layout can be $ND$. The data type can be `torch.bfloat16` or `torch.float16`. The shape can be $(B, S2, N2index, D)$ or $(T2, N2index, D)$.

- **`weights`**(`Tensor`): Required. Weight coefficient of lightning_indexer, $W_{t}$ in the formulas. The data layout can be $ND$. The data type can be `torch.bfloat16`, `torch.float16`, or `torch.float32`. The shape can be $(B, S1, N1index)$ or $(T1, N1index)$.

- **`sparse_indices`**(`Tensor`): Required. Token indices of the sorted `key` and `key_index`. The data layout can be $ND$. The data type can be `torch.int32`. The shape can be $(B, S1, N2index, topK)$ or $(T1, N2index, topK)$.

- **`softmax_max`** (`Tensor`): Required. Maximum value in the Attention softmax result. The data layout can be $ND$, and the data type can be `torch.bfloat16`, `torch.float16`, or `torch.float32`. Shapes supported are $(B, N2, S1, G)$, $(N2, T1, G)$. G is the number of Query heads corresponding to each KV head (N1/N2).

- **`softmax_sum`** (`Tensor`): Required. Sum of the Attention softmax results. The data layout can be $ND$, and the data type can be `torch.float32`. The shape supports $(B, N2, S1, G)$, $(N2, T1, G)$. G is the number of Query heads corresponding to each KV head (N1/N2).

- **`scale_value`**(`float`): Required. Scaling factor. The data type can be `float`.

- **`query_rope`** (`Tensor`): Optional. RoPE information of the query in the MLA structure. The data layout can be $ND$, and the data type can be `torch.bfloat16` or `torch.float16`. The shape supports $(B, S1, N1, Dr)$ and $(T1, N1, Dr)$.

- **`key_rope`** (`Tensor`): Optional. RoPE information of the key in the MLA structure. The data layout can be $ND$, and the data type can be `torch.bfloat16` or `torch.float16`. The shape supports $(B, S2, N2, Dr)$ and $(T2, N2, Dr)$.

- **`actual_seq_qlen`** (`list[int]`): Optional. Accumulated sum of sequence lengths for each $S$ in the query tensor. This parameter is required in the `TND` scenario. The data type can be `torch.int64`. The data layout can be ND. The default value is `None`.

- **`actual_seq_klen`** (`list[int]`): Optional. Accumulated sum of sequence lengths for each $S$ in the key tensor. This parameter is required in the TND scenario. The data type can be `torch.int64`. The data layout can be ND. The default value is `None`.

- **`layout`**(`str`): Optional. Identifies the data layout format of the input `query`. $BSND$ and $TND$ are supported currently. The default value is `"BSND"`.

- **`sparse_mode`** (`int`): Optional. Specifies the sparse mode. Only the default value `3` is supported, which indicates the use of the right-bottom-aligned causal mask (`rightDownCausal`).

- **`pre_tokens`**(`int`): Optional. Used for sparse computation. It indicates that Attention needs to be associated with the previous tokens for computation. The data type can be `int64`. The default value is 2^63-1.

- **`next_tokens`** (`int`): Optional. Used for sparse computation, indicating that Attention needs to calculate correlations with the next few tokens. The data type can be `int64`, and the default value is 2^63-1.

- **`sinks`**(`Tensor`): Optional. Sinks information in the attention structure. Non-contiguous tensors are not supported. The data layout can be $ND$. The data type can be `torch.float32`, and the shape is $(N1)$.

  <!-- npu="A3,910b" id4 -->
  - Atlas A2 training products/Atlas A3 training products: the optional input sinks is not supported currently. Pass the default value.
  <!-- end id4 -->

## Return Values

- **`d_query_index`**(`Tensor`): Corresponds to $d\tilde{q}_{t}$ in the formulas, indicating the gradient of `query_index`. The data type can be `torch.bfloat16` or `torch.float16`.
- **`d_key_index`**(`Tensor`): Corresponds to $d\tilde{K}_{t}$ in the formulas, indicating the gradient of `key_index`. The data type can be `torch.bfloat16` or `torch.float16`.
- **`d_weights`**(`Tensor`): Corresponds to $dW_{t}$ in the formulas, indicating the gradient of `weights`. The data type can be `torch.bfloat16`, `torch.float16`, or `torch.float32`.
- **`loss`**(`Tensor`): Corresponds to $Loss$ in the formula, representing the KL divergence loss, and the data type can be `torch.float`.

## Constraints

- The data types of the parameters query, key, query_index, and key_index must be the same.
- When the parameter weights is not `torch.float32`, the data types of the parameters query, key, query_index, key_index, and weights must be the same.
- Graph mode calls are not currently supported by this API.
- Specification constraints

  | Item | Specification | Description |
  |---------|---------------------------------------|-----------------------|
  | B       | 1–256                                 | -                     |
  | S1, S2   | S1 supports 1–8k, S2 supports 1–128k                  | S1, S2 support unequal lengths            |
  | N1 | 32, 64, 128 | - |
  | N1index | 8, 16, 32, 64 | - |
  | N2      | 1                                       | -                     |
  | N2index | 1                                     | -                     |
  | D | 512 (query/key) / 128 (query_index/key_index) | D of query and query_index can be different |
  | Dr      | 64                                    | -                     |
  | topK | 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192 | Number of indices in the last dimension of `sparse_indices` |
  | layout  | BSND/TND                              | -                     |

  <!-- npu="950" id5 -->
  - Ascend 950PR&950DT products: N1 additionally supports 48, N1index additionally supports 24, and only the (48, 24) combination is allowed, other numeric pairings are prohibited; B, S1, and S2 all support generalization.
  <!-- end id5 -->

## Example

- Single-operator call

  When constructing `weights`, use `a` and `b` to set the target interval of the normal distribution. The example takes `kk=3.0`, so that the interval covers three standard deviations on each side of the mean.

    ```python
    # Build test data according to the query and KV lengths of each sample. The TND layout concatenates the tokens of all samples along the same dimension.
    import torch
    import torch_npu
    import math

    def gen_inputs(seqlens_list_array, seqlens_list_kv_array, isTnd):
        B = 1
        NQuery = 64
        NQueryIndex = 64
        N2 = 1
        S1 = 128
        S2 = 128
        topK = 2048
        D = 512
        DIndex = 128
        DR = 64
        output_dtype = torch.float16
        q = torch.randn(B, S1, NQuery, D, dtype=output_dtype, device=torch.device('npu'))
        k = torch.randn(B, S2, N2, D, dtype=output_dtype, device=torch.device('npu'))

        q_index = torch.randn(B, S1, NQueryIndex, DIndex, dtype=output_dtype, device=torch.device('npu'))
        k_index = torch.randn(B, S2, N2, DIndex, dtype=output_dtype, device=torch.device('npu'))
        if DR != 0:
            q_rope = torch.randn(B, S1, NQuery, DR, dtype=output_dtype, device=torch.device('npu'))
            k_rope = torch.randn(B, S2, N2, DR, dtype=output_dtype, device=torch.device('npu'))
        else:
            q_rope = None
            k_rope = None
        weights = torch.randn(B, S1, NQueryIndex, dtype=output_dtype, device=torch.device('npu'))
        a = -0.05
        b = 0.05
        kk = 3.0
        scale = (b - a) / (2 * kk)
        shift = (a + b) / 2
        weights = weights * scale + shift
        if isTnd:
            sparse_indices = torch.zeros(S1, N2, topK).to(torch.int32).npu()
            tIdx = 0
            for bIdx in range(B):
                for s1Idx in range(seqlens_list_array[bIdx]):
                    s2RealSize = (int)((seqlens_list_kv_array[bIdx] - seqlens_list_array[bIdx]) + s1Idx + 1)
                    if s2RealSize <= 0:
                        s2RealSize = seqlens_list_kv_array[bIdx]

                    if s2RealSize > topK:
                        s2RealLen = topK
                    else:
                        s2RealLen = s2RealSize
                    # Handle the scenario of invalid rows of S2 and set the corresponding sparse indices to -1
                    sparse_indices[tIdx, :, 0 : s2RealLen] = (torch.randint(0, s2RealSize, (s2RealLen,)).to(torch.int32)).npu()
                    sparse_indices[tIdx, :, s2RealLen : topK] = -1
                    tIdx = tIdx + 1
            q_tnd = q.squeeze(dim=0)
            k_tnd = k.squeeze(dim=0)
            q_index_tnd = q_index.squeeze(dim=0)
            k_index_tnd = k_index.squeeze(dim=0)
            if q_rope is not None:
                q_rope_tnd = q_rope.squeeze(dim=0)
                k_rope_tnd = k_rope.squeeze(dim=0)
            else :
                q_rope_tnd = None
                k_rope_tnd = None
            weights_tnd = weights.squeeze(dim=0)

            softmax_max = torch.randn(N2, S1, NQuery, dtype=torch.float, device=torch.device('npu'))
            softmax_sum = torch.randn(N2, S1, NQuery, dtype=torch.float, device=torch.device('npu'))
            return q_tnd, k_tnd, q_index_tnd, k_index_tnd, q_rope_tnd, k_rope_tnd, weights_tnd, sparse_indices, softmax_max, softmax_sum
        else :
            sparse_indices = torch.zeros(B, S1, N2, topK).to(torch.int32).npu()
            for s1Idx in range(S1):
                s2RealSize = (int)(S2 - S1 + s1Idx + 1)
                if s2RealSize <= 0:
                    s2RealSize = S2

                if s2RealSize > topK:
                    s2RealLen = topK
                else:
                    s2RealLen = s2RealSize
                sparse_indices[:, s1Idx, 0,  0 : s2RealLen] = (torch.randint(0, s2RealSize, (s2RealLen,)).to(torch.int32)).npu()
                sparse_indices[:, s1Idx, 0,  s2RealLen : topK] = -1

            softmax_max = torch.randn(B, N2, S1, NQuery, dtype=torch.float, device=torch.device('npu'))
            softmax_sum = torch.randn(B, N2, S1, NQuery, dtype=torch.float, device=torch.device('npu'))
            return q, k, q_index, k_index, q_rope, k_rope, weights, sparse_indices, softmax_max, softmax_sum


    actual_seq_qlen = [128]
    actual_seq_kvlen = [128]
    input_layout = 'TND'
    isTnd = True
    sparse_mode = 3
    scale = 1.0 / math.sqrt(512)
    q, k, q_index, k_index, q_rope, k_rope, weights, sparse_indices, softmax_max, softmax_sum = gen_inputs(actual_seq_qlen, actual_seq_kvlen, isTnd)

    torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
           q, k, q_index, k_index, weights, sparse_indices, softmax_max, softmax_sum, scale,
           query_rope=q_rope, key_rope=k_rope, actual_seq_qlen=actual_seq_qlen,
           actual_seq_klen=actual_seq_kvlen, layout=input_layout, sparse_mode=sparse_mode,
           pre_tokens=65536, next_tokens=65536, sinks=None)
    ```
