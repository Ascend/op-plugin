# torch_npu.npu_fused_floyd_attention

## Supported Products

<!-- npu="910b" id1 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->

## Function

- Description: In the training scenario, `npu_fused_floyd_attention`, compared to the traditional Flash Attention (`npu_fusion_attention`), mainly processes the dimension (`seq`) as a batch axis when computing QK/PV attention, thereby converting the attention computation into batch matrix multiplication (`batchMatmul`).
- Formulas:

$$
\text{weights} = \text{Softmax}\left(\text{atten\_mask} + \text{scale\_value} \cdot \left(\text{einsum}(\text{query}, \text{key}_1^T) + \text{einsum}(\text{query}, \text{key}_2^T)\right)\right)
$$

$$
\text{attention\_out} = \text{einsum}(\text{weights}, \text{value}_1) + \text{einsum}(\text{weights}, \text{value}_2)
$$

## Prototype

```python
torch_npu.npu_fused_floyd_attention(query_ik, key_ij, value_ij, key_jk, value_jk, *, atten_mask=None, scale_value=1.) -> (Tensor, Tensor, Tensor)
```

## Parameters

- **`query_ik`** (`Tensor`): Required. Input tensor, $query$ in the formula. The data type can be `torch.bfloat16` or `torch.float16`. The data layout can be ND. The input shape can be [B,H,N,M,D].
- **`key_ij`** (`Tensor`): Required. Input tensor, $key_1$ in the formula, representing the relationship or feature from node i to its direct neighbor j. The data type can be `torch.bfloat16` or `torch.float16`. The data layout can be ND. The input shape can be [B,H,N,K,D].
- **`value_ij`** (`Tensor`): Required. Input tensor, $value_1$ in the formula, representing the information content from node i to its direct neighbor j. The data type can be `torch.bfloat16` or `torch.float16`. The data layout can be ND. The input shape can be [B,H,N,K,D].
- **`key_jk`** (`Tensor`): Required. Input tensor, $key_2$ in the formula, representing the relationship or feature from the direct neighbor j to pivot k. The data type can be `torch.bfloat16` or `torch.float16`. The data layout can be ND. The input shape can be [B,H,K,M,D].
- **`value_jk`** (`Tensor`): Required. Input tensor $value_2$ in the formula, representing the information content from direct neighbor j to pivot k. The data type can be `torch.bfloat16` or `torch.float16`, the data layout can be $ND$, and the input shape supports [B,H,K,M,D].
- **`atten_mask`** (`Tensor`): Optional. Input tensor, $atten\_mask$ in the formula. The data type can be `torch.bool` or `torch.uint8`. The data layout can be ND. The input shape must be [B,1,N,1,K]. A value of `1` indicates that the bit is excluded from computation. A value of `0` indicates that the bit is included in computation. The default value is `None`.
- **`scale_value`** (`float`): Optional. Scaling factor, $scale\_value$ in the formula. The data type can be `float`. The default value is `1`.

## Return Values

- **`softmax_max_out`** (`Tensor`): Output tensor, intermediate Max result of Softmax computation, used for backward computation. The data type can be `torch.float`. The output shape is [B,H,N,M,8]. The data layout can be ND.
- **`softmax_sum_out`** (`Tensor`): Output tensor, intermediate Sum result of Softmax computation, used for backward computation. The data type can be `torch.float`. The output shape is [B,H,N,M,8]. The data layout can be ND.
- **`attention_out`** (`Tensor`): Output tensor, final computation output, $attention\_out$ in the formula. The data type can be `torch.bfloat16` or `torch.float16`. The data type and shape must match those of `query_ik`. The data layout can be ND. The input shape can be `[B,H,N,M,D]`.

## Constraints

- In the data shapes, `B` is the batch size, `H` is the number of attention heads, `N`, `K`, and `M` are the axis lengths of node `i`, neighbor `j`, and pivot `k`, respectively, and `D` is the feature dimension of each head. The dimension constraints are as follows:

    B: The value range is 1–2k.

    `H`: The value ranges from 1 to 256.

    `N`: The value ranges from 16 to 1M and must be a multiple of 16.

    `M`: The value ranges from 128 to 1M and must be a multiple of 128.

    `K`: The value ranges from 128 to 1M and must be a multiple of 128.

    `D`: Only `32`, `64`, and `128` are supported.

- Axes 0, 2, and 4 of `query_ik` and `key_ij` must be identical.
- The shapes of `key_ij` and `value_ij` must be identical.
- The shapes of `key_jk` and `value_jk` must be identical.
- The shapes of `softmax_max_out` and `softmax_sum_out` must be identical.
- The data types of `query_ik`, `key_ij`, `value_ij`, `key_jk`, and `value_jk` must be identical.
- PyTorch 2.6.0 or later is supported.
- Determinism is not supported for backward computation of this API.

## Example

```python
# Construct the query, key, value of Floyd attention and its related tensors, and return the attention results along with softmax statistics.
import torch
import torch_npu
import math

def truncated_normal(mean, std, min, max, size):
    x = torch.normal(mean, std, size=size)
    x = torch.where((x < min) | (x > max), torch.tensor(0.0), x)
    return x
B, H, N, M, K, D = 1, 1, 16, 256, 256, 64
Q = truncated_normal(0.0, 1, -10, 10, (B, H, N, M, D)).to(torch.bfloat16).npu()
K1 = truncated_normal(0.0, 1, -10, 10, (B, H, N, K, D)).to(torch.bfloat16).npu()
K2 = truncated_normal(0.0, 1, -10, 10, (B, H, K, M, D)).to(torch.bfloat16).npu()
V1 = truncated_normal(0.0, 1, -10, 10, (B, H, N, K, D)).to(torch.bfloat16).npu()
V2 = truncated_normal(0.0, 1, -10, 10, (B, H, K, M, D)).to(torch.bfloat16).npu()
atten_mask = torch.randint(0, 2, [B, 1, N, 1, K]).to(torch.bool).npu()
scale = 1.0/math.sqrt(D)
x_max_npu, x_sum_npu, output_npu = torch_npu.npu_fused_floyd_attention(
    Q,
    K1,
    V1,
    K2,
    V2,
    atten_mask = atten_mask,
    scale_value = scale
)
```
