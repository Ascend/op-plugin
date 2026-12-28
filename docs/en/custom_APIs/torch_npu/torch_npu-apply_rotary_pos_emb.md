# torch_npu.npu_apply_rotary_pos_emb

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

To improve the performance of the reasoning network, the `query` and `key` operators are fused into a single path, and the result is updated in place directly during the computation of rotational position encoding.

## Prototype

```python
torch_npu.npu_apply_rotary_pos_emb(query, key,  cos, sin, *, layout='BSND', rotary_mode='half') -> (Tensor, Tensor)
```

## Parameters

- **`query`** (`Tensor`): Required. First tensor for rotary position embedding. The data type can be `torch.float32`, `torch.float16`, or `torch.bfloat16`. The data layout can be ND. The shape has 3 dimensions when `layout` is `TND`, and 4 dimensions in other `layout` scenarios.

  <!-- npu="A3,910b,310p" id5 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: Empty tensors are not supported. The last dimension (`D`) of `shape` must be `128` or `64`.
  <!-- end id5 -->
  <!-- npu="950" id6 -->
  - Ascend 950DT products: Empty tensors are supported. The last dimension (`D`) of `shape` must be less than or equal to `1024`.
  <!-- end id6 -->

- **`key`** (`Tensor`): Required. Second tensor for rotary position embedding. The data type can be `torch.float32`, `torch.float16`, or `torch.bfloat16`. The data layout can be ND. The shape has 3 dimensions when `layout` is `TND`, and 4 dimensions in other `layout` scenarios.

  <!-- npu="A3,910b,310p" id7 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: Empty tensors are not supported. The last dimension (`D`) of `shape` must be `128` or `64`.
  <!-- end id7 -->
  <!-- npu="950" id8 -->
  - Ascend 950DT products: Empty tensors are supported. The last dimension (`D`) of `shape` must be less than or equal to `1024`.
  <!-- end id8 -->

- **`cos`** (`Tensor`): Required. A tensor of cosine values for rotary positional encoding. Supported data types are `torch.bfloat16`, `torch.float16`, `torch.float32`, and the data layout can be $ND$. When `layout` is `TND`, the non-empty tensor has a shape of `[T, 1, D]`, where `T` matches the number of tokens in `query` and `key`. In other `layout` scenarios, the shape is 4-dimensional.

  <!-- npu="A3,910b,310p" id9 -->
  - Atlas inference products, Atlas A2 products, Atlas A3 products: Empty tensors are not supported. Under a four-dimensional layout, the B dimension must match the B dimension of `query` and `key`, the N dimension must be 1, and the last dimension of the shape (D) must be 128 or 64.
  <!-- end id9 -->
  <!-- npu="950" id10 -->
  - Ascend 950DT products: Empty tensors are supported. For non-empty tensors in a four-dimensional layout, the B dimension must match that of `query` and `key` or be `1`, the N dimension must be `1`, and the last dimension `D` of the shape must be less than or equal to `1024`.
  <!-- end id10 -->

- **`sin`** (`Tensor`): Required. A tensor of sine values for rotational positional encoding. Supported data types are `torch.bfloat16`, `torch.float16`, `torch.float32`, and the data layout can be $ND$. When `layout` is `TND`, the non-empty tensor has a shape of `[T, 1, D]`, where `T` matches the number of tokens in `query` and `key`. In other `layout` scenarios, the shape is 4-dimensional.

  <!-- npu="A3,910b,310p" id11 -->
  - Atlas inference products, Atlas A2 products, Atlas A3 products: Empty tensors are not supported. Under a four-dimensional layout, the B dimension must match the B dimension of `query` and `key`, the N dimension must be 1, and the last dimension of the shape (D) must be 128 or 64.
  <!-- end id11 -->
  <!-- npu="950" id12 -->
  - Ascend 950DT products: Empty tensors are supported. For non-empty tensors in a four-dimensional layout, the B dimension must match that of `query` and `key` or be `1`, the N dimension must be `1`, and the last dimension `D` of the shape must be less than or equal to `1024`.
  <!-- end id12 -->

- **`layout`** (`str`): Optional. Tensor layout format. The default value is `"BSND"`. `BSND`, `SBND`, `BNSD`, and `TND` correspond to `[B, S, N, D]`, `[S, B, N, D]`, `[B, N, S, D]`, and `[T, N, D]`, respectively. `B` is the batch size, `S` is the sequence length, `N` is the number of attention heads, `D` is the head dimension, and `T` is the number of tokens after merging the batch and sequence dimensions.

  <!-- npu="A3,910b,310p" id13 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: 4D tensors in `BSND` layout and 3D tensors in `TND` layout are supported.
  <!-- end id13 -->
  <!-- npu="950" id14 -->
  - Ascend 950DT products: 4D tensors in `BSND`, `SBND`, and `BNSD` layouts and 3D tensors in `TND` layout are supported.
  <!-- end id14 -->

- **`rotary_mode`** (`str`): Optional. Specifies the pairing method for the last dimension. The default value is `"half"`.
  - `"half"`: Pairs corresponding positions in the first and second halves.
  - `"quarter"`: Divides the last dimension into four equal segments and pairs the first with the second segment and the third with the fourth segment.
  - `"interleave"`: Pairs each pair of adjacent positions.

  <!-- npu="A3,910b,310p" id15 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: The `"half"` mode is supported.
  <!-- end id15 -->
  <!-- npu="950" id16 -->
  - Ascend 950DT products: `"half"`, `"interleave"`, and `"quarter"` modes are supported.
  <!-- end id16 -->

## Return Values

- **`query_out`** (`Tensor`): `query` tensor after the in-place update.
- **`key_out`** (`Tensor`): `key` tensor after the in-place update.

## Constraints

<!-- npu="A3,910b,310p" id17 -->
- Atlas inference products, Atlas A2 products, and Atlas A3 products:
  - When `layout` is "BSND", the first two dimensions (B, S) of the input shapes for `query`, `key`, `cos`, and `sin` must be equal. When `layout` is "TND", the first dimension (T) must be equal.
  - The last dimension (D) of the input shapes for `query` and `key` must match, and the last dimension (D) of the input shapes for `cos` and `sin` must match.
  - The input tensors `query`, `key`, `cos`, and `sin` must have the same data type.
  - When `layout` is `BSND`, the shape of the input `query` is represented as `(q_b, q_s, q_n, q_d)`, the shape of `key` is `(q_b, q_s, k_n, q_d)`, and the shape of `cos` and `sin` is `(q_b, q_s, 1, cos_d)`, where `b` stands for `batch_size`, `s` for `seq_length`, `n` for `head_num`, and `d` for `head_dim`. When `layout` is `TND`, the shape of the input `query` is represented as `(q_t, q_n, q_d)`, the shape of `key` is `(q_t, k_n, q_d)`, and the shape of `cos` and `sin` is `(q_t, 1, cos_d)`, where `t` represents the merged `b` and `s` axes, `n` stands for `head_num`, and `d` for `head_dim`.
<!-- end id17 -->
<!-- npu="950" id18 -->
- Ascend 950DT products:
  - For any `layout`, the dimensions of `query` and `key` must match except for the N dimension. The last dimension (D) of the input shapes for `query` and `key` must match. The last dimension (D) of the input shapes for `cos` and `sin` must match, and must be less than or equal to the last dimension (D) of the input shapes for `query` and `key`.
  - The input tensors `query`, `key`, `cos`, and `sin` must have the same data type.
  - When `rotary_mode` is `"half"` or `"interleave"`, the last dimension of the input shape must be divisible by 2. When `rotary_mode` is `"quarter"`, the last dimension of the input shape must be divisible by 4.
<!-- end id18 -->
<!-- npu="310p" id19 -->
- `torch.bfloat16` is not supported on Atlas inference products.
<!-- end id19 -->

## Example

```python
import torch
import torch_npu

def test_npu_apply_rotary_pos_emb():

    # Fixed parameters
    batch = 1
    seq_len = 64
    num_heads = 8
    head_dim = 64

    # Create input data.
    query = torch.randn(batch, seq_len, num_heads, head_dim, dtype=torch.float16).npu()
    key = torch.randn(batch, seq_len, num_heads, head_dim, dtype=torch.float16).npu()
    cos = torch.randn(batch, seq_len, 1, head_dim, dtype=torch.float16).npu()
    sin = torch.randn(batch, seq_len, 1, head_dim, dtype=torch.float16).npu()

    # Call the npu_apply_rotary_pos_emb API.
    q_out, k_out = torch_npu.npu_apply_rotary_pos_emb(
        query, key, cos, sin,
        layout="BSND",
        rotary_mode="half"
    )

    print("API: npu_apply_rotary_pos_emb test passed!")
    print(f"Output query: {q_out}")
    print(f"Output key: {k_out}")

if __name__ == "__main__":
    test_npu_apply_rotary_pos_emb()
```
