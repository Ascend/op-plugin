# torch_npu.npu_kv_rmsnorm_rope_cache_v2

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- **API function**: Fuses RMSNorm normalization, Rotary Position Embedding (RoPE) position encoding, and the ScatterUpdate operation for updating KVCache in the Multi-head Latent Attention (MLA) structure.

- **Formulas**:

  - **Input tensor `kv` splitting**: The input tensor `kv` is split into two parts, where `B` indicates the batch size and `T` indicates the sequence length. For example, when `kv` is `576`, `512` is split out for RMSNorm and `64` is split out for RoPE.

    $rms\_in \in \mathbb{R}^{B \times 1 \times T \times 512}$,$rope\_in \in \mathbb{R}^{B \times 1 \times T \times 64}$

  - **Input tensor `kv` splitting**: The input tensor `kv` is split into two parts, where `B` indicates the batch size and `T` indicates the sequence length.

    $\displaystyle y=\gamma\ \odot\ \left(\frac{rms\_in}{\sqrt{E_d[rms\_in^2]+\epsilon}}\right)$

    - $γ∈R^{512}$ is a learnable scaling parameter.
    - $E_d[·]$ indicates the mean along the last dimension where the size of the D dimension is `512`.
    - $ε$ is a small constant (such as `0.00001`) used to prevent division by zero.
    - $⊙$ indicates element-wise multiplication.

  - **RoPE**

    - Reshape and transpose: Reshape and transpose rope_in to prepare for rotation.

      $k=reshape(rope\_in, [B, 1, T, 32, 2]) \rightarrow transpose(-1, -2) \rightarrow reshape([B, 1, T, 64])$

    - Rotation operation: Apply rotary position embedding.

      $k_{embed}=k \odot cos + RotateHalf(k) \odot sin$

    - `cos` and `sin` are precomputed rotation parameters.
    - `RotateHalf(k)` moves the elements in the second half of `k` to the first half and negates them, while moving the elements in the first half to the second half and preserving their original values. Specifically, when the size of the `D` dimension is `64`.

      $RotateHalf(k)_i=-k_{i+32},\ if\ i < 32\ else\ k_{i-32}$

## Prototype

```python
torch_npu.npu_kv_rmsnorm_rope_cache_v2(kv, gamma, cos, sin, index, k_cache, ckv_cache, *, k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None, epsilon=1e-5, cache_mode='Norm', is_output_kv=False, k_cache_dtype=None, ckv_cache_dtype=None) -> (Tensor, Tensor)
```

## Parameters

- **`kv`** (`Tensor`): Required. Input feature tensor. The data type can be `torch.bfloat16` or `torch.float16`. The data layout is BNSD. It must be a 4D tensor with shape [batch_size, 1, seq_len, hidden_size], where hidden_size=rms_size (RMS)+rope_size (RoPE).
- **`gamma`** (`Tensor`): Required. Scaling parameter for RMS normalization. The data type can be `torch.bfloat16` or `torch.float16`. The data layout is ND. It must be a 1D tensor with shape [rms_size].
- **`cos`** (`Tensor`): Required. Cosine component of RoPE position encoding. The data type can be `torch.bfloat16` or `torch.float16`, data layout $ND$, required to be a 4D tensor, shape \[batch\_size, 1, seq\_len, rope\_size\].
- **`sin`** (`Tensor`): Required. Sine component of the RoPE rotary position embedding. The data type can be `torch.bfloat16` or `torch.float16`. The data layout is ND. It must be a 4D tensor with shape [batch_size, 1, seq_len, rope_size].
- **`index`** (`Tensor`): Required. Cache index tensor used to locate write positions in `k_cache` and `ckv_cache`. A value of `-1` skips the corresponding cache update. The data type can be `torch.int64`, and the data layout is $ND$. The shape and value range depend on `cache_mode`.
- **`k_cache`** (`Tensor`): Required. Stores quantized/non-quantized k vectors. Supported data types include `torch.bfloat16`, `torch.float16`, `torch.int8`, `torch_npu.hifloat8`, `torch.float8_e5m2`, `torch.float8_e4m3fn`, and the data layout is $ND$. The shape depends on `cache_mode`. Input and output share the same memory address.
- **`ckv_cache`** (`Tensor`): Required. Stores quantized/non-quantized compressed kv vectors. The data type can be `torch.bfloat16`, `torch.float16`, `torch.int8`, `torch_npu.hifloat8`, `torch.float8_e5m2`, or `torch.float8_e4m3fn`. The data layout is ND. The shape depends on `cache_mode`. The input and output reuse the same address.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.

- **`k_rope_scale`** (`Tensor`): Optional. The default value is `None`. Quantization scaling factor of the k rotary position embedding. The data type can be `torch.float32`. The data layout is ND. It must be a 1D tensor with shape [rope_size]. It is required in quantization mode.
- **`c_kv_scale`** (`Tensor`): Optional. The default value is `None`. Quantization scaling factor of the compressed kv. The data type can be `torch.float32`. The data layout is ND. It must be a 1D tensor with shape [rms_size]. It is required in quantization mode.
- **`k_rope_offset`** (`Tensor`): Optional. The default value is `None`. Quantization offset of the k rotary position embedding. The data type can be `torch.float32`. The data layout is ND. It must be a 1D tensor with shape [rope_size]. Symmetric and asymmetric quantization modes are supported. In asymmetric quantization, this parameter is required.

- **c\_kv\_offset**(`Tensor`): Optional. Default value None, specifies the quantization offset of compressed kv. The data type can be `torch.float32`, data layout $ND$, requires a 1D tensor with shape \[rms\_size\]. Supports both symmetric and asymmetric quantization modes. This parameter is required for asymmetric quantization.

- **`epsilon`** (`float`): Optional. The default value is `1e-5`. It indicates the minimum value in RMS normalization to prevent division by zero.
- **`cache_mode`** (`str`): Optional. The default value is `'Norm'`. It indicates the cache mode. The supported modes are as follows.

    | Value | Mode Name | Description |
    | --- | --- | --- |
    | Norm | KV-Cache update mode | k_cache has the shape [batch_size, 1, cache_length, rope_size], ckv_cache has the shape [batch_size, 1, cache_length, rms_size]. index has the shape [batch_size, seq_len], and the values in index represent the offset for each batch. |
    | PA/PA_BNSD | Paged Attention mode | The shape of `k_cache` is `[block_num, block_size, 1, rope_size]`, and the shape of `ckv_cache` is `[block_num, block_size, 1, rms_size]`. The shape of `index` is `[batch_size*seq_len]`, where the values inside `index` indicate the offset for each token. |
    | PA_NZ | Paged Attention mode in which the cache data layout is FRACTAL_NZ | The shape of `k_cache` is `[block_num, block_size, 1, rope_size]`, and the shape of `ckv_cache` is `[block_num, block_size, 1, rms_size]`. The shape of `index` is `[batch_size * seq_len]`, where the values inside `index` indicate the offset for each token.<br>The data layout differs in different quantization modes:<br><li>In non-quantization mode: the data layout of `k_cache` is `[block_num, rope_size//16, block_size, 1, 16]`, and the data layout of `ckv_cache` is `[block_num, rms_size//16, block_size, 1, 16]`.</li><li>In quantization mode: the data layout of `k_cache` is `[block_num, rope_size//32, block_size, 1, 32]`, and the data layout of `ckv_cache` is `[block_num, rms_size//32, block_size, 1, 32]`.</li> |
    | PA_BLK_BNSD | Special Paged Attention mode | The shape of `k_cache` is `[block_num, block_size, 1, rope_size]`, and the shape of `ckv_cache` is `[block_num, block_size, 1, rms_size]`. The shape of `index` is `[batch_size*Ceil(seq_len/block_size)]`, where the values inside `index` indicate the start offset of each block and no longer correspond to tokens one by one. |
    | PA_BLK_NZ | Special Paged Attention mode in which the cache data layout is FRACTAL_NZ | The shape of `k_cache` is `[block_num, block_size, 1, rope_size]`, and the shape of `ckv_cache` is `[block_num, block_size, 1, rms_size]`. The shape of `index` is `[batch_size * Ceil(seq_len / block_size)]`, where the values inside `index` indicate the start offset of each block and no longer correspond to tokens one by one.<br>The data layout differs in different quantization modes:<br><li>In non-quantization mode: the data layout of `k_cache` is `[block_num, rope_size//16, block_size, 1, 16]`, and the data layout of `ckv_cache` is `[block_num, rms_size//16, block_size, 1, 16]`.</li><li>In quantization mode: the data layout of `k_cache` is `[block_num, rope_size//32, block_size, 1, 32]`, and the data layout of `ckv_cache` is `[block_num, rms_size//32, block_size, 1, 32]`.</li> |

- **is\_output\_kv**(`bool`): An optional parameter indicating whether to output processed `k_embed_out` and `y_out` (unquantized raw values). The default value False means these two results are not written; `cache_mode` is only valid in \(PA/PA\_BNSD/PA\_NZ/PA\_BLK\_BNSD/PA\_BLK\_NZ\) mode. The function always returns two tensors.
- **`k_cache_dtype`** (`torch.dtype` or `int`): Optional. Specifies the data type for writing to `k_cache`. Supported types can be found under the `k_cache` entry. The default value is `None`, in which case `k_cache.dtype` is used.
- **`ckv_cache_dtype`** (`torch.dtype` or `int`): Optional. Specifies the data type for writing to `ckv_cache`. Supported types are listed in the `ckv_cache` entry. The default value is `None`, in which case `ckv_cache.dtype` is used.

## Return Values

- **k_embed_out** (`Tensor`): Only valid when `is_output_kv=True`, represents the value after RoPE processing. Required to be a 4D tensor with shape [batch_size, 1, seq_len, rope_size], with the same data type and format as the input kv.
- **y_out** (`Tensor`): Only valid when `is_output_kv=True`, represents the value after RMSNorm processing. It is required to be a 4D tensor with shape `[batch_size, 1, seq_len, rms_size]`, with the same data type and format as the input kv.

## Constraints

- This API supports single-operator mode and TorchAir graph mode.
- This API supports graph mode.
  - `batch_size`: batch size.
  - `seq_len`: sequence length.
  - `hidden_size`: length of the MLA input vector.
  - `rms_size`: length of the RMSNorm branch vector.
  - `rope_size`: length of the RoPE branch vector.
  - `cache_length`: maximum KV cache length, which is valid only in `Norm` mode.
  - `block_num`: number of blocks, which is valid only in Paged Attention mode.
  - `block_size`: block size, which is valid only in Paged Attention mode.
  - hidden_size, rms_size, and rope_size are determined by actual service scenarios and are set by users as required. rope_size must be even and must satisfy rms_size+rope_size=hidden_size.

- Quantization mode: When `k_rope_scale` and `c_kv_scale` are not empty, the dtype of `k_cache` and `ckv_cache` is `torch.int8`, `torch_npu.hifloat8`, `torch.float8_e5m2`, or `torch.float8_e4m3fn`. The last dimension of the cache shape must be 32 (Cache data layout is FRACTAL_NZ mode). `k_rope_scale` and `c_kv_scale` must both be non-empty, and `k_rope_offset` and `c_kv_offset` must both be `None` or both be non-empty.
- Non-quantization mode: When `k_rope_scale` and `c_kv_scale` are not provided, the data type of `k_cache` and `ckv_cache` is `torch.bfloat16` or `torch.float16`.
- Index mapping: When `index` is `-1`, the update is skipped. Other indices determine write positions according to the following rules:
  - `Norm`: The value range is `[-1, cache_length)`. Valid offsets within the same batch must be unique, while different batches can use the same offset.
  - `PA`/`PA_BNSD`/`PA_NZ`: The value range is `[-1, block_num * block_size)`. Each token corresponds to a global offset, and valid offsets must be unique.
  - `PA_BLK_BNSD`/`PA_BLK_NZ`: The value range is `[-1, block_num * block_size)`. Each valid index represents the start offset of a block, and the block number calculated as `index // block_size` must be unique. This mode supports only continuous cache updates.

- Shape association rules: Different `cache_mode` configurations have different shape rules.
  - Norm: The shape of k_cache is [batch_size, 1, cache_length, rope_size], the shape of ckv_cache is [batch_size, 1, cache_length, rms_size], the shape of index is [batch_size, seq_len], and cache_length>=seq_len.
  - Non-`Norm` modes (Paged Attention-related modes): The size of `block_num` must be greater than or equal to `Ceil(seq_len/block_size) * batch_size`.

## Example

- Single-operator call

    ```python
    # Perform RMSNorm and RoPE transformation on the input KV, then update k_cache and ckv_cache through the index.
    import torch
    import torch_npu
    batch_size=8
    seq_len=1
    page_num=8
    page_size=128
    input_dtype = torch.float16

    rms_size, rope_size = 512, 64
    hidden_size = rms_size + rope_size
    kv = torch.randn(batch_size, 1, seq_len, hidden_size, dtype = input_dtype).npu()
    gamma = torch.randn(rms_size, dtype = input_dtype).npu()
    cos = torch.randn(batch_size, 1, seq_len, rope_size, dtype = input_dtype).npu()
    sin = torch.randn(batch_size, 1, seq_len, rope_size, dtype = input_dtype).npu()

    k_cache = torch.ones(page_num, page_size, 1, rope_size, dtype = input_dtype).npu()
    ckv_cache = torch.ones(page_num, page_size, 1, rms_size, dtype = input_dtype).npu()
    index_shape = (batch_size * seq_len,)
    index = torch.arange(start=0, end=index_shape[0], step=1, dtype=torch.int64).npu()
    k_rope_scale = None
    c_kv_scale = None
    cache_mode="PA_BNSD"
    is_output_kv = True


    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, kv, gamma, cos, sin, index, k_cache, ckv_cache,
                    k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None,
                    epsilon=1e-05, cache_mode="Norm", is_output_kv=False):
            k_rope, c_kv = torch_npu.npu_kv_rmsnorm_rope_cache_v2(kv, gamma, cos, sin, index, k_cache, ckv_cache,
                                                                k_rope_scale=k_rope_scale,
                                                                c_kv_scale=c_kv_scale,
                                                                k_rope_offset=k_rope_offset,
                                                                c_kv_offset=c_kv_offset,
                                                                epsilon=epsilon,
                                                                cache_mode=cache_mode,
                                                                is_output_kv=is_output_kv)
            return k_rope, c_kv

    model = Model().npu()
    k_rope, c_kv = model(kv, gamma, cos, sin, index, k_cache, ckv_cache, k_rope_scale, c_kv_scale, None, None, 1e-5, cache_mode, is_output_kv)
    ```

- Graph mode call

    ```python
    # Compile the model with KV Cache updates. keep_inference_input_mutations preserves in-place modifications to input caches inside the graph.
    import torch
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig
    config = CompilerConfig()
    config.experimental_config.keep_inference_input_mutations = True
    npu_backend = tng.get_npu_backend(compiler_config=config)

    batch_size=8
    seq_len=1
    page_num=8
    page_size=128
    input_dtype = torch.float16

    rms_size, rope_size = 512, 64
    hidden_size = rms_size + rope_size
    kv = torch.randn(batch_size, 1, seq_len, hidden_size, dtype = input_dtype).npu()
    gamma = torch.randn(rms_size, dtype = input_dtype).npu()
    cos = torch.randn(batch_size, 1, seq_len, rope_size, dtype = input_dtype).npu()
    sin = torch.randn(batch_size, 1, seq_len, rope_size, dtype = input_dtype).npu()

    k_cache = torch.ones(page_num, page_size, 1, rope_size, dtype = input_dtype).npu()
    ckv_cache = torch.ones(page_num, page_size, 1, rms_size, dtype = input_dtype).npu()
    index_shape = (batch_size * seq_len,)
    index = torch.arange(start=0, end=index_shape[0], step=1, dtype=torch.int64).npu()
    k_rope_scale = None
    c_kv_scale = None
    cache_mode="PA_BNSD"
    is_output_kv = True


    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, kv, gamma, cos, sin, index, k_cache, ckv_cache,
                    k_rope_scale=None, c_kv_scale=None, k_rope_offset=None, c_kv_offset=None,
                    epsilon=1e-05, cache_mode="Norm", is_output_kv=False):
            k_rope, c_kv = torch_npu.npu_kv_rmsnorm_rope_cache_v2(kv, gamma, cos, sin, index, k_cache, ckv_cache,
                                                                  k_rope_scale=k_rope_scale,
                                                                  c_kv_scale=c_kv_scale,
                                                                  k_rope_offset=k_rope_offset,
                                                                  c_kv_offset=c_kv_offset,
                                                                  epsilon=epsilon,
                                                                  cache_mode=cache_mode,
                                                                  is_output_kv=is_output_kv)
            return k_rope, c_kv

    model = Model().npu()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    k_rope, c_kv = model(kv, gamma, cos, sin, index, k_cache, ckv_cache, k_rope_scale, c_kv_scale, None, None, 1e-5, cache_mode, is_output_kv)
    ```
