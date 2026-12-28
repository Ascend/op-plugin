# torch_npu.npu_gather_pa_kv_cache

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->

## Function

- **API function**: Gathers the key and value of each token from the paged KV cache and writes them into the target `key` and `value` tensors. It is the inverse of `torch_npu.npu_scatter_pa_kv_cache`: instead of updating the cache at given slots, it reads the cache back through `block_tables` and `seq_lens`.

- **Input and output scenario (Norm mode)**:

    ```python
    key_cache: [num_blocks, block_size, num_heads, head_size_k]
    value_cache: [num_blocks, block_size, num_heads, head_size_v]
    block_tables: [batch, max_num_blocks]
    seq_lens: [batch]
    key: [total_tokens, num_heads, head_size_k]
    value: [total_tokens, num_heads, head_size_v]
    ```

    `key` and `value` are written in place, and the output is always in ND format. `total_tokens` equals the sum of `seq_lens` (when `is_seq_lens_cumsum=False`) or `seq_lens[-1]` (when `is_seq_lens_cumsum=True`).

- **Input and output scenario (PA_NZ mode, Ascend 950PR&950DT products only)**:

    ```python
    key_cache: [num_blocks, num_heads * head_size_k // last_dim_k, block_size, last_dim_k]  # FRACTAL_NZ layout
    value_cache: [num_blocks, num_heads * head_size_v // last_dim_v, block_size, last_dim_v]  # FRACTAL_NZ layout
    # last_dim_k/last_dim_v is the 32B-aligned intra-block dimension: 16 for float16/bfloat16, 32 for int8/FP8
    block_tables: [batch, max_num_blocks]
    seq_lens: [batch]
    key: [total_tokens, num_heads * head_size_k]  # ND format, 2D
    value: [total_tokens, num_heads * head_size_v]  # ND format, 2D
    ```

## Prototype

```python
torch_npu.npu_gather_pa_kv_cache(key_cache, value_cache, block_tables, seq_lens, key, value, *, seq_offset = None, is_seq_lens_cumsum = False) -> ()
```

## Parameters

- **`key_cache`** (`Tensor`): Required. The paged key cache to read from. 4D is supported. Atlas A2/A3 products support only ND layout (Norm mode), with data types `torch.int8`, `torch.float16`, `torch.bfloat16`. Ascend 950PR&950DT products support both ND layout (Norm mode) and `FRACTAL_NZ` layout (PA_NZ mode), with data types `torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.int8`, `torch.uint8`, `torch.int16`, `torch.uint16`, `torch.int32`, `torch.uint32`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`.
- **`value_cache`** (`Tensor`): Required. The paged value cache to read from. In Norm mode, the shape and layout must be consistent with `key_cache` except for the last dimension (`head_size_v` can differ from `head_size_k`); in PA_NZ mode, `num_blocks` and `block_size` must match `key_cache`, while dim 1 and dim 3 vary with `head_size_v` and the data type. The data type constraints are the same as `key_cache`; Ascend 950PR&950DT products also support the mixed-type combination of `key_cache` as `torch.float8_e4m3fn` and `value_cache` as `torch.float16` or `torch.bfloat16`.
- **`block_tables`** (`Tensor`): Required. The physical block id of each block for every sequence, with shape `[batch, max_num_blocks]`. Atlas A2/A3 products support `torch.int32`; Ascend 950PR&950DT products support `torch.int32` and `torch.int64`.
- **`seq_lens`** (`Tensor`): Required. The number of valid tokens of each sequence. By default (`is_seq_lens_cumsum=False`), the shape is `[batch]` and `total_tokens = sum(seq_lens)`; when `is_seq_lens_cumsum=True`, a cumulative-length tensor starting with 0 is passed, with shape `[batch + 1]` and `total_tokens = seq_lens[-1]`. The data type is the same as that of `block_tables`.
- **`key`** (`Tensor`): Required. The destination tensor for the gathered key, updated in place, always in ND format. In Norm mode, the shape is `[total_tokens, num_heads, head_size_k]`; in PA_NZ mode, the shape is `[total_tokens, num_heads * head_size_k]`. The data type is the same as `key_cache`. The data size per token must not exceed 148 KB.
- **`value`** (`Tensor`): Required. The destination tensor for the gathered value, updated in place, always in ND format. In Norm mode, the shape is `[total_tokens, num_heads, head_size_v]`; in PA_NZ mode, the shape is `[total_tokens, num_heads * head_size_v]`. The data type is the same as `value_cache`. The data size per token must not exceed 148 KB.
- `*`: Variables before it are position-dependent and must be passed in order; variables after it are optional parameters and are order-independent. They must be assigned using key-value pairs, and default values are used if they are not assigned.
- **`seq_offset`** (`Tensor`): Optional. The `i`-th sequence starts reading from column `seq_offset[i] // block_size` of `block_tables`, with shape `[batch]`. The data type is the same as that of `block_tables`. The default value is `None` (starting from column 0).
- **`is_seq_lens_cumsum`** (`bool`): Optional. Whether `seq_lens` is stored as a cumulative sum. When `True`, `seq_lens` is a `[batch + 1]` cumulative tensor starting with 0, and the per-sequence length is derived as the difference between adjacent entries, with `total_tokens = seq_lens[-1]`. The default value is `False`.

## Return Values

No return value. `key` and `value` are updated in place. A functional variant `torch_npu.npu_gather_pa_kv_cache_functional` is also provided, which clones `key` and `value` first and returns them as `(key, value)`.

## Constraints

- This API is the inverse of `torch_npu.npu_scatter_pa_kv_cache` and shares the same paged KV cache layout.
- The data type of `key` must match `key_cache`, and the data type of `value` must match `value_cache`. Atlas A2/A3 products require both caches to have the same data type; Ascend 950PR&950DT products also support the combination of `key_cache` as `torch.float8_e4m3fn` and `value_cache` as `torch.float16` or `torch.bfloat16`.
- The data types of `block_tables`, `seq_lens` and `seq_offset` must be the same.
- The first dimension of `key` and `value` (`total_tokens`) must equal the sum of the per-sequence valid token counts derived from `seq_lens`.
- `block_tables` must cover all blocks to be read for each sequence, with block ids in the range `[0, num_blocks)`. On Ascend 950PR&950DT products, positions beyond the table width or with out-of-range block ids are filled with zeros; on Atlas A2/A3 products, the caller must provide valid block ids and sufficient table width.

## Examples

Single-operator call

```python
import torch
import torch_npu

num_blocks, block_size, num_heads, head_size = 4, 2, 1, 8
torch.manual_seed(0)
key_cache = torch.randn(num_blocks, block_size, num_heads, head_size, dtype=torch.float16).npu()
value_cache = torch.randn(num_blocks, block_size, num_heads, head_size, dtype=torch.float16).npu()
block_tables = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32).npu()
seq_lens = torch.tensor([2, 2], dtype=torch.int32).npu()
key = torch.zeros(4, num_heads, head_size, dtype=torch.float16).npu()
value = torch.zeros(4, num_heads, head_size, dtype=torch.float16).npu()
torch_npu.npu_gather_pa_kv_cache(key_cache, value_cache, block_tables, seq_lens, key, value)
torch.npu.synchronize()
torch.testing.assert_close(key, key_cache[:2].reshape_as(key))
torch.testing.assert_close(value, value_cache[:2].reshape_as(value))
```
