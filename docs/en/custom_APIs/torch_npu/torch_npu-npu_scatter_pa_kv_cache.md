# torch_npu.npu_scatter_pa_kv_cache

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

- **API function**: Updates the key and value at the specified position in the KvCache.

- **Supported input and output scenarios**:

    - Scenario 1:

        ```python
        key: [batch *seq_len, num_head, k_head_size]
        value: [batch *seq_len, num_head, v_head_size]
        key_cache: [num_blocks, num_head * k_head_size // last_dim_k, block_size, last_dim_k]
        value_cache: [num_blocks, num_head * v_head_size // last_dim_k, block_size, last_dim_k]
        slot_mapping: [batch *seq_len]
        ```   

        `k_head_size` and `v_head_size` can be different or the same.

    - Scenario 2 (Only applicable to Ascend 950PR&950DT products):

        ```python    
        key: [batch, seq_len, num_head, k_head_size]
        value: [batch, seq_len, num_head, v_head_size]
        key_cache: [num_blocks, block_size, 1, k_head_size]
        value_cache: [num_blocks, block_size, 1, v_head_size]
        slot_mapping: [batch, num_head]
        compress_lens: [batch, num_head]
        seq_lens: [batch]
        compress_seq_offsets: [batch * num_head]
        ```    

    The preceding scenarios are distinguished by the constructed parameters. If the first parameter construction is used, scenario 1 applies. If the second construction is used, scenario 2 applies. Scenario 1 does not have the three optional parameters `compress_lens`, `seq_lens`, and `compress_seq_offsets`.

## Prototype

```python
torch_npu.npu_scatter_pa_kv_cache(key, value, key_cache, value_cache, slot_mapping, *, compress_lens = None, compress_seq_offsets = None, seq_lens = None, cache_mode = 'PA_NZ') -> ()
```

## Parameters

- **`key`** (`Tensor`): Required. Key values to be updated, that is, the `key` of multiple tokens in the current step. 3D or 4D is supported. The data type can be `torch.float16`, `torch.float32`, `torch.bfloat16`, `torch.int8`, `torch.uint8`, `torch.int16`, `torch.uint16`, `torch.int32`, `torch.uint32`, `torch_npu.hifloat8`, `torch.float8_e5m2`, or `torch.float8_e4m3fn`. The data layout can be ND.
- **`value`** (`Tensor`): Required. Value to be updated, that is, the `value` of multiple tokens in the current step. 3D or 4D is supported. The data type and data layout must be the same as those of `key`.
- **`key_cache`** (`Tensor`): Required. `key_cache` to be updated, that is, the `key_cache` of the current layer. Only 4D is supported. The data type and data layout must be the same as those of `key`.
- **`value_cache`** (`Tensor`): Required. `value_cache` to be updated, that is, the `value_cache` of the current layer. Only 4D is supported. The data type and data layout must be the same as those of `key`.
- **`slot_mapping`** (`Tensor`): Required. Storage offset of each token key or value in the cache. The data type can be `torch.int32` or `torch.int64`. The data layout can be ND. The value range is [0, num_blocks \* block_size-1], and element values must not be repeated. Correctness is not guaranteed if values are repeated.
- *: Indicates that the variables before it are position-dependent and must be entered in order. The variables after it are optional, position-independent, and need to be assigned using key-value pairs. If not assigned, the default values will be used.
- **`compress_lens`** (`Tensor`): Optional. Compression amount. The data type is the same as that of `slot_mapping`. The data layout can be ND. The default value is `None`.
- **`compress_seq_offsets`** (`Tensor`): Optional. Compression start position of each head in each batch. The data type is the same as that of `slot_mapping`. The data layout can be ND. The default value is `None`.
- **`seq_lens`** (`Tensor`): Optional. Actual seqLens of each batch. The data type is the same as that of `slot_mapping`. The data layout can be ND. The default value is `None`.
- **`cache_mode`** (`str`): Optional. Memory layout format of `key_cache` and `value_cache`. When None or 'Norm' is passed, only the ND memory layout is supported. When 'PA_NZ' is passed, only the NZ memory layout is supported. The default value is `'PA_NZ'`.

## Return Values

No return value. `key_cache` and `value_cache` are updated in place.

## Constraints

- This API supports inference and training scenarios.
- This API supports single-operator mode and TorchAir graph mode.
- Discontinuous input parameters are not supported.
- The data types of `key`, `value`, `key_cache`, and `value_cache` must be consistent.
- The data types of `slot_mapping`, `compress_lens`, `compress_seq_offsets`, and `seq_lens` must be consistent.
- The value range of `slot_mapping` is [0, num_blocks \* block_size - 1], and the elements in `slot_mapping` are guaranteed to be unique; correctness is not guaranteed if there are duplicates.
- When both `key` and `value` are 3-dimensional, the first two dimensions of `key` and `value` must have the same `shape`.
- When both `key` and `value` are 4-dimensional, the first three dimensions of `key` and `value` must have the same `shape`, and the third dimension of `key_cache` and `value_cache` must be 1.
- When `key` and `value` are 4-dimensional, `compress_lens` and `seq_lens` are required parameters. When `key` and `value` are 3-dimensional, `compress_lens`, `compress_seq_offsets`, and `seq_lens` are optional parameters.
- When both `key` and `value` are 4-dimensional, `slot_mapping` is 2-dimensional, and the first dimension of `slot_mapping` corresponds to the first dimension of `key` as `batch`, while the second dimension of `slot_mapping` corresponds to the third dimension of `key` as `num_head` (corresponding to scenario two).
- When both `key` and `value` are 4-dimensional, `seq_lens` is 1-dimensional, and the value of `seq_lens` is equal to the first dimension of `key`, which is the batch (corresponding to scenario two).
- Each element value in `seq_lens` and `compress_lens` must satisfy the formula: reduceSum(seq_lens[i] - compress_lens[i]) <= num_blocks \* block_size (corresponding to Scenario 2).

## Example

Single-operator call

- Scenario 1

    ```python
    # First convert the KV cache to NZ data layout, then write the new key and value into the corresponding slot according to slot_mapping.
    import numpy as np
    import torch
    import torch_npu

    bs = 16
    num_head = 4
    k_head_size = 32
    v_head_size = 64
    num_blocks = 2
    lastDim_k = 16
    block_size = 32

    key = np.random.randn(bs, num_head, k_head_size).astype(np.float16)
    value = np.random.randn(bs, num_head, v_head_size).astype(np.float16)
    key_cache = np.random.randn(
        num_blocks, num_head * k_head_size // lastDim_k, block_size, lastDim_k).astype(np.float16)
    value_cache = np.zeros(
        (num_blocks, num_head * v_head_size // lastDim_k, block_size, lastDim_k)).astype(np.float16)
    slot_mapping = np.random.choice(num_blocks * block_size, bs, replace=False).astype(np.int32)

    key_npu = torch.from_numpy(key).npu()
    value_npu = torch.from_numpy(value).npu()
    key_cache_npu = torch.from_numpy(key_cache).npu()
    value_cache_npu = torch.from_numpy(value_cache).npu()
    FRACTAL_NZ = 29
    key_cache_npu_cast = torch_npu.npu_format_cast(key_cache_npu.contiguous(), FRACTAL_NZ)
    value_cache_npu_cast = torch_npu.npu_format_cast(value_cache_npu.contiguous(), FRACTAL_NZ)
    slot_mapping_npu = torch.from_numpy(slot_mapping).npu()

    torch_npu.npu_scatter_pa_kv_cache(key_npu, value_npu, key_cache_npu_cast, value_cache_npu_cast, slot_mapping_npu)
    print(key_cache_npu_cast)
    ```

    The output example is as follows:

    ```text
    tensor([[ 0.0219,  0.0201,  0.0049,  ...,  0.0118, -0.0011, -0.0140],
        [ 0.0294,  0.0256, -0.0081,  ...,  0.0267,  0.0067, -0.0117],
        [ 0.0285,  0.0296,  0.0011,  ...,  0.0150,  0.0056, -0.0062],
        ...,
        [[ 0.0177,  0.0194, -0.0060,  ...,  0.0226,  0.0029, -0.0039],
        [ 0.0180,  0.0186, -0.0067,  ...,  0.0204, -0.0045, -0.0164],
        [ 0.0176,  0.0288, -0.0091,  ...,  0.0304,  0.0033, -0.0173]],
        ...,
        [[ 1.8271,  1.4551,  1.3154,  ...,  1.9854,  1.4365,  1.0732],
        [ 0.0180,  0.0186, -0.0067,  ...,  0.0204, -0.0045, -0.0164],
        [ 0.0176,  0.0288, -0.0091,  ...,  0.0304,  0.0033, -0.0173]]],
        ...,
        [[[ 0.0219,  0.0201,  0.0049,  ...,  0.0118, -0.0011, -0.0140],
        [ 1.9492,  1.6455,  1.6504,  ...,  1.5957,  1.6201,  1.4385],
        [ 0.0742,  0.1982,  0.8945,  ...,  0.4912,  0.6753,  0.1120],
        ...,
        [[ 0.1113,  0.6255,  0.7686,  ...,  0.0247,  0.2490,  0.6909],
        [ 0.4312,  0.7954,  0.7339,  ...,  0.1154,  0.6440,  0.3342],
        [ 0.9570,  0.2869,  0.6489,  ...,  0.7451,  0.0234,  0.8843]],
        ...,
        [[ 1.8271,  1.4551,  1.3154,  ...,  1.9854,  1.4365,  1.0732],
        [ 1.9492,  1.6455,  1.6504,  ...,  1.5957,  1.6201,  1.4385],
        [ 0.0742,  0.1982,  0.8945,  ...,  0.4912,  0.6753,  0.1120]]]]
        device='npu:0', dtype=torch.float16)
    ```

- Scenario 2 (Only applicable to Ascend 950PR&950DT products)

    ```python
    import torch
    import torch_npu

    key = torch.arange(2 * 4 * 2 * 32, dtype=torch.float32, device="npu").reshape(2, 4, 2, 32)
    value = -key - 1
    key_cache = torch.zeros((4, 32, 1, 32), dtype=key.dtype, device=key.device)
    value_cache = torch.zeros_like(key_cache)
    # Each head starts writing from a different cache block. This example compresses the tail segments of each sequence.
    slot_mapping = torch.tensor([[0, 32], [64, 96]], dtype=torch.int32, device=key.device)
    seq_lens = torch.tensor([3, 4], dtype=torch.int32, device=key.device)
    compress_seq_offsets = torch.tensor([0, 1, 1, 0], dtype=torch.int32, device=key.device)
    compress_lens = seq_lens[:, None] - compress_seq_offsets.reshape(2, 2)

    torch_npu.npu_scatter_pa_kv_cache(
        key, value, key_cache, value_cache, slot_mapping,
        compress_lens=compress_lens, compress_seq_offsets=compress_seq_offsets,
        seq_lens=seq_lens, cache_mode="Norm",
    )
    print(key_cache[0, 0, 0, :4].cpu())
    ```

Graph mode call:

- Scenario 1

    ```python
    import numpy as np
    import torch
    import torch_npu

    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig
    import torch._dynamo
    torch._dynamo.config.verbose = True

    # Configure logging and debug settings for graph capture
    import logging

    torch._logging.set_logs(dynamo=logging.DEBUG)
    from torchair.core.utils import logger
    logger.setLevel(logging.DEBUG)
    config = CompilerConfig()
    config.aoe_config.aoe_mode = "2"
    config.debug.graph_dump.type = "pbtxt"
    npu_backend = tng.get_npu_backend(compiler_config=config)
    from torch.library import Library, impl

    # Generate data
    bs = 16
    num_head = 4
    k_head_size = 32
    v_head_size = 64
    num_blocks = 2
    lastDim_k = 16
    block_size = 32

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, key, value, slot_mapping, key_cache, value_cache):
            torch_npu.npu_scatter_pa_kv_cache(key, value, key_cache, value_cache, slot_mapping)

    if __name__ == "__main__":
        torch_npu.npu.set_device(0)

        key = np.random.randn(bs, num_head, k_head_size).astype(np.float16)
        value = np.random.randn(bs, num_head, v_head_size).astype(np.float16)
        key_cache = np.random.randn(
            num_blocks, num_head * k_head_size // lastDim_k, block_size, lastDim_k).astype(np.float16)
        value_cache = np.zeros(
            (num_blocks, num_head * v_head_size // lastDim_k, block_size, lastDim_k)).astype(np.float16)
        slot_mapping = np.random.choice(num_blocks * block_size, bs, replace=False).astype(np.int32)

        key_npu = torch.from_numpy(key).npu()
        value_npu = torch.from_numpy(value).npu()
        key_cache_npu = torch.from_numpy(key_cache).npu()
        value_cache_npu = torch.from_numpy(value_cache).npu()
        FRACTAL_NZ = 29
        key_cache_npu_cast = torch_npu.npu_format_cast(key_cache_npu.contiguous(), FRACTAL_NZ)
        value_cache_npu_cast = torch_npu.npu_format_cast(value_cache_npu.contiguous(), FRACTAL_NZ)
        slot_mapping_npu = torch.from_numpy(slot_mapping).npu()

        config = CompilerConfig()
        npu_backend = tng.get_npu_backend(compiler_config=config)

        model = Model().npu()
        # Graph mode call
        model = torch.compile(model, backend=npu_backend, dynamic = False, fullgraph = True)
        model(key_npu, value_npu, slot_mapping_npu, key_cache_npu_cast, value_cache_npu_cast)

        # The output here is the same as that of the single-operator mode
    ```

- Scenario 2 (Only applicable to Ascend 950PR&950DT products)

    ```python
    # Wrap the cache updates in scenario 2 into a model. After graph execution, read the key cache written to the specified slots.
    import torch
    import torch_npu
    import torchair

    config = torchair.CompilerConfig()
    config.experimental_config.keep_inference_input_mutations = True
    npu_backend = torchair.get_npu_backend(compiler_config=config)

    class Model(torch.nn.Module):
        def forward(self, key, value, key_cache, value_cache, slot_mapping,
                    compress_lens, compress_seq_offsets, seq_lens):
            torch_npu.npu_scatter_pa_kv_cache(
                key, value, key_cache, value_cache, slot_mapping,
                compress_lens=compress_lens, compress_seq_offsets=compress_seq_offsets,
                seq_lens=seq_lens, cache_mode="Norm",
            )

    key = torch.arange(2 * 4 * 2 * 32, dtype=torch.float32, device="npu").reshape(2, 4, 2, 32)
    value = -key - 1
    key_cache = torch.zeros((4, 32, 1, 32), dtype=key.dtype, device=key.device)
    value_cache = torch.zeros_like(key_cache)
    slot_mapping = torch.tensor([[0, 32], [64, 96]], dtype=torch.int32, device=key.device)
    seq_lens = torch.tensor([3, 4], dtype=torch.int32, device=key.device)
    compress_seq_offsets = torch.tensor([0, 1, 1, 0], dtype=torch.int32, device=key.device)
    compress_lens = seq_lens[:, None] - compress_seq_offsets.reshape(2, 2)

    model = torch.compile(Model(), backend=npu_backend, dynamic=True)
    model(key, value, key_cache, value_cache, slot_mapping, compress_lens, compress_seq_offsets, seq_lens)
    print(key_cache[0, 0, 0, :4].cpu())
    ```
