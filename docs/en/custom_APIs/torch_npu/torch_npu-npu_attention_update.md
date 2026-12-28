# torch_npu.npu_attention_update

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

- Updates the local intermediate variables `lse` and `local_out` output by the Paged Attention (PA) operator across each Sequence Parallelism (SP) domain into global results.

- Formulas:

  $$
  lse_{max} = \text{max}lse_i
  $$

  $$
  lse = \sum_i \text{exp}(lse_i - lse_{max})
  $$

  $$
  lse_m = lse_{max} + \text{log}(lse)
  $$

  $$
  O = \sum_i O_i \cdot \text{exp}(lse_i - lse_m)
  $$

## Prototype

```python
torch_npu.npu_attention_update(lse, local_out, update_type) -> (Tensor, Tensor)
```

## Parameters

- **`lse`** (`Tensor[]`): Required. Local lse of each `SP` domain, $lse_i$ in the formula. The length of tensorList is SP, and each tensor has a shape of $(batch \times seqLen \times headNum)$. Packed input format is also supported: tensorList length is 1, and the tensor shape is $(SP, batch \times seqLen \times headNum)$. The data type can be `torch.float32`, and the data layout can be $ND$. Empty tensors are supported.
- **`local_out`** (`Tensor[]`): Required. Local attention out for each `SP` field, $O_i$ in the formula, tensorList length SP, shape for each tensor $(batch \times seqLen \times headNum, head\_dim)$. Also supports packed form input: tensorList length 1, tensor shape $(SP, batch \times seqLen \times headNum, head\_dim)$. The data type can be `torch.float32`, `torch.float16`, or `torch.bfloat16`, the data layout can be $ND$. Supports empty tensor.
- **`update_type`** (`int`): Required. Operation type to be executed. Valid values are `0` (outputs only the merged `out` tensor) or `1` (outputs both the merged `out` and `lse_out` tensors).

## Return Values

- **`out`** (`Tensor`): Output tensor, corresponding to $O$ in the formula. For both input forms, the output shape is $(batch \times seqLen \times headNum, head\_dim)$. The SP dimension in packed-form input is removed after merging. The data type is consistent with that of the tensor in input `local_out`, and the data layout is $ND$.
- **`lse_out`** (`Tensor`): Optional output, corresponding to $lse_m$ in the formula. For both input forms, the output shape is $(batch \times seqLen \times headNum)$. The SP dimension in packed-form input is removed after merging. The data type is `torch.float32`, and the data layout is $ND$. This is a tensor only when `update_type=1`; when `update_type=0`, it is `None`.

## Constraints

- Deterministic computation: This API defaults to a deterministic implementation. For identical inputs, multiple execution passes generate identical outputs to guarantee repeatability.
<!-- npu="950" id4 -->
- Ascend 950PR&950DT products: The sequence parallelism `SP` has a value range of [1, 16].
<!-- end id4 -->
<!-- npu="A3" id5 -->
- Atlas A3 products: The sequence parallelism `SP` has a value range of [1, 128].
<!-- end id5 -->
<!-- npu="910b" id6 -->
- Atlas A2 products: The sequence parallelism `SP` has a value range of [1, 128].
<!-- end id6 -->
- The value of `head_dim` ranges from [8, 512] and must be a multiple of 8.
- The `lse` and `local_out` lists cannot be empty, must have the same length, and must use the same input format.
- In the following description, `P` is the number of SP slices, `T = batch * seqLen * headNum` is the number of positions in each slice, and `D = head_dim` is the head dimension.
- In the sharded form, each `lse[i]` has a shape of `[T]`, and each `local_out[i]` has a shape of `[T, D]`. The `T`, `D`, and corresponding data types of all shards must be consistent. Non-contiguous tensors are not supported in the sharded form.
- The packed format requires that the tensor in `lse` be two-dimensional and contiguous, while the tensor in `local_out` is three-dimensional and supports non-contiguous views such as row padding. The `P` and `T` of `lse` and `local_out` must be the same.
- Supports empty tensors with `T=0`.

## Example

- Single-operator call

    ```python
    import torch
    import torch_npu

    dtype = torch.float32
    N = 4
    head_dim = 32

    lse = [
        torch.randn(N, dtype=dtype, device='npu'),
        torch.randn(N, dtype=dtype, device='npu'),
    ]

    local_out = [
        torch.randn(N, head_dim, dtype=dtype, device='npu'),
        torch.randn(N, head_dim, dtype=dtype, device='npu'),
    ]

    # update_type=0: Only the merged out is returned
    out, lse_out = torch_npu.npu_attention_update(lse, local_out, 0)
    print("out:", out)
    print("out.shape:", out.shape)

    # update_type=1: Both the merged out and lse_out are returned
    out, lse_out = torch_npu.npu_attention_update(lse, local_out, 1)
    print("out:", out)
    print("lse_out:", lse_out)
    ```

- packed form invocation (tensorList length is 1, input is a single packed tensor, output is consistent with the sliced form)

    ```python
    import torch
    import torch_npu

    dtype = torch.float32
    P = 4          # SP parallelism
    N = 128        # batch * seqLen * headNum
    head_dim = 32

    lse = [torch.randn(P, N, dtype=torch.float32, device='npu')]

    local_out = [torch.randn(P, N, head_dim, dtype=dtype, device='npu')]

    out, lse_out = torch_npu.npu_attention_update(lse, local_out, 1)
    print("out.shape:", out.shape)        # Output shape is [N, head_dim]
    print("lse_out.shape:", lse_out.shape)  # Output shape is [N]
    ```

- packed non-contiguous `local_out` calls (retain padding per row)

    ```python
    import torch
    import torch_npu

    P, T, D = 2, 7, 24
    lse_tensor = torch.randn(P, T, dtype=torch.float32, device="npu")
    storage = torch.randn(P, T, D + 4, dtype=torch.float16, device="npu")
    local_out_tensor = storage[..., :D]
    assert not local_out_tensor.is_contiguous()

    # packed: The input is still wrapped into a list of length 1.
    out, lse_out = torch_npu.npu_attention_update([lse_tensor], [local_out_tensor], 1)
    assert out.shape == (T, D)
    assert lse_out.shape == (T,)

    ```

- Graph mode call

    ```python
    # Wrap the local outputs and local LSEs of the SP slices into a model, compile it, and compute the merged result.
    import torch
    import torch_npu
    import torchair
    from torchair.configs.compiler_config import CompilerConfig

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, lse, local_out, update_type):
            return torch_npu.npu_attention_update(lse, local_out, update_type=update_type)

    model = Net()
    config = CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(model, fullgraph=True, backend=npu_backend, dynamic=False)
    num_heads, head_dim = 4, 32
    lse = [torch.randn(num_heads, dtype=torch.float32, device="npu") for _ in range(2)]
    local_out = [torch.randn(num_heads, head_dim, dtype=torch.float32, device="npu") for _ in range(2)]
    out, lse_out = model(lse, local_out, 1)
    print(out, lse_out)
    ```
