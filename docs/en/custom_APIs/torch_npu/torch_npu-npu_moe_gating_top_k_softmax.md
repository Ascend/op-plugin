# torch_npu.npu_moe_gating_top_k_softmax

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

- Uses the gating mechanism of the Mixture of Experts (MoE) architecture for expert routing. This API performs Softmax computation on the input `x`, followed by Top-K computation to select the top-K experts with the highest weights.

- Formulas:

$$
softmaxOut = softmax(x, axis = -1) \\
yOut, expertIdxOut = topK(softmaxOut, k = k) \\
rowIdxRange = arange(expertIdxOut.shape[0] * expertIdxOut.shape[1])\\
rowIdxOut = rowIdxRange.reshape(k, -1).transpose(1, 0).reshape(expertIdxOut.shape)
$$

## Prototype

```python
torch_npu.npu_moe_gating_top_k_softmax(x, finished=None, k=1) -> (Tensor, Tensor, Tensor)
```

## Parameters

- **`x`** (`Tensor`): Required. Input to be processed, $x$ in the formulas. This parameter must be a 2D or 3D tensor. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The data layout must be ND.
- **`finished`** (`Tensor`): Optional. Rows in the input that are excluded from the computation. This parameter must be a 2D or 3D tensor. The data type must be `torch.bool`. The shape is `gating_shape[:-1]`. The data layout must be `ND`. The default value is `None`. `True` indicates that the corresponding row does not participate in the computation, while `False` indicates that the corresponding row participates in the computation.
- **`k`** (`int`): Optional. Top-K selection count, $k$ in the formulas. The conditions `0 < k <= x.shape[-1]` and `k <= 1024` must be satisfied. The default value is `1`.

## Return Values

- **`y`** (`Tensor`): Top-K values obtained after performing Softmax computation on `x`, $yOut$ in the formulas. This parameter must be a 2D or 3D tensor. The data type must be identical to that of `x`. The sizes of its non-last dimensions must match the corresponding dimension sizes of `x`. The size of its last dimension must match `k`. The data layout must be ND.
- **`expert_idx`** (`Tensor`): Indices of the Top-K values obtained after performing Softmax computation on `x` (expert IDs), $expertIdxOut$ in the formula. The shape must be identical to the shape of `y`. The data type is `torch.int32`. The data layout must be ND.
- **`row_idx`** (`Tensor`): $rowIdxOut$ in the formula, representing the flattened routing indices. Let $R$ be the product of the dimensions of `x` except for the last dimension. The $j$-th expert in the $i$-th row after flattening corresponds to index $i + jR$. The shape must match that of `y`. The data type can be `torch.int32`. The data layout can be ND.

## Constraints

- This API can be used in inference scenarios.
- This API supports both single-operator mode and graph mode.
<!-- npu="950" id4 -->
- On Ascend 950PR&950DT products, the performance of this API is poor. You are advised to use the `torch_npu.npu_moe_gating_top_k_softmax_v2` API for better performance.
<!-- end id4 -->

## Example

- Single-operator call

    ```python
    # Select the Top-K experts for each token based on the gating scores, and return the selected weights and indices.
    import torch
    import torch_npu
    x = torch.rand((3, 3), dtype=torch.float32).to("npu")
    finished = torch.randint(2, size=(3,), dtype=torch.bool).to("npu")
    y, expert_idx, row_idx = torch_npu.npu_moe_gating_top_k_softmax(x, finished, k=2)
    ```

- Graph mode call

    ```python
    # Encapsulate gated normalization and Top-K expert selection into a model, configure the backend, and then compile and execute.
    import torch
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig
    torch_npu.npu.set_compile_mode(jit_compile=True)
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    device=torch.device(f'npu:0')
    torch_npu.npu.set_device(device)
    class MoeGatingTopkSoftmaxModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, finish, k):
            res = torch_npu.npu_moe_gating_top_k_softmax(x, finish, k)
            return res
    x = torch.randn((2, 4, 6), device="npu", dtype=torch.float16)
    moe_gating_topk_softmax_model = MoeGatingTopkSoftmaxModel().npu()
    moe_gating_topk_softmax_model = torch.compile(moe_gating_topk_softmax_model, backend=npu_backend, dynamic=True)
    res = moe_gating_topk_softmax_model(x, None, 2)
    print(res)
    ```
