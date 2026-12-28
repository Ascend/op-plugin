# torch\_npu.npu\_mhc\_sinkhorn

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- Description: performs the Sinkhorn iterative normalization transformation on the H<sub>res</sub> matrix in the mHC architecture (that is, the input data of the mHC layer in the network), finally obtaining the doubly stochastic matrix H<sub>res</sub>. It supports outputting the intermediate normalization result (norm_out) and the sum result (sum_out) of the iteration process for backward gradient computation.
- Formulas:
    1. At the first iteration, that is, the initialization:

        $$
        \begin{aligned}
        \operatorname{norm\_out}[0] &= \operatorname{softmax}(x, \dim=-1) + \varepsilon\\
        \operatorname{sum\_out}[1] &= \sum_{\dim=-2,keepdim=True} \operatorname{norm\_out}[0] + \varepsilon\\
        \operatorname{norm\_out}[1] &= \frac{\operatorname{norm\_out}[0]}{\operatorname{sum\_out}[1]}
        \end{aligned}
        $$

    2. The \(i\)-th iteration, where \(i=1,2,\ldots,\mathrm{num\_iters}-1\):

        $$
        \begin{aligned}
        \operatorname{sum\_out}[2i] &= \sum_{\dim=-1,keepdim=True} \operatorname{norm\_out}[2i-1] + \varepsilon\\
        \operatorname{norm\_out}[2i] &= \frac{\operatorname{norm\_out}[2i-1]}{\operatorname{sum\_out}[2i]}\\
        \operatorname{sum\_out}[2i+1] &= \sum_{\dim=-2,keepdim=True} \operatorname{norm\_out}[2i] + \varepsilon\\
        \operatorname{norm\_out}[2i+1] &= \frac{\operatorname{norm\_out}[2i]}{\operatorname{sum\_out}[2i+1]}
        \end{aligned}
        $$

    3. Final Output:

        $$
        \operatorname{output} = \operatorname{norm\_out}[2 \times num\_iters - 1]
        $$

## Prototype

```python
torch_npu.npu_mhc_sinkhorn(x, eps=1e-6, num_iters=20, out_flag=0) -> (Tensor, Tensor, Tensor)
```

## Parameters

- **`x`** (`Tensor`): Required. Tensor to be processed, representing the input data of the mHC layer in the network. The data type can be `torch.float32`. The shape can be `[B, S, n, n]` or `[T, n, n]`, where `B` is the batch size, `S` is the sequence length, `T` is the number of tokens after axis merging, and `n` is the number of mHC branches. The data layout can be ND. Non-contiguous tensors are supported. Empty tensors are not supported. The value of `n` can only be 4, 6, or 8.
- **`eps`** (`float`): Optional. Normalization epsilon to prevent division by zero, the data type can be `float32`, default value is `1e-6`.
- **`num_iters`** (`int`): Optional. Number of iterations. The default value is `20` and the value range is [1,100].
- **`out_flag`** (`int`): Optional. Default value is `0`, controls whether to calculate intermediate results. The API always returns a triplet. If set to `0`, it returns `(y, None, None)`. If set to `1`, it returns `(y, norm_out, sum_out)`.

## Return Values

- **`y`** (`Tensor`): Required output. Final result of the MhcSinkhorn transformation. The data type can be `torch.float32`. The shape can be `[B, S, n, n]` or `[T, n, n]`. The data layout can be `ND`. Non-contiguous tensors are supported. The dimensions must be the same as those of input `x`. The value of `n` in the shape can only be `4`, `6`, or `8`.
- **`norm_out`** (`Tensor`): Optional output. Intermediate normalization result of the iteration process. The data type can be `torch.float32`. The shape is [2\*num_iters\*n\*n_align\*B\*S] or [2\*num_iters\*n\*n_align\*T], where `n_align` indicates that `n` is aligned to 8. The data layout can be `ND`. Non-contiguous tensors are supported. It is valid only when `out_flag` is 1.

- **`sumOut`** (`Tensor`): Optional output. Intermediate sum result of the iteration process. The data type can be `torch.float32`. The shape is [2\*num_iters\*n_align\*B\*S] or [2\*num_iters\*n_align\*T], where `n_align` indicates that `n` is aligned to 8. The data layout can be ND. Non-contiguous tensors are supported. It is valid only when `out_flag` is 1.

## Constraints

- This API can be used in inference scenarios.
- This API supports single-operator mode and TorchAir graph mode calls.

## Example

- Single-operator call

    ```python
    # Take a square matrix for each input token, iteratively normalize its rows and columns, and retrieve the normalized matrices.
    import torch
    import torch_npu
    device=torch.device(f'npu:0')
    torch_npu.npu.set_device(device)

    x_shape = [1, 128, 4 , 4]
    x = torch.rand(x_shape, dtype=torch.float32).clamp(min=1e-4)
    x_npu = x.npu()
    eps = 1e-6
    num_iters = 20
    out_flag = 0
    y, _, _ = torch_npu.npu_mhc_sinkhorn(x_npu, eps=eps, num_iters=num_iters, out_flag=out_flag)
    ```

- TorchAir graph mode call (aclgraph)

    ```python
    # Compile Sinkhorn normalization into a graph and retrieve the normalized square matrix for each token.
    import torch
    import torch_npu
    import torchair as tng
    config = tng.CompilerConfig()
    config.mode="reduce-overhead"
    npu_backend = tng.get_npu_backend(compiler_config=config)

    device=torch.device(f'npu:0')
    torch_npu.npu.set_device(device)

    class MhcSinkhornModel(torch.nn.Module):
        def __init__(self):
                super().__init__()
        def forward(self, x, eps, num_iters, out_flag):
                y = torch_npu.npu_mhc_sinkhorn(x, eps=eps, num_iters=num_iters, out_flag=out_flag)
                return y

    x_shape = [1, 128, 4 , 4]  
    x = torch.rand(x_shape, device="npu", dtype=torch.float32)  
    eps = 1e-6
    num_iters = 20
    out_flag = 0
    mhc_sinkhorn_model = MhcSinkhornModel().npu()
    mhc_sinkhorn_model = torch.compile(mhc_sinkhorn_model, backend=npu_backend)
    y, _, _ = mhc_sinkhorn_model(x, eps=eps, num_iters=num_iters, out_flag=out_flag)
    ```
