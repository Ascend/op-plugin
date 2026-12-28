# torch_npu.npu_clipped_swiglu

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

- Description: Swish-gated linear unit activation function with clipping, which implements the variant SwiGLU computation of `x`. Compared with torch_npu.npu_swiglu, this API adds some input parameters: `group_index`, `alpha`, `limit`, `bias`, and `interleaved`, to support the variant SwiGLU used by the GPT-OSS model and the grouping scenario used by MoE models.

- Formulas:

    For a given input tensor `x` with the dimensions [a,b,c,d,e,f,g...], the following computation is performed:

    1. Merge the axes of `x` based on the input parameter `dim`. After the axes are merged, the dimensions will be [pre, cut, after], where the cut axis corresponds to the dimension specified by `dim`, and pre and after can be equal to 1. For example, when `dim` is 3, the merged dimensions of `x` will be `[a * b * c, d, e * f * g * ...]`. Additionally, since the elements along the after axis are stored consecutively and the computation is element-wise, merge the cut axis with the after axis to obtain the dimensions of `x` as `[pre, cut * after]`.

    2. According to the input parameter `group_index`, activation is only performed on the first $\mathrm{Sum}(group\_index)$ line after the merging axis. The formula is as follows:
        $$
        sum = \text{Sum}(group\_index)
        $$

        $$
        x = x[ : sum, : ]
        $$
        In the formula, sum indicates the sum of all elements of `group_index`. When `group_index` is not passed, this step is skipped.

    3. Split `x` according to the input parameter `interleaved`. The formula is as follows:

        When `interleaved` is True, perform even-odd splitting on the element positions along the second dimension after coalescing axes:
        $$
        A = x[ : , : : 2]
        $$

        $$
        B = x[ : , 1 : : 2]
        $$

        When `interleaved` is False, front-back splitting is used:
        $$
        h = x.shape[1] // 2
        $$

        $$
        A = x[ : , : h]
        $$

        $$
        B = x[ : , h : ]
        $$

    4. Perform the variant SwiGLU computation according to the input parameters `alpha`, `limit`, and `bias`. The formula is as follows:
        $$
        A = A.clamp(min=None, max=limit)
        $$

        $$
        B = B.clamp(min=-limit, max=limit)
        $$

        $$
        y\_glu = A * sigmoid(alpha * A)
        $$

        $$
        y = y\_glu * (B + bias)
        $$

    5. The number of dimensions of the reshaped output tensor y is the same as the number of dimensions of x before axis merging. The size on the `dim` axis is half that of `x`, and the other dimensions are the same as those of `x`.

## Prototype

```python
torch_npu.npu_clipped_swiglu(x, *, group_index=None, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=True) -> Tensor
```

## Parameters

- **`x`** (`Tensor`): Required. Target input tensor. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. Non-contiguous tensors are not supported. The data layout can be ND. `x` must have more than one dimension, and the size of the `dim` axis must be even.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`group_index`** (`Tensor`): Optional. Indicates how `x` is grouped. It must be 1D. The i-th element is a non-negative integer indicating the number of tokens after axis merging to process for the i-th group of `x`. The data type can be `torch.int64`, and the data layout is $ND$. The default value is `None`, which means no grouping is applied to `x`.
- **`dim`** (`int`): Optional. Dimension index along which `x` is split. The value range is `[-x.dim(), x.dim() - 1]`. The default value is `-1`.
- **`alpha`** (`float`): Optional. GLU activation function coefficient. The default value is `1.702`.
- **`limit`** (`float`): Optional. Truncation threshold of the SwiGLU variant, with a default value of 7.0. According to the calculation formula, the gated branch `A` is bounded above by `limit`, and the linear branch `B` is truncated to `[-limit, limit]`.
- **`bias`** (`float`): Optional. Bias in the variant SwiGLU computation, with a default value of 1.0.
- **`interleaved`** (`bool`): Optional. Specifies whether to split the input `x` by using the odd-even method. Valid values are `True` (enables odd-even splitting) or `False` (enables front-back splitting). The default value is `True`.

## Return Values

`Tensor`

Represents `y` in the formula, indicating the output of the activation function. The data type is the same as the input `x`. In terms of dimension, the `dim` dimension is 1/2 of the input `x`, and the other dimensions are the same as input `x`. The data layout is $ND$. When `group_index` is passed, only the first $\mathrm{Sum}(group\_index)$ line after the conjunction axis contains valid results.

## Constraints

- This API can be used in inference scenarios.
- This API supports single-operator mode (directly calling the operator) and graph mode (calling within the compiled computation graph).

## Example

- Single-operator call

    ```python
    # Split the input into gated and linear parts; alpha is the gating coefficient, limit controls clipping, and bias is added to the linear branch.
    import torch
    import torch_npu

    tokens_num = 4608
    hidden_size = 2048
    x = torch.randint(-10, 10, (tokens_num, hidden_size), dtype=torch.float32)
    group_index = torch.randint(1, 101, (4, ), dtype=torch.int64)
    y = torch_npu.npu_clipped_swiglu(
        x.npu(),
        group_index=group_index.npu(),
        dim=-1,
        alpha=1.702,
        limit=7.0,
        bias=1.0,
        interleaved=True
    )
    ```

- Graph mode call

    ```python
    # Split the input into gated and linear parts; alpha is the gating coefficient, limit controls clipping, and bias is added to the linear branch.
    import torch
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig

    torch_npu.npu.set_compile_mode(jit_compile=True)
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)

    device = torch.device(f'npu:0')
    torch_npu.npu.set_device(device)

    class ClippedSwigluModel(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x, group_index, dim, alpha, limit, bias, interleaved):
            y = torch_npu.npu_clipped_swiglu(
                x.npu(),
                group_index=group_index.npu(),
                dim=dim,
                alpha=alpha,
                limit=limit,
                bias=bias,
                interleaved=interleaved
            )
            return y

    tokens_num = 4608
    hidden_size = 2048
    x = torch.randint(-10, 10, (tokens_num, hidden_size), dtype=torch.float32)
    group_index = torch.randint(1, 101, (4, ), dtype=torch.int64)
    clipped_swiglu_model = ClippedSwigluModel().npu()
    clipped_swiglu_model = torch.compile(clipped_swiglu_model, backend=npu_backend, dynamic=True)
    y = clipped_swiglu_model(x, group_index, -1, 1.702, 7.0, 1.0, True)
    ```
