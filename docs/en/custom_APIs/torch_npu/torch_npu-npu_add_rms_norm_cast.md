# torch_npu.npu_add_rms_norm_cast

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- **API function**: The RMSNorm operator is a normalization operation commonly used in foundation models. The AddRmsNormCast operator fuses the Cast operator after AddRmsNorm, reducing the load and store operations.

- **Formulas**:

  $$
  x_i=x1_{i}+x2_{i}
  $$

  $$
  y1=\operatorname{RMSNorm}(x_i)=\frac{x_i}{\operatorname{RMS}(\mathbf{x})} gamma_i, \quad \text { where } \operatorname{RMS}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  $$
  y2=cast(y1)
  $$

## Prototype

```python
torch_npu.npu_add_rms_norm_cast(x1, x2, gamma, epsilon=1e-06) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

- **`x1`** (`Tensor`): Required. Original data input to be normalized, $x1$ in the formulas. The data layout can be ND. Empty and non-contiguous tensors are supported. The data type can be `torch.float16` or `torch.bfloat16`. The shape can have 1 to 8 dimensions.
- **`x2`** (`Tensor`): Required. Second original data input participating in the addition, denoted as $x2$ in the formula. The data layout can be $ND$, supports empty tensors, and supports non-contiguous tensors. The shape and data type need to be consistent with `x1`.
- **`gamma`** (`Tensor`): Required. Weight tensor in the normalization process, denoted as $gamma$ in the formula. The data layout can be $ND$, supports empty tensors, and supports non-contiguous tensors. The data type must be consistent with `x1`. Shape supports 1-8 dimensions, and the shape must match the dimensions of `x1` that need to be normalized.
- **`epsilon`** (`float`): Optional. The input $epsilon$ in the formula, used to prevent division by zero errors. You are advised to pass a small positive number, the default value is `1e-6`.

## Return Values

- **`y1`** (`Tensor`): Normalized output tensor, denoted as $y1$ in the formula. The data layout can be $ND$, supports empty tensors, and supports non-contiguous tensors. The data type can be `torch.float32`, and the shape is consistent with the input `x1`.
- **`y2`** (`Tensor`): Normalized output tensor after type conversion, denoted as $y2$ in the formula. The data layout can be $ND$, supports empty tensors, and supports non-contiguous tensors. The shape and data type need to be consistent with the input `x1`.
- **rstd** (`Tensor`): The inverse root mean square of the sum result `x = x1 + x2`, $1/RMS(x)$ in the formula. The data layout can be $ND$, as well as empty tensors and non-contiguous tensors. The data type is `torch.float32`. The dimension is the same as `x1`, with the normalized dimension length of 1, and the lengths of the other dimensions the same as `x1`. When `x1` is an empty tensor, `rstd` is also an empty tensor. Example shapes of `rstd` are as follows:
  - If `x1` shape: (2,3,4,8), `gamma` shape: (8), `rstd` shape: (2,3,4,1).
  - If `x1` has shape `(2, 3, 4, 8)` and `gamma` has shape `(4, 8)`, `rstd` has shape `(2, 3, 1, 1)`.
- **`x`** (`Tensor`): Sum of `x1` and `x2`, $x$ in the formulas. The data layout can be ND. Empty and non-contiguous tensors are supported. The shape and data type must be the same as those of the input `x1`.

## Constraints

- This API supports training and inference scenarios.
- This API supports single-operator mode and graph mode.
- Dimension boundary description:
  The size of each dimension in the shapes of parameters `x1`, `x2`, `gamma`, `y1`, `y2`, `rstd`, and `x` must be less than or equal to `2147483647`, the maximum value that the `torch.int32` data type can represent.
- Boundary value scenarios:
  - When the input is `Inf`, the output is `Inf`.
  - When the input is `NaN`, the output is `NaN`.

## Example

- Single-operator call

    ```python
    # Use two-way input and RMSNorm weight gamma to obtain the normalized result, the type-converted result, rstd, and the summed tensor.
    import torch
    import torch_npu

    input_x1 = torch.randn([20, 10, 64], dtype=torch.float16).npu()
    input_x2 = torch.randn([20, 10, 64], dtype=torch.float16).npu()
    input_gamma = torch.randn([64], dtype=torch.float16).npu()

    y1, y2, rstd, x = torch_npu.npu_add_rms_norm_cast(input_x1, input_x2, input_gamma)
    ```

- Graph mode call

    ```python
    # Use two-way input and RMSNorm weight gamma to obtain the normalized result, the type-converted result, rstd, and the summed tensor.
    import torch
    import torch_npu
    import torchair
    from torchair.configs.compiler_config import CompilerConfig

    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    class EagerMode(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, input_x1, input_x2, input_gamma):
            y1, y2, rstd, x = torch_npu.npu_add_rms_norm_cast(input_x1, input_x2, input_gamma)
            return y1, y2, rstd, x

    def dynamo_mode_api(input_x1, input_x2, input_gamma):
        model = EagerMode().npu()
        model = torch.compile(model, backend=npu_backend, dynamic=True)
        output = model(input_x1, input_x2, input_gamma)
        return output
    input_x1 = torch.randn([20, 10, 64], dtype=torch.float16).npu()
    input_x2 = torch.randn([20, 10, 64], dtype=torch.float16).npu()
    input_gamma = torch.randn([64], dtype=torch.float16).npu()
    outputs = dynamo_mode_api(input_x1, input_x2, input_gamma)
    ```
