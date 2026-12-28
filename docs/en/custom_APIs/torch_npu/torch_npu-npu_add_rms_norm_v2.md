# torch_npu.npu_add_rms_norm_v2

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- **API function**: The AddRmsNorm operator is a fusion of the Add operator and the RMSNorm operator. The RMSNorm operator is a normalization operation commonly used in foundation models. Compared to the LayerNorm operator, it removes the part of subtracting the mean.

- **Formulas**:

  $$
  x_i=x1_i+x2_i
  $$

  $$
  \operatorname{RMSNorm}(x_i)=\frac{1}{\operatorname{RMS}(\mathbf{x})} * x_i * gamma_i, \quad \text { where } \operatorname{RMS}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

## Prototype

```python
torch_npu.npu_add_rms_norm_v2(x1, x2, gamma, epsilon=1e-6) -> Tensor
```

## Parameters

- **`x1`** (`Tensor`): Required input and output parameter. It corresponds to $x1$ and $RMSNorm(x)$ in the formula, where $x1$ is the first input to the Add calculation and $RMSNorm(x)$ is the final normalized output. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The shape can have 1 to 8 dimensions. The data layout can be $ND$. Empty tensors are not supported.
- **`x2`** (`Tensor`): Required input and output parameter. It corresponds to $x2$ and $x$ in the formulas, where $x2$ is the second input to the Add calculation and $x$ is the Add result. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The shape must be the same as that of `x1`. The data layout can be ND. Empty tensors are not supported.
- **`gamma`** (`Tensor`): Required. Corresponds to $gamma$ in the formula, representing the scaling factor (weight) of RMSNorm. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The shape must be consistent with the dimensions of `x1` that need to be normalized. ND data layout is supported. Empty tensors are not supported.
- **`epsilon`** (`float`): Optional. Corresponds to $epsilon$ in the formula. Used to prevent division by zero when taking the reciprocal of the root mean square. Must be non-negative. The default value is `1e-6`.

## Return Values

**rstd** (`Tensor`): The inverse root mean square of the addition result `x = x1 + x2`, corresponding to $1/RMS(x)$ in the formula. It is an intermediate result of the norm calculation, used for backpropagation. The data type only supports `torch.float32`, the number of dimensions is consistent with `x1`. The dimensions that do not require normalization correspond to the same dimensions as `x1`, while the dimensions that require normalization are 1. Examples of the relationship between the shape of `rstd` and the shapes of `x1` and `gamma`:

  - If `x1` shape: (2,3,4,8), `gamma` shape: (8), `rstd` shape: (2,3,4,1).
  - If `x1` has shape `(2, 3, 4, 8)` and `gamma` has shape `(4, 8)`, `rstd` has shape `(2, 3, 1, 1)`.

## Constraints

- This API supports single-operator mode and TorchAir graph mode.
- The outputs overwrite the original `x1` and `x2`.
- In single-operator mode, the data types of the input parameters `x2` and `gamma` must be the same as that of `x1`.

## Example

- Single-operator call

    ```python
    # x1 and x2 are involved in addition, gamma is the normalization weight. This API will update the input in place and return rstd.
    import torch
    import torch_npu

    x1 = torch.randn((32,128), dtype=torch.float32).npu()
    x2 = torch.randn((32,128), dtype=torch.float32).npu()
    gamma = torch.randn((128), dtype=torch.float32).npu()
    rstd = torch_npu.npu_add_rms_norm_v2(x1, x2, gamma, epsilon=1e-5)
    ```

- Graph mode call

    ```python
    # Use TorchAir to compile in-place addition and RMS normalization, and return rstd for normalization.
    import torch
    import torch_npu
    import torchair

    class NetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, gamma, eps):
            return torch_npu.npu_add_rms_norm_v2(x1, x2, gamma, epsilon=eps)
    # generate inputs
    x1 = torch.randn((32,128), dtype=torch.float32).npu()
    x2 = torch.randn((32,128), dtype=torch.float32).npu()
    gamma = torch.randn((128), dtype=torch.float32).npu()
    model = NetModel()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(model, backend=npu_backend, dynamic=True)
    rstd = model(x1, x2, gamma, 1e-5)
    ```
