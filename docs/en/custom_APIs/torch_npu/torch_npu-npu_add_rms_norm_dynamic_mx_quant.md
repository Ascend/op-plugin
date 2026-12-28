# torch_npu.npu_add_rms_norm_dynamic_mx_quant

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- **API function**: The RMSNorm operator is a normalization operation commonly used in foundation models. Compared to the LayerNorm operator, it removes the subtraction of the mean. The DynamicMxQuant operator performs dynamic MX quantization on the last axis in groups according to blocksize. The AddRmsNormDynamicMxQuant operator fuses the Add operator before RMSNorm with the DynamicMxQuant operator applied to the normalized output of RMSNorm, reducing the load and store operations.

- **Formulas**:

    1. Add computation

        $$
        x=x_{1}+x_{2}
        $$

    2. RMSNorm Calculation

        $$
        \operatorname{RMSNorm}(x)=\frac{x}{\operatorname{RMS}(\mathbf{x})}\cdot gamma, \quad \text { where } \operatorname{RMS}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
        $$

    3. Add beta to the RMSNorm result

        $$
        y=\operatorname{RMSNorm}(x)+beta
        $$

    4. DynamicMxQuant quantization
        - **Scenario 1: When scale_alg is 0, dynamic MX quantization of float4 and float8 is supported.**

            Group the RMSNorm output `y` along the last dimension into groups of k = blocksize values. A set of k values $\{\{V_i\}_{i = 1}^{k}\}$ is dynamically quantized to $\{mxscale, \{P_i\}_{i=1}^{k}\}$, 1<=i<=k, blocksize=32.

            $$
            shared\_exp = floor(log_2(max_i(|V_i|))) - emax
            $$

            $$
            mxscale = 2^{shared\_exp}
            $$

            $$
            P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
            $$

            - The quantized $P_i$ forms the output y at the positions of $V_i$ in the original x tensor, and mxscale forms the output mxscale_out by grouping on the corresponding axis.

            - In the formula, emax is the exponent bit of the maximum normal number of the corresponding data type. The mapping is as follows.

                | dst_type | emax |
                | --- | --- |
                | `torch_npu.float4_e2m1fn_x2` | 2 |
                | `torch_npu.float4_e1m2fn_x2` | 0 |
                | `torch.float8_e4m3fn` | 8 |
                | `torch.float8_e5m2` | 15 |

        - **Scenario 2: When scale_alg is 1, dynamic MX quantization of float8 is supported.**
            - The long vector is divided into blocks, each with length k. A block scaling factor $S_{fp32}^b$ is calculated separately for each block, and all elements in the block are mapped to the target low-precision type fp8 by using the same $S_{fp32}^b$. If the last block has fewer than k elements, the missing values are treated as 0 and the block is processed as a complete block.
            - Find the maximum absolute value in the block:

                $$
                Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
                $$

            - Map FP32 into the range representable by the target data type fp8, where Amax(DType) is the maximum value that the target precision can represent.

                $$
                S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
                $$

            - Convert the block scaling factor $S_{fp32}^b$ to a scaling value $S_{ue8m0}^b$ that can be represented in fp8 format.
            - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the floating-point block scaling factor $S_{fp32}^b$.
            - To prevent overflow during quantization, round the exponent up and keep it within the range representable by fp8:

                $$
                E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, } E_{int}^b < 254, \text{ and } M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a subnormal number and } M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{otherwise} \end{cases}
                $$

            - Calculate the block scaling factor:

                $S_{ue8m0}^b=2^{E_{int}^b}$

            - Calculate the block conversion factor:

                $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$

            - Apply it to the final quantization step. For each element in a block, calculate $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final quantization result is $(S^b, [d^i]_{i=1}^{k})$. Here, $S^b$ is the block scaling factor ($S_{ue8m0}^b$), and $[d^i]_{i=1}^{k}$ is the quantized data in the block.

## Prototype

```python
torch_npu.npu_add_rms_norm_dynamic_mx_quant(x1, x2, gamma, *, beta=None, epsilon=1e-06, scale_alg=0, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

- **`x1`** (`Tensor`): Required. First input for the Add computation, $x_1$ in the formulas. The shape can have 1 to 7 dimensions. The data type can be `torch.float16` or `torch.bfloat16`. The data layout must be ND. Empty tensors and non-contiguous tensors are supported.
- **`x2`** (`Tensor`): Required. Second input for the Add computation, $x_2$ in the formulas. The shape, data type, and data layout must be the same as those of `x1`. Empty tensors and non-contiguous tensors are supported.
- **`gamma`** (`Tensor`): Required. Scaling factor of RMSNorm, denoted as $gamma$ in the formula. The shape supports 1D and must match the last dimension of `x1`. The data type should be the same as `x1` or `torch.float32`. The data layout can be ND, empty tensors, and non-contiguous tensors.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`beta`** (`Tensor`): Optional. Bias tensor added to the RMSNorm result, denoted as $beta$ in the formula. If provided, its shape, data type, and data format must be consistent with `gamma`. Supports empty tensors and non-contiguous tensors.
- **`epsilon`** (`float`): Optional. Value added to the denominator to ensure numerical stability, $epsilon$ in the formulas. The data type is `double`. The default value is `1e-06`.
- **`scale_alg`** (`int`): Optional. Of type int, indicating the calculation method for `mxscale_out`. Only values 0 (representing Scenario 1, OCP implementation) and 1 (representing Scenario 2, cuBLAS implementation) are supported. When `dst_type` is 296 (`torch.float4_e2m1fn_x2`) or 297 (`torch_npu.float4_e1m2fn_x2`), only 0 is supported. When `dst_type` is 291 (`torch.float8_e5m2`) or 292 (`torch.float8_e4m3fn`), both 0 and 1 are supported. The default value is `0`.
- **`round_mode`** (`str`): Optional. Mode for casting the quantization result to the data type of the output y. When `dst_type` is 296 (`torch.float4_e2m1fn_x2`) or 297 (`torch_npu.float4_e1m2fn_x2`), the supported values are `"rint"`, `"floor"`, and `"round"`. When `dst_type` is 291 (`torch.float8_e5m2`) or 292 (`torch.float8_e4m3fn`), only "rint" is supported. The default value is `"rint"`.
- **`dst_type`** (`torch.dtype` or `int`): Optional. Output data type of `y`. Valid values are `291` (`torch.float8_e5m2`), `292` (`torch.float8_e4m3fn`), `296` (`torch.float4_e2m1fn_x2`), and `297` (`torch_npu.float4_e1m2fn_x2`). The default value is `296` (`torch.float4_e2m1fn_x2`).

## Return Values

- **y** (`Tensor`): Output after Add and RMSNorm normalization are added to beta and then quantized using DynamicMxQuant. It supports empty tensors, with shape and data format consistent with the input `x1`. The data type is specified by `dst_type`. When `dst_type` is 296 (`torch.float4_e2m1fn_x2`) or 297 (`torch_npu.float4_e1m2fn_x2`), the actual data type of `y` is `torch.uint8`.
- **`x_out`** (`Tensor`): Result of adding `x1` and `x2`. Empty tensors are supported. The shape, data type, and data layout are the same as those of the input `x1`.
- **`mxscale_out`** (`Tensor`): Quantization scale corresponding to each group. The logical data type is `torch.float8_e8m0fnu`, and the actual data type is `torch.uint8`. Empty tensors are supported. The shape can have 2 to 8 dimensions. The data layout must be ND. On the last axis, the shape is the corresponding value of `x1` divided by 32, rounded up, and padded to an even number with a padding value of 0. For details about the calculation, see Constraints.
- **rstd_out** (`Tensor`): Reciprocal of the standard deviation after RMSNorm normalization, used for the normalization operation, the reciprocal of $RMS(x)$ in the formula. Supports empty tensors, with shape consistent with the first few dimensions of `x1`, where the first few dimensions indicate the dimensions that do not require normalization. Data layout must be $ND$. Example of the relationship between `rstd_out` shape and `x1` shape, `gamma` shape: if `x1` shape = (2,3,4,8), `gamma` shape = (8,), then `rstd_out` shape = (2,3,4,1).

## Constraints

- This API supports training and inference scenarios.
- This API supports single-operator mode and graph mode.
- When `dst_type` is 296 or 297, the logical data types of output `y` are `torch_npu.float4_e2m1fn_x2` and `torch_npu.float4_e1m2fn_x2`, respectively, and the actual storage type is `torch.uint8`. In this case, the last dimension of `x1` must be even.
- The quantization axis and the norm axis are both the last dimension of the input `x1`.
- Shape constraints between the output `mxscale_out` and the input `x1`:
  - rank(mxscale_out) = rank(x1) + 1
  - mxscale_out.shape[-2] = ceil(ceil(x1.shape[-1] / 32) / 2)
  - mxscale_out.shape[-1] = 2
  - Other dimensions are the same as those of the input x1.
  - For example, if the input x1.shape = (100, 8, 64), mxscale_out.shape = (100, 8, 1, 2).

- **In single-operator mode**, the operator determines whether to output a valid `rstd` by reading the `requires_grad` attribute of the input tensor (`x`). `requires_grad` is a standard attribute of PyTorch tensors, and its default value is `False`. When `requires_grad` is False, the operator does not write `rstd`, and the API returns an empty tensor with shape `[0]`. In this case, `rstd` is an invalid placeholder output.
- **Backpropagation is not supported on the graph mode path.** rstd is fixed to a scalar tensor with value 0 (shape[]), which does not contain valid data.

- **Boundary value scenarios**
  - When the input is Inf:
    - Output y is 0.
    - The output x_out is Inf.
    - Output mxscale_out as 255, with even pad fill value as 0.
    - The output rstd_out is 0.

  - When the input is NaN:
    - Output y is 0.
    - The output x_out is Nan.
    - Output mxscale_out as 255, with even pad fill value as 0.
    - The output rstd_out is NaN.

## Example

- Single-operator call

    ```python
    # Add the two inputs and perform RMSNorm, then execute MX quantization on the result to obtain the quantized tensor and its block scale.
    import torch
    import torch_npu

    x1 = torch.randn([8, 64], dtype=torch.float16, requires_grad=True).npu()
    x2 = torch.randn([8, 64], dtype=torch.float16, requires_grad=True).npu()
    gamma = torch.randn([64], dtype=torch.float16).npu()
    beta = torch.randn([64], dtype=torch.float16).npu()
    y_npu, x_npu, mxscale_npu, rstd_npu = torch_npu.npu_add_rms_norm_dynamic_mx_quant(x1, x2, gamma, beta=beta, epsilon=1e-6, scale_alg=0, round_mode="rint", dst_type=torch_npu.float8_e5m2)
    y = y_npu.cpu()
    x = x_npu.cpu()
    mxscale = mxscale_npu.cpu()
    rstd = rstd_npu.cpu()
    print(f"y dtype = {y.dtype}, y shape = {y.shape}")
    print(f"x dtype = {x.dtype}, x shape = {x.shape}")
    print(f"mxscale dtype = {mxscale.dtype}, mxscale shape = {mxscale.shape}")
    print(f"rstd dtype = {rstd.dtype}, rstd shape = {rstd.shape}")
    ```

- Graph mode call

    ```python
    # Add the two inputs and perform RMSNorm, then execute MX quantization on the result to obtain the quantized tensor and its block scale.
    import torch
    import torch_npu
    import torchair
    class NetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, gamma, beta):
            return torch_npu.npu_add_rms_norm_dynamic_mx_quant(x1, x2, gamma, beta=beta, epsilon=1e-6, scale_alg=0, round_mode="rint", dst_type=torch_npu.float8_e5m2)

    x1 = torch.randn([8, 64], dtype=torch.float16).npu()
    x2 = torch.randn([8, 64], dtype=torch.float16).npu()
    gamma = torch.randn([64], dtype=torch.float16).npu()
    beta = torch.randn([64], dtype=torch.float16).npu()
    model = NetModel()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(model, backend=npu_backend, dynamic=True)
    y_npu, x_npu, mxscale_npu, rstd_npu = model(x1, x2, gamma, beta)
    y = y_npu.cpu()
    x = x_npu.cpu()
    mxscale = mxscale_npu.cpu()
    rstd = rstd_npu.cpu()
    print(f"y dtype = {y.dtype}, y shape = {y.shape}")
    print(f"x dtype = {x.dtype}, x shape = {x.shape}")
    print(f"mxscale dtype = {mxscale.dtype}, mxscale shape = {mxscale.shape}")
    print(f"rstd dtype = {rstd.dtype}, rstd shape = {rstd.shape}")
    ```
