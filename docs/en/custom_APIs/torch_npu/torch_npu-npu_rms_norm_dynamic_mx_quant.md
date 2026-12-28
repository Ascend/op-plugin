# torch_npu.npu_rms_norm_dynamic_mx_quant

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- **API function**: Fuses the RMSNorm and DynamicMxQuant operations. The input is first normalized by RMSNorm, and `beta` is added to the RMSNorm result before dynamic MX quantization, reducing memory load and store operations. RMSNorm is a commonly used normalization operation in foundation models and, unlike LayerNorm, does not subtract the mean.

- **Formulas**:
    1. RMSNorm Calculation

        $$
        \operatorname{RMSNorm}(x)=\frac{x}{\operatorname{RMS}(\mathbf{x})}\cdot gamma, \quad \text { where } \operatorname{RMS}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
        $$

    2. Add `beta` to the RMSNorm result

        $$
        y=\operatorname{RMSNorm}(x)+beta
        $$

    3. DynamicMxQuant quantization
        - **Scenario 1: When `scale_alg` is `0`, dynamic MX quantization of FP4 and FP8 is supported.**

            The RMSNorm output `y` is grouped along the last axis with group size `k = blocksize`. Each group of `k` values $\{\{V_i\}_{i = 1}^{k}\}$ is dynamically quantized to $\{mxscale, \{P_i\}_{i=1}^{k}\}$, where `1 <= i <= k` and `blocksize = 32`.

            $$
            shared\_exp = floor(log_2(max_i(|V_i|))) - emax
            $$

            $$
            mxscale = 2^{shared\_exp}
            $$

            $$
            P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
            $$

            - The quantized $P_i$ values form the output `y` at the positions of $V_i$ in the original `x` tensor. `mxscale` values form `mxscale_out` according to the grouping along the corresponding axis.

            - In the formula, `emax` is the exponent of the maximum normal value for the corresponding data type. The mapping is as follows.

                | dst_type | emax |
                | --- | --- |
                | `torch.float4_e2m1fn_x2` | 2 |
                | `torch_npu.float4_e1m2fn_x2` | 0 |
                | `torch.float8_e4m3fn` | 8 |
                | `torch.float8_e5m2` | 15 |

        - **Scenario 2: When `scale_alg` is `1`, dynamic MX quantization of FP8 is supported.**
            - The long vector is divided into blocks, each with length `k`. A block scaling factor $S_{fp32}^b$ is calculated separately for each block, and all elements in the block are mapped to the target low-precision type fp8 by using the same $S_{fp32}^b$. If the last block has fewer than k elements, the missing values are treated as 0 and the block is processed as a complete block.
            - Find the maximum absolute value in the block:

                $$
                Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
                $$

            - Map FP32 into the range representable by the target data type fp8, where `Amax(DType)` is the maximum value that the target precision can represent.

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

            - In the final quantization step, each element in the block is computed as $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final quantization result is $(S^b, [d^i]_{i=1}^{k})$, where $S^b$ is the block scaling factor, specifically $S_{ue8m0}^b$, and $[d^i]_{i=1}^{k}$ is the quantized data in the block.

## Prototype

```python
torch_npu.npu_rms_norm_dynamic_mx_quant(x, gamma, *, beta=None, epsilon=1e-06, scale_alg=0, round_mode="rint", dst_type=torch.float4_e2m1fn_x2) -> (Tensor, Tensor, Tensor)
```

## Parameters

- **`x`** (`Tensor`): Required. Input for the normalization computation, $x$ in the formulas. The shape can have 1 to 7 dimensions. The data type can be `torch.float16` or `torch.bfloat16`. The data layout must be ND. Empty tensors and non-contiguous tensors are supported. When the output `y` type is `torch.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2`, that is, when dst_type is 296 or 297, the last dimension of `x` must be even.
- **`gamma`** (`Tensor`): Required. Scaling factor of RMSNorm, namely $gamma$ in the formula. The shape supports 1D and must match the last dimension of `x`. The data type must be consistent with `x` or be `torch.float32`. The data layout can be $ND$, empty tensors, and non-contiguous tensors.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`beta`** (`Tensor`): Optional. Bias tensor added to the RMSNorm result, corresponding to $beta$ in the formula. The default value is `None`, which means no bias is added. If `beta` is provided, its shape, data type, and data layout must be consistent with those of `gamma`. Empty tensors and non-contiguous tensors are supported.
- **`epsilon`** (`float`): Optional. Value added to the denominator to ensure numerical stability, $epsilon$ in the formulas. The data type is `double`. The default value is `1e-06`.
- **`scale_alg`** (`int`): Optional. Calculation method of `mxscale_out`. The value can be 0 (default) or 1. When `dst_type` is 296 (`torch.float4_e2m1fn_x2`) or 297 (`torch_npu.float4_e1m2fn_x2`), only 0 is supported. When `dst_type` is 291 (`torch.float8_e5m2`) or 292 (`torch.float8_e4m3fn`), 0 and 1 are supported. The default value is `0`.
  - Value 0: Scenario 1, indicating the Open Compute Project (OCP) implementation.
  - Value 1: Scenario 2, indicating the cuBLAS implementation.

- **`round_mode`** (`str`): Optional. Mode for casting the quantization result to the data type of the output `y`. When dst_type is 296 (`torch.float4_e2m1fn_x2`) or 297 (`torch_npu.float4_e1m2fn_x2`), the supported modes are {"rint", "floor", "round"}. When dst_type is 291 (`torch.float8_e5m2`) or 292 (`torch.float8_e4m3fn`), only "rint" is supported. The default value is `"rint"`.
- **`dst_type`** (`torch.dtype` or `int`): Optional. To specify the data type of the output y, with input range 291 (`torch.float8_e5m2`), 292 (`torch.float8_e4m3fn`), 296 (`torch.float4_e2m1fn_x2`, default), 297 (`torch_npu.float4_e1m2fn_x2`).

## Return Values

- **`y`** (`Tensor`): Applies RMSNorm to the input `x`, adds `beta` when it is provided, and then performs dynamic MX quantization. Empty tensors are supported.
  - When `dst_type` is 291 or 292 (FP8), `y` has the same shape as `x`, and its data type is `torch.float8_e5m2` or `torch.float8_e4m3fn`, respectively.
  - When `dst_type` is 296 or 297 (FP4), the data type of `y` is `torch.uint8`, and each byte stores two FP4 values. The last dimension of `y` is `x.shape[-1] // 2`, and the other dimensions are the same as those of `x`.
- **`mxscale_out`** (`Tensor`): Quantization scale corresponding to each group. The logical data type is `torch.float8_e8m0fnu`, and the data layout must be ND. The actual data type is `torch.uint8`, and the shape can have 2 to 8 dimensions. On the last axis, the shape is the corresponding value of `x` divided by 32, rounded up, and padded to an even number with a padding value of 0. For details about the calculation, see [Constraints](#constraints).
- **`rstd_out`** (`Tensor`): Reciprocal of the root mean square used for normalization, calculated over the normalized dimension of input `x`, with the value $1/\sqrt{\operatorname{mean}(x^2)+\epsilon}$. In single-operator mode, when `x.requires_grad=True`, a `torch.float32` tensor is returned with the normalized dimension retained as 1. For example, when `x.shape=(2,3,4,8)` and `gamma.shape=(8,)`, the output shape is `(2,3,4,1)`. When `x.requires_grad=False`, an empty tensor with shape `(0,)` is returned.

## Constraints

- This API can be used in training and inference scenarios.
- This API supports single-operator mode and graph mode.
- When `dst_type` is 296 or 297, the last dimension of `x` must be even. The returned `y` is a `torch.uint8` tensor, and each element stores two FP4 values. Therefore, the length of its last dimension is half that of `x`, and the other dimensions are the same.
- The quantization axis and normalization axis are both the last dimension of `x`.
- Shape constraints between the output `mxscale_out` and the input `x`:
  - `rank(mxscale_out) = rank(x) + 1`
  - `mxscale_out.shape[-2] = ceil(ceil(x.shape[-1] / 32) / 2)`
  - `mxscale_out.shape[-1] = 2`
  - The other dimensions are the same as those of `x`.
  - For example, if the input `x.shape = (100, 8, 64)`, `mxscale_out.shape = (100, 8, 1, 2)`.

- **In single-operator mode**, the operator determines whether to output a valid `rstd` by reading the `requires_grad` attribute of the input tensor (`x`). `requires_grad` is a standard attribute of PyTorch tensors, and its default value is `False`. When `requires_grad` is `False`, the operator does not write `rstd`, and the API returns an empty tensor with shape `[0]`. In this case, `rstd` is an invalid placeholder output.
- **Backpropagation is not supported on the graph mode path.** `rstd` is fixed to a scalar tensor with shape `[]` and value `0`, which contains no valid data.

- **Boundary value scenarios**

  - When the input is `Inf`:
    - `y` is `0`.
    - `mxscale_out` is `255`, and the even-padding fill value is `0`.
    - `rstd_out` is `0`.

  - When the input is `NaN`:
    - `y` is `0`.
    - `mxscale_out` is `255`, and the even-padding fill value is `0`.
    - `rstd_out` is `NaN`.

## Example

- Single-operator call

    ```python
    # Perform RMSNorm and dynamic MX quantization on the input, and check the quantized result, block scales, and normalization statistics.
    import torch
    import torch_npu

    x = torch.randn([8, 64], dtype=torch.float16, requires_grad=True).npu()
    gamma = torch.randn([64], dtype=torch.float16).npu()
    beta = torch.randn([64], dtype=torch.float16).npu()
    y_npu, mxscale_npu, rstd_npu = torch_npu.npu_rms_norm_dynamic_mx_quant(x, gamma, beta=beta, epsilon=1e-6, scale_alg=0, round_mode="rint", dst_type=torch_npu.float8_e5m2)
    y = y_npu.cpu()
    mxscale = mxscale_npu.cpu()
    rstd = rstd_npu.cpu()
    print(f"y dtype = {y.dtype}, y shape = {y.shape}")
    print(f"mxscale dtype = {mxscale.dtype}, mxscale shape = {mxscale.shape}")
    print(f"rstd dtype = {rstd.dtype}, rstd shape = {rstd.shape}")
    ```

- Graph mode call

    ```python
    # Wrap RMSNorm and dynamic MX quantization into a model. After compilation, check the shapes and types of the three returned tensors.
    import torch
    import torch_npu
    import torchair
    class NetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, gamma, beta):
            return torch_npu.npu_rms_norm_dynamic_mx_quant(x, gamma, beta=beta, epsilon=1e-6, scale_alg=0, round_mode="rint", dst_type=torch_npu.float8_e5m2)

    x = torch.randn([8, 64], dtype=torch.float16).npu()
    gamma = torch.randn([64], dtype=torch.float16).npu()
    beta = torch.randn([64], dtype=torch.float16).npu()
    model = NetModel()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(model, backend=npu_backend, dynamic=True)
    y_npu, mxscale_npu, rstd_npu = model(x, gamma, beta)
    y = y_npu.cpu()
    mxscale = mxscale_npu.cpu()
    rstd = rstd_npu.cpu()
    print(f"y dtype = {y.dtype}, y shape = {y.shape}")
    print(f"mxscale dtype = {mxscale.dtype}, mxscale shape = {mxscale.shape}")
    print(f"rstd dtype = {rstd.dtype}, rstd shape = {rstd.shape}")
    ```
