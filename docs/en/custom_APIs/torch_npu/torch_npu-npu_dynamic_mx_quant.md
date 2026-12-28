# torch_npu.npu_dynamic_mx_quant

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- Description: Dynamic MX quantization for source data types float4 and float8. Along the given axis `axis`, for every `block_size` numbers, calculate the quantization scale `mxscale` corresponding to this group of numbers. Then, divide each number in the group by `mxscale` and convert to the corresponding `dst_type` according to `round_mode` to obtain the quantized result `y`. The algorithm for calculating `mxscale` is selected through `scale_alg`. The target types supported by each algorithm are listed below.

- Formulas:

  - Scenario 1, when `scale_alg` is 0:

    - The input `input` is grouped along the `axis` dimension into groups of k = `block_size` values. A group of k values $\{\{V_i\}_{i=1}^{k}\}$ is dynamically quantized to $\{mxscale, \{P_i\}_{i=1}^{k}\}$, k = `block_size`.
    $$
    shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
    mxscale = 2^{shared\_exp}\\
    P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space block\_size\\
    $$

    - The quantized $P_i$ forms the output `y` at the positions of $V_i$, and `mxscale` forms the output `mxscale` by grouping on the corresponding `axis` dimension.

    - emax: Exponent bit of the maximum normal number of the corresponding data type.

      | dst_type | emax |
      | :---: | :---: |
      | `torch_npu.float4_e2m1fn_x2` | 2 |
      | `torch_npu.float4_e1m2fn_x2` | 0 |
      | `torch.float8_e4m3fn` | 8 |
      | `torch.float8_e5m2` | 15 |

  - Scenario 2, when `scale_alg` is 1, applies only to the `torch.float8_e4m3fn` and `torch.float8_e5m2` types:

    - The long vector is divided into blocks, each with length k. A block scaling factor $S_{fp32}^b$ is calculated separately for each block, and all elements in the block are mapped to the target low-precision type by using the same $S_{fp32}^b$. If the last block has fewer than k elements, the missing values are treated as 0 and the block is processed as a complete block.
    - Find the maximum absolute value in the block:
    $$
    Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
    $$
    - When `max_low_bound` is greater than 0, clamp the lower bound of the maximum absolute value:
    $$
    Amax(D_{fp32}^b)=max(Amax(D_{fp32}^b), max\_low\_bound)
    $$
    - Map FP32 to the range representable by the target data type, where $Amax(DType)$ is the maximum value representable by the target precision:
    $$
    S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
    $$
    - Convert the block scaling factor $S_{fp32}^b$ to the scaling value $S_{ue8m0}^b$ representable in FP8 format.
    - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the floating-point block scaling factor $S_{fp32}^b$.
    - To prevent overflow during quantization, round the exponent up and keep it within the range representable by FP8:
    $$
    E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, } E_{int}^b < 254, \text{ and } M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a subnormal number and } M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{otherwise} \end{cases}
    $$
    - Calculate the block scaling factor: $S_{ue8m0}^b=2^{E_{int}^b}$
    - Calculate the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
    - Apply it to the final quantization step. For each element in the block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final quantization result is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ is the block scaling factor (that is, $S_{ue8m0}^b$) and $[d^i]_{i=1}^k$ is the quantized data in the block.

  - Scenario 3, when `scale_alg` is 2, applies only to the `torch_npu.float4_e2m1fn_x2` type:

    - When `dst_type_max` is 0.0, 6.0, or 7.0:
      - The input `input` is grouped along the `axis` dimension into groups of k = `block_size` values. A group of k values $\{\{V_i\}_{i=1}^{k}\}$ is dynamically quantized to $\{mxscale, \{P_i\}_{i=1}^{k}\}$, k = `block_size`:
      $$
      shared\_exp = \begin{cases} ceil(log_2(max_i(|V_i|))) - emax, & \text{if the first one or two high bits of the mantissa are 1 and the mantissa is not all 0} \\ floor(log_2(max_i(|V_i|))) - emax, & \text{otherwise} \end{cases}
      $$
      $$
      mxscale = 2^{shared\_exp}
      $$
      $$
      P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space block\_size
      $$
      - The quantized $P_i$ forms the output `y` at the positions of $V_i$, and `mxscale` forms the output `mxscale` by grouping on the corresponding `axis` dimension.
    - When `dst_type_max` is not 0.0, 6.0, or 7.0:
      - The long vector is divided into blocks, each with length k. A block scaling factor $S_{fp32}^b$ is calculated separately for each block, and all elements in the block are mapped to the target low-precision type by using the same $S_{fp32}^b$. If the last block has fewer than k elements, the missing values are treated as 0 and the block is processed as a complete block.
      - Find the maximum absolute value in the block:
      $$
      Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
      $$
      - Map FP32 to the range representable by the target data type, where $Amax(DType)$ takes the passed value of `dst_type_max`: 
      $$
      S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
      $$
      - Convert the block scaling factor $S_{fp32}^b$ to the scaling value $S_{ue8m0}^b$ representable in FP8 format.
      - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the floating-point block scaling factor $S_{fp32}^b$.
      - To prevent overflow during quantization, round the exponent up and keep it within the range representable by FP8:
      $$
      E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, } E_{int}^b < 254, \text{ and } M_{fixp}^b > 0 \\ E_{int}^b, & \text{otherwise} \end{cases}
      $$
      - Calculate the block scaling factor: $S_{ue8m0}^b=2^{E_{int}^b}$
      - Calculate the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
      - Apply it to the final quantization step. For each element in the block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final quantization result is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ is the block scaling factor (that is, $S_{ue8m0}^b$) and $[d^i]_{i=1}^k$ is the quantized data in the block.

  - Scenario 4, when `scale_alg` is 3, use NVFP4 quantization:
    - Input only supports FP16 or BF16, grouped by 16 elements along the trailing axis. If the last block has fewer than 16 elements, it is padded with NaN, and the padded values do not participate in the reduction of the maximum absolute value of valid data.
    - Compute the absolute value and maximum on the input data type, then convert the maximum to FP32. NaNs within the group do not participate in the maximum calculation. The scale of an all-NaN group is encoded as `0x7f`.
    - First apply `max_low_bound`, then multiply by the FP32 coefficient `float.fromhex("0x1.555556p-3")`, saturate the result to the E4M3FN finite range, and round to the nearest even as the scale.
    - Restore the scale to FP32, calculate its reciprocal and multiply by the original input, then quantize to E2M1 according to `round_mode`. Groups with a zero maximum value use a zero scale and zero reciprocal.
    - Every two E2M1 codes of y are packed into one uint8, with the first element placed in the lower 4 bits. Scale stores every two groups as a pair, and pads with zero if there is less than a pair.

## Prototype

```python
torch_npu.npu_dynamic_mx_quant(input, *, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2, block_size=32, scale_alg=0, dst_type_max=0.0, max_low_bound=0.0) -> (Tensor, Tensor)
```

## Parameters

- **`input`** (`Tensor`): Required. Input tensor to be quantized. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The shape can have 1 to 7 dimensions. Non-contiguous tensors are supported. The data layout can be ND.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`axis`** (`int`): Optional. Axis on which quantization occurs. The value range is [-D, D-1], where D is the number of dimensions of x. The default value is `-1`.
- **`round_mode`** (`str`): Optional. Specifies the rounding mode used when converting quantization results to the target data type. The default value is `"rint"`. `"rint"` rounds to the nearest value, selecting the result with an even least significant bit when equidistant; `"round"` uses standard rounding; `"floor"` rounds toward negative infinity.
  - When `dst_type` is `torch_npu.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2`, the supported values are `"rint"`, `"floor"`, and `"round"`.
  - When `dst_type` is `torch.float8_e4m3fn` or `torch.float8_e5m2`, only `"rint"` is supported.
- **`dst_type`** (`torch.dtype` or `int`): Optional. Specifies the data type of the quantized output y. Supported types are `torch.float8_e5m2`, `torch.float8_e4m3fn`, `torch_npu.float4_e2m1fn_x2`, and `torch_npu.float4_e1m2fn_x2`, with the default value being `torch_npu.float4_e2m1fn_x2`. The corresponding integer enum values can also be used, for example, `291` (`torch.float8_e5m2`), `292` (`torch.float8_e4m3fn`), `296` (`torch_npu.float4_e2m1fn_x2`), and `297` (`torch_npu.float4_e1m2fn_x2`).
- **`block_size`** (`int`): Optional. Specifies the number of elements to quantize at a time. When `scale_alg` is not 3, it must be a multiple of 32, with a value range of (0, 1024], and the default value is `32`. When `scale_alg` is 3, it must be explicitly set to 16. When `scale_alg` is 2, only the value 32 is supported. When the data type of `input` is `torch.float32`, only the value 32 is supported, and the size of the dimension corresponding to `axis` must not be less than 32.
- **`scale_alg`** (`int`): Optional. Specifies the algorithm for calculating `mxscale`. The default value is `0`. Value range: 0 represents Scenario 1, 1 represents Scenario 2, 2 represents Scenario 3, 3 represents Scenario 4 (NVFP4).
  - When `dst_type` is `torch_npu.float4_e1m2fn_x2`, only 0 is supported.
  - When `dst_type` is `torch_npu.float4_e2m1fn_x2`, the supported values are `0`, `2`, and `3`.
  - When `dst_type` is `torch.float8_e4m3fn` or `torch.float8_e5m2`, only 0 and 1 are supported.
- **`dst_type_max`** (`float`): Optional. Specifies the maximum representable value of the target data type. Supported values are 0.0 and 6.0-12.0. When set to 0.0, the maximum value representable by the target precision is used. When set between 6.0-12.0, the supplied value is used. The default value is `0.0`. This setting is only supported when `dst_type` is `torch_npu.float4_e2m1fn_x2` and `block_size` is 32; in NVFP4 mode, it must be 0.0.
- **`max_low_bound`** (`float`): Optional. The lower bound clamp value for the maximum absolute value calculated in each block. The default value of 0.0 means no clamping is performed. It is effective only when `scale_alg` is 1 or 3; in other modes, it must be 0.0. NVFP4 mode requires that this value, after conversion to FP32, be a finite non-negative number. The value must be non-negative. When greater than 0, the maximum absolute value of each block will be compared with `max_low_bound`, and the larger value will be used for scale calculation.

## Return Values

- **`y`** (`Tensor`): Quantized output tensor. When `dst_type` is `torch.float8_e4m3fn` or `torch.float8_e5m2`, the data type of y corresponds to `dst_type`, and the shape is the same as that of the input `input`. When `dst_type` is `torch_npu.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2`, the actual data type of y is `torch.uint8`, and the last dimension of the shape is half the last dimension of `input` (every two FP4 values are packed into one `torch.uint8`). To view the specific values, unpack it.
- **mxscale** (`Tensor`): The quantization scale corresponding to each group. When `scale_alg` is 3, the logical data type is `torch.float8_e4m3fn`, and in other modes, it is `torch.float8_e8m0fnu`. The actual returned data type is always `torch.uint8`. The shape of `mxscale` has one more dimension than the input `input`. The last dimension is 2, and the size along the `axis` dimension is the logarithm of the number of groups `ceil(ceil(input.shape[axis] / block_size) / 2)`. If the number of groups is odd, a position with value 0 is padded. When `axis` is a non-terminal axis, the `mxscale` output needs to interleave every two rows of data.

## Constraints

- This API can be used in inference scenarios.
- This API supports single-operator mode and graph mode.
- NVFP4 mode calls `aclnnDynamicMxQuantV3`. If this API is unavailable, it returns an unsupported error and does not fall back to V2. The underlying layer needs to provide a CANN operator package containing the NVFP4 implementation. The input should be FP16/BF16 with rank 1-7, `axis` can only be -1 or a positive index of the last dimension, and `dst_type` can only be `torch_npu.float4_e2m1fn_x2`.
- When `dst_type` is `torch_npu.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2`, the last dimension of `input` must be even.
- Shape constraints between the input `input` and the output `mxscale`:
  - rank(mxscale) = rank(x) + 1
  - axis_change = axis if axis >= 0 else axis + rank(x)
  - mxscale.shape[axis_change] = ceil(ceil(x.shape[axis] / block_size) / 2)
  - mxscale.shape[-1] = 2
  - Other dimensions are the same as those of the input x.

## Example

- Single-operator call

    ```python
    # Construct the tensor to be quantized, and calculate the MX quantization results and scaling factors in blocks along the specified axis.
    import torch
    import torch_npu

    def dynamic_mx_quant_test(x_dtype, dst_type):
        # Construct the x tensor.
        x = torch.randn((16, 256), dtype=x_dtype).npu()
        y_tmp, mxscale = torch_npu.npu_dynamic_mx_quant(x, axis=-1, round_mode="rint", dst_type=dst_type, block_size=32, scale_alg=0)
        y = y_tmp.cpu()
        mxscale = mxscale.cpu()
        print("DynamicMxQuant result:")
        print("x:\n", x)
        print("y:\n", y)
        print("mxscale:\n", mxscale)
    if __name__ == "__main__":
        dynamic_mx_quant_test(torch.bfloat16, torch.float8_e4m3fn)
    ```

- Graph mode call

    ```python
    # Construct the tensor to be quantized, and calculate the MX quantization results and scaling factors in blocks along the specified axis.
    import torch
    import torch_npu
    import torchair

    class DynamicMxQuantModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, axis=-1, round_mode='rint', dst_type=torch_npu.float8_e5m2, block_size=32, scale_alg=0):
            return torch_npu.npu_dynamic_mx_quant(x, axis=axis, round_mode=round_mode, dst_type=dst_type, block_size=block_size, scale_alg=scale_alg)

    def dynamic_mx_quant_test(x_dtype, dst_type):
        # Construct the x tensor.
        x = torch.randn((16, 256), dtype=x_dtype).npu()
        model = DynamicMxQuantModel()
        model.to('npu')
        config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
        y_tmp, mxscale = model(x, axis=-1, dst_type=dst_type, block_size=32, scale_alg=0)
        y = y_tmp.cpu()
        mxscale = mxscale.cpu()
        print("DynamicMxQuant result:")
        print("x:\n", x)
        print("y:\n", y)
        print("mxscale:\n", mxscale)
    if __name__ == "__main__":
        dynamic_mx_quant_test(torch.float16, torch.float8_e5m2)
    ```

- NVFP4 Call

    ```python
    import torch
    import torch_npu

    x = torch.randn((2, 18), dtype=torch.bfloat16, device="npu")
    y, mxscale = torch_npu.npu_dynamic_mx_quant(
        x, scale_alg=3, block_size=16, round_mode="rint", max_low_bound=0.0
    )
    # y: uint8, shape (2, 9); mxscale: E4M3FN raw bits, returned as uint8, shape (2, 1, 2).
    ```
