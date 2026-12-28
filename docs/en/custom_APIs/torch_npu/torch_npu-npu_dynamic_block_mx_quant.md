# torch_npu.npu_dynamic_block_mx_quant

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- Description: Quantizes input variables in units of basic blocks (32*32) using MX and converts them to the target data type.

    In each basic block, a different scale algorithm is used according to the value of `scale_alg` to calculate the quantization parameter `scale` (1\*1) of the current block. It is broadcast to `scale1` (32\*1) and `scale2` (1\*32) for output. At the same time, each number in the basic block is divided by `scale` and converted to the corresponding `dst_type` according to `round_mode` to obtain the quantization result `y`.

- Formulas:
  - Scenario 1, when `scale_alg` is 0:
    - The input is grouped by data blocks (32\*32) as basic blocks. The numbers in a data block $\{\{V_i\}_{i=1}^{32*32}\}$ are quantized into $\{scale, \{P_i\}_{i=1}^{32*32}\}$.

      $$
      shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
      scale = 2^{shared\_exp} \\
      P_i = cast\_to\_dst\_type(V_i/scale, round\_mode), \space i\space from\space 1\space to\space 32*32
      $$

    - At the same time, broadcast scale (1*1) to scale1 (32*1) and scale2 (1*32) as outputs `scale1_out` and `scale2_out`, and the quantized $P_i$ is combined according to the positions of the corresponding $V_i$ to form the output y.

    - emax: Exponent bit of the maximum normal number of the corresponding data type.

      | dst_type | emax |
      | :---: | :---: |
      | `torch_npu.float4_e2m1fn_x2` | 2 |
      | `torch_npu.float4_e1m2fn_x2` | 0 |
      | `torch.float8_e4m3fn` | 8 |
      | `torch.float8_e5m2` | 15 |

  - Scenario 2, when `scale_alg` is 2, only the `torch_npu.float4_e2m1fn_x2` type is involved:
    - The input is still divided into 32 × 32 blocks. For each 2D block, the following formula treats it as a vector containing $k=32\times32$ elements and calculates a separate block scaling factor $S_{fp32}^b$. All elements in the block are then mapped to the target low-precision type `torch_npu.float4_e2m1fn_x2` by using the same $S_{fp32}^b$. The scale storage type is `torch.float8_e8m0fnu`. If the final block has fewer than 32 rows or columns, the missing positions are treated as `0`, and the scaling factor is calculated as for a complete block.
    - Find the maximum absolute value in the block:

      $$
      Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
      $$

    - When `dst_type_max` is not 0, the scale is calculated by using the passed value. When `dst_type_max` is 0, the maximum value of the target data type is used.
    - Map FP32 to the range representable by the target data type:

      $$
      S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{dst\_type\_max}
      $$

    - Convert the block scaling factor $S_{fp32}^b$ to the scaling value $S_{ue8m0}^b$ representable in FP8 format.
    - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the floating-point block scaling factor $S_{fp32}^b$.
    - To prevent overflow during quantization, round the exponent up and keep it within the range representable by FP8:

      $$
      E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, } E_{int}^b < 254, \text{ and } M_{fixp}^b > 0 \\ E_{int}^b, & \text{otherwise} \end{cases}
      $$

    - Calculate the block scaling factor: $S_{ue8m0}^b=2^{E_{int}^b}$
    - Calculate the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
    - Apply it to the final quantization step. For each element in the block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final quantization result is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ represents the block scaling factor, that is, $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ represents the quantized data in the block.

## Prototype

```python
torch_npu.npu_dynamic_block_mx_quant(input, *, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0, dst_type_max=0.0) -> (Tensor, Tensor, Tensor)
```

### Writing to preallocated outputs

```python
torch_npu.npu_dynamic_block_mx_quant.out(input, *, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2, scale_alg=0, dst_type_max=0.0, out) -> None
```

The `.out` overload writes directly to preallocated tensors in single-operator (eager) mode.

## Parameters

- **`input`** (`Tensor`): Required. Data to be quantized. The data type can be `torch.float16` or `torch.bfloat16`. The shape can have 2 or 3 dimensions. Non-contiguous tensors are supported. The data layout can be ND. When `dst_type` is `torch_npu.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2`, the last dimension of `input` must be even. Empty tensors are not supported.
- **`*`**: Pass the parameters after `*` by keyword.
- **`round_mode`** (`str`): Optional. Specifies the rounding mode used when casting the quantization result to the data type of output `y`. The default value is `"rint"`.
  - When `dst_type` is `torch_npu.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2`, the supported values are `"rint"`, `"floor"`, and `"round"`.
  - When `dst_type` is `torch.float8_e5m2` or `torch.float8_e4m3fn`, only `"rint"` is supported.
- **`dst_type`** (`torch.dtype` or `int`): Optional. Specifies the data type of the output `y`. Supported types are `torch.float8_e5m2`, `torch.float8_e4m3fn`, `torch_npu.float4_e2m1fn_x2`, and `torch_npu.float4_e1m2fn_x2`. The default type is `torch_npu.float4_e2m1fn_x2`.
- **`scale_alg`** (`int`): Optional. Scale calculation method. The default value is `0`. The value range is 0 (scenario 1) or 2 (scenario 2). When `dst_type` is `torch_npu.float4_e1m2fn_x2`, `torch.float8_e5m2`, or `torch.float8_e4m3fn`, only 0 is supported.
- **`dst_type_max`** (`float`): Optional. Maximum value of the target data type. The default value is `0.0`. This value can be set only when `scale_alg`=2 and `dst_type` is `torch_npu.float4_e2m1fn_x2`. Currently, only 0.0, 6.0, and 7.0 are supported.
- **`out`** (`Sequence[Tensor]`): Required keyword argument for `.out`. Pass three preallocated tensors in the order `(y, scale1_out, scale2_out)`. Their shapes and data types must match the default overload's return values. Each tensor must be contiguous, in an NPU base format, and on the same device as `input`. The outputs must not overlap each other or `input` in memory.

## Return Values

The default overload returns the following three tensors in order.

- **y** (`Tensor`): Quantization result. Generally, its shape is the same as `input`, and the data type is specified by `dst_type`. When using `torch_npu.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2`, it returns a `torch.uint8` tensor, with each element packing two FP4 values, so the last dimension is half the length of the input.
- **`scale1_out`** (`Tensor`): Quantization scales for groups on the last axis. For input shape `(..., M, N)`, the output shape is `(..., M, ceil(N / 64), 2)`. Each group of 32 elements on the last axis has one scale. An odd number of groups is padded with a zero. The logical data type is `torch.float8_e8m0fnu`, and the storage data type is `torch.uint8`. Convert the data type to view the scale values.
- **`scale2_out`** (`Tensor`): Scaling factors for each group along the -2 axis. Its logical data type is `torch.float8_e8m0fnu`, and the actual storage type is `torch.uint8`. If the `input` shape is `(..., M, N)`, the output shape will be `(..., ceil(M / 64), N, 2)`. Every 32 elements along the -2 axis correspond to one scaling factor, with every two groups interleaved. If the number of groups is odd, it is padded with 0.

The `.out` overload writes to the tensors in `out`, preserves their shapes and storage addresses, and returns `None`.

## Constraints

- This API can be used in inference scenarios.
- The default overload supports single-operator mode and graph mode.
- When the output target type is `torch_npu.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2`, the last dimension of `input` must be even.
- Shape constraints between the input `input` and the outputs `scale1_out` and `scale2_out`:
  - rank(scale1_out) = rank(input) + 1
  - rank(scale2_out) = rank(input) + 1
  - scale1_out.shape[-2] = ceil(input.shape[-1] / 64)
  - scale2_out.shape[-3] = ceil(input.shape[-2] / 64)
  - scale1_out.shape[-1] = 2
  - scale2_out.shape[-1] = 2
  - Other dimensions are identical to those of `input`.
  - For an input of shape `[B, M, N]`, when the target type is FP8, `y` has shape `[B, M, N]`; when the target type is FP4, each byte packs two values and `y` has shape `[B, M, N / 2]`. In both cases, `scale1_out` has shape `[B, M, ceil(N / 64), 2]` and `scale2_out` has shape `[B, ceil(M / 64), N, 2]`.

## Example

- Single-operator call

    ```python
    # round_mode controls the quantization rounding, and dst_type specifies the target type for quantization. The two scales correspond to the blocks divided along the two axes.
    import torch
    import torch_npu

    def dynamic_block_mx_quant_test(x_dtype, round_mode, dst_type, scale_alg, dst_type_max):
        # Construct the x tensor.
        x = torch.randn((1, 4), dtype=x_dtype).npu()
        y_tmp, scale1_tmp, scale2_tmp = torch_npu.npu_dynamic_block_mx_quant(x, round_mode=round_mode,
        dst_type=dst_type,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max)
        y = y_tmp.cpu()
        scale1 = scale1_tmp.cpu()
        scale2 = scale2_tmp.cpu()
        print("DynamicBlockMxQuant result:")
        print("x:\n", x)
        print("y:\n", y)
        print("scale1:\n", scale1)
        print("scale2:\n", scale2)

    if __name__ == "__main__":
        dynamic_block_mx_quant_test(torch.bfloat16, 'rint', torch_npu.float4_e2m1fn_x2, 0, 0.0)
    ```

- Write to preallocated outputs with `.out`

    ```python
    import torch
    import torch_npu

    x = torch.randn((65, 97), device="npu", dtype=torch.bfloat16)
    m, n = x.shape
    y = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scale1_out = torch.empty((m, (n + 63) // 64, 2), device=x.device, dtype=torch.uint8)
    scale2_out = torch.empty(((m + 63) // 64, n, 2), device=x.device, dtype=torch.uint8)

    torch_npu.npu_dynamic_block_mx_quant.out(
        x, dst_type=y.dtype, out=(y, scale1_out, scale2_out)
    )
    ```

- Graph mode call

    ```python
    # round_mode controls the quantization rounding, and dst_type specifies the target type for quantization. The two scales correspond to the blocks divided along the two axes.
    import torch
    import torch_npu
    import torchair

    class DynamicBlockMxQuantModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, round_mode='rint', dst_type=torch_npu.float4_e1m2fn_x2, scale_alg=0, dst_type_max=0.0):
            return torch_npu.npu_dynamic_block_mx_quant(x, round_mode=round_mode, dst_type=dst_type, scale_alg=scale_alg, dst_type_max=dst_type_max)

    def dynamic_block_mx_quant_test(x_dtype, round_mode, dst_type, scale_alg, dst_type_max):
        # Construct the x tensor.
        x = torch.randn((1, 4), dtype=x_dtype).npu()
        model = DynamicBlockMxQuantModel()
        model.to('npu')
        config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
        y_tmp, scale1_tmp, scale2_tmp = model(x, round_mode=round_mode, dst_type=dst_type, scale_alg=scale_alg, dst_type_max=dst_type_max)
        y = y_tmp.cpu()
        scale1 = scale1_tmp.cpu()
        scale2 = scale2_tmp.cpu()
        print("DynamicBlockMxQuant result:")
        print("x:\n", x)
        print("y:\n", y)
        print("scale1:\n", scale1)
        print("scale2:\n", scale2)

    if __name__ == "__main__":
        dynamic_block_mx_quant_test(torch.bfloat16, "rint", torch_npu.float4_e2m1fn_x2, 0, 0.0)
    ```
