# torch_npu.npu_quant_matmul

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
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

- Performs quantized matrix multiplication, supporting at least 2D and at most 6D input.

- Formulas:

  In the formula, x1Scale, x2Scale, and yScale correspond to the parameters `pertoken_scale`, `scale`, and `y_scale`, respectively. x2Offset and yOffset are both provided by the parameter `offset`, and the specific meaning is determined by the quantization scenario. For details about quantization modes, see [Quantization Introduction](https://gitcode.com/cann/ops-math/blob/9.2.0/docs/en/context/quant_mode_introduction.md) in the *CANN Operator Library*.

  <!-- npu="A3,910b" id5 -->
  - Atlas A2 products, Atlas A3 products:

    The K-C, K-T, T-C, T-T, G-B, and K-G quantization modes are supported. For the input and output data type combinations of different quantization modes, see [Constraints](#constraints).

    <details>

    <summary><strong>K-G quantization mode</strong></summary>

      - `x1` is `torch.int8`, `x2` is `torch.int32`, x1Scale is `torch.float32`, x2Scale is `torch.uint64`/`torch.int64`, and yOffset is `torch.float32`:

        $$
        out = ((x1 \mathbin{@} (x2 * \text{x2Scale})) + \text{yOffset}) * \text{x1Scale}
        $$

      - `x1` and `x2` are `torch_npu.int4`, x1Scale and x2Scale are `torch.float32`, x2Offset is `torch.float16`, and `out` is `torch.float16`/`torch.bfloat16` (pertoken-pergroup asymmetric quantization):

        $$
        out = \text{x1Scale} * \text{x2Scale} * (x1 \mathbin{@} x2 - x1 \mathbin{@} \text{x2Offset})
        $$

    </details>

    <details>

    <summary><strong>K-C and K-T quantization modes</strong></summary>

      - With x1Scale and without bias:

        $$
        out = x1 \mathbin{@} x2 * \text{x2Scale} * \text{x1Scale}
        $$

      - With x1Scale, where bias is `torch.int32` (no offset in this scenario):

        $$
        out = (x1 \mathbin{@} x2 + bias) * \text{x2Scale} * \text{x1Scale}
        $$

      - With x1Scale, where bias is `torch.bfloat16`/`torch.float16`/`torch.float32` (no offset in this scenario):

        $$
        out = x1 \mathbin{@} x2 * \text{x2Scale} * \text{x1Scale} + bias
        $$

    </details>

    <details>

    <summary><strong>T-C and T-T quantization modes</strong></summary>

      - Without x1Scale and bias:

        $$
        out = x1 \mathbin{@} x2 * \text{x2Scale} + \text{x2Offset}
        $$

      - When `bias` is `torch.int32`:

        $$
        out = (x1 \mathbin{@} x2 + bias) * \text{x2Scale} + \text{x2Offset}
        $$

      - When `bias` is `torch.bfloat16` or `torch.float32` (without `offset`):

        $$
        out = x1 \mathbin{@} x2 * \text{x2Scale} + bias
        $$

    </details>

    <details>

    <summary><strong>G-B quantization mode</strong></summary>

      `x1` and `x2` are `torch.int8`, x1Scale and x2Scale are `torch.float32`, bias is `torch.float32`, and `out` is `torch.bfloat16` (per-group per-block quantization):

      $$
      out = (x1 \mathbin{@} x2) * \text{x1Scale} * \text{x2Scale} + bias
      $$

    </details>
  <!-- end id5 -->
  <!-- npu="310p" id6 -->
  - Atlas inference products:

    The K-C quantization mode is supported. For the input and output data type combinations of different quantization modes, see [Constraints](#constraints).

    <details>

    <summary><strong>K-C quantization mode</strong></summary>

      - With x1Scale and without bias:

        $$
        out = x1 \mathbin{@} x2 * \text{x2Scale} * \text{x1Scale}
        $$

      - With x1Scale, where bias is `torch.int32` (no offset in this scenario):

        $$
        out = (x1 \mathbin{@} x2 + bias) * \text{x2Scale} * \text{x1Scale}
        $$

    </details>
  <!-- end id6 -->
  <!-- npu="950" id7 -->
  - Ascend 950PR&950DT products:

    The T-C, T-T, K-C, K-T, G-B, B-B, MX, T-CG, and K-G quantization modes are supported. For the input and output data type combinations of different quantization modes, see [Constraints](#constraints).

    <details>

    <summary><strong>K-G quantization mode</strong></summary>

      `x1` and `x2` are `torch_npu.int4`, x1Scale and x2Scale are `torch.float32`, x2Offset is `torch.float16`, and `out` is `torch.float16`/`torch.bfloat16` (pertoken-pergroup asymmetric quantization):

      $$
      out = \text{x1Scale} * \text{x2Scale} * (x1 \mathbin{@} x2 - x1 \mathbin{@} \text{x2Offset})
      $$

    </details>

    <details>

    <summary><strong>T-C and T-T quantization modes</strong></summary>

      - `x1` and `x2` are `torch.int8`, there is no x1Scale, x2Scale is `torch.int64`/`torch.uint64`, the optional parameter x2Offset is `torch.float32`, and the optional parameter bias is `torch.int32`:

        $$
        out = (x1 \mathbin{@} x2 + bias) * \text{x2Scale} + \text{x2Offset}
        $$

      - The parameters satisfy any of the following conditions:
        - `x1` and `x2` are `torch.int8`, there is no x1Scale, x2Scale is `torch.int64`/`torch.uint64`, and the optional parameter bias is `torch.int32`;
        - `x1` and `x2` are `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.hifloat8`, there is no x1Scale, x2Scale is `torch.int64`/`torch.uint64`, and the optional parameter bias is `torch.float32`;
        - `x1` and `x2` are `torch_npu.int4`, there is no x1Scale, x2Scale is `torch.int64`/`torch.uint64`, and the optional parameter bias is `torch.int32`.

        $$
        out = (x1 \mathbin{@} x2 + bias) * \text{x2Scale}
        $$

      - `x1` and `x2` are `torch.int8`, there is no x1Scale, x2Scale is `torch.bfloat16`/`torch.float32`, and the optional parameter bias is `torch.bfloat16`/`torch.float32`:

        $$
        out = x1 \mathbin{@} x2 * \text{x2Scale} + bias
        $$

      - `x1` and `x2` are `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.hifloat8`, x1Scale and x2Scale are `torch.float32`, and the optional parameter bias is `torch.float32`:

        $$
        out = x1 \mathbin{@} x2 * \text{x2Scale} * \text{x1Scale} + bias
        $$

    </details>

    <details>

    <summary><strong>K-C and K-T quantization modes</strong></summary>

      - The parameters satisfy any of the following conditions:
        - `x1` and `x2` are `torch.int8`, x1Scale is `torch.float32`, x2Scale is `torch.bfloat16`/`torch.float32`, and the optional parameter bias is `torch.int32`;
        - `x1` and `x2` are `torch_npu.int4`, x1Scale is `torch.float32`, x2Scale is `torch.bfloat16`/`torch.float32`, and the optional parameter bias is `torch.int32`.

        $$
        out = (x1 \mathbin{@} x2 + bias) * \text{x2Scale} * \text{x1Scale}
        $$

      - The parameters satisfy any of the following conditions:
        - `x1` and `x2` are `torch.int8`, x1Scale is `torch.float32`, x2Scale is `torch.bfloat16`/`torch.float32`, and the optional parameter bias is `torch.bfloat16`/`torch.float32`;
        - `x1` and `x2` are `torch.int8`, x1Scale is `torch.float32`, x2Scale is `torch.float32`, and the optional parameter bias is `torch.float16`/`torch.float32`;
        - `x1` and `x2` are `torch_npu.int4`, x1Scale is `torch.float32`, x2Scale is `torch.bfloat16`/`torch.float32`, and the optional parameter bias is `torch.bfloat16`/`torch.float32`;
        - `x1` and `x2` are `torch_npu.int4`, x1Scale is `torch.float32`, x2Scale is `torch.float32`, and the optional parameter bias is `torch.float16`/`torch.float32`;
        - `x1` and `x2` are `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.hifloat8`, x1Scale and x2Scale are `torch.float32`, and the optional parameter bias is `torch.float32`.

        $$
        out = x1 \mathbin{@} x2 * \text{x2Scale} * \text{x1Scale} + bias
        $$

    </details>

    <details>

    <summary><strong>G-B, B-B, and MX quantization modes</strong></summary>

      $$
      out[m,n] = \sum_{j=0}^{kLoops-1} \left(\left(\sum_{k=0}^{gsK-1} \text{x1Slice} * \text{x2Slice}\right) * \left(\text{x1Scale}[m/gsM,j] * \text{x2Scale}[j,n/gsN]\right)\right) + bias[n]
      $$

      In the formula, gsM, gsN, and gsK represent groupSizeM, groupSizeN, and groupSizeK, respectively. x1Slice represents the vector of the mth row of x1 with a length of groupSizeK, and x2Slice represents the vector of the nth column of x2 with a length of groupSizeK. The K axis is sliced starting from j * groupSizeK, where j is in the range $[0, kLoops)$, $kLoops = \lceil K / groupSizeK \rceil$, and K is the length of the K axis. A final slice whose length is less than groupSizeK is supported. For the G-B, B-B, and MX quantization modes, `[groupSizeM, groupSizeN, groupSizeK]` supports only `[1, 128, 128]`, `[128, 128, 128]`, and `[1, 1, 32]`, respectively.

      The support situation under different quantization modes is explained as follows:

      - `bias` support: `bias` is supported only in G-B quantization scenarios with `torch.int8` input and MX quantization scenarios. `bias` is not supported in other G-B quantization scenarios and in B-B quantization scenarios (when `bias` is not provided, it is treated as `0`).
      - MX quantization scale storage: MX quantization scales are stored in groups of 64 elements along the K-axis (total ceil(K/64) groups). The last two elements of each group correspond to the scaling factors of the two quantization groups within the group, that is, the scale used for the j-th quantization group is $x1Scale[m, \lfloor j/2 \rfloor, j \bmod 2]$ and $x2Scale[\lfloor j/2 \rfloor, n, j \bmod 2]$. The above are logical indexes in the formula: when the batch axis is omitted, the ND of the left `pertoken_scale` is stored as $(M, R, 2)$, and the ND of the right `scale` is stored as $(R, N, 2)$($R=\lceil K/64 \rceil$). The actual storage axis order varies with input arrangement. For example, in the MX fake-quantization transpose weight scenario, the ND of `scale` is stored as $(N, R, 2)$ (the grouped axis is in the second dimension). See Table 8 in [Constraint Explanation](#constraints) for details. Under MX quantization, gsM = gsN=1, gsK = 32.

    </details>

    <details>

    <summary><strong>T-CG quantization mode</strong></summary>

      $$
      out = (x1 \mathbin{@} (x2 * \text{x2Scale})) * \text{yScale}
      $$

      Among them, x1 is `torch.float8_e4m3fn`, x2 is `torch_npu.float4_e2m1fn_x2`, x2Scale is `torch.float16`/`torch.bfloat16`, yScale is `torch.int64`/`torch.uint64`, and the type of out is consistent with the type of x2Scale. x2 uses per-group quantization, and the output undergoes per-channel dequantization.

    </details>
  <!-- end id7 -->

## Prototype

```python
torch_npu.npu_quant_matmul(x1, x2, scale, *, offset=None, pertoken_scale=None, bias=None, output_dtype=None, x1_dtype=None, x2_dtype=None, pertoken_scale_dtype=None, scale_dtype=None, group_sizes=None, y_scale=None) -> Tensor
```

`*` serves as a syntax separator: the parameters following it (`offset`, `pertoken_scale`, and `bias`) only support keyword (key-value) arguments. The parameters before it (`x1`, `x2`, `scale`) are positional arguments, but can also be passed by name.

## Parameters

The following data types and dimensions describe the union of support across products. Product-specific constraints are provided under each parameter.

- **`x1`** (`Tensor`): Required. Input tensor representing the left matrix in matrix multiplication. The data layout can be ND. The data type can be `torch.int8`, `torch.int32`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, or `torch_npu.float4_e2m1fn_x2`. The shape can have 2 to 6 dimensions.

  <!-- npu="310p" id8 -->
  - Atlas inference products: The data type can be `torch.int8`.
  <!-- end id8 -->
  <!-- npu="910b,A3" id9 -->
  - Atlas A2 products and Atlas A3 products: The data type can be `torch.int8` or `torch.int32`. `torch.int32` represents matrix multiplication of `torch_npu.int4` data, and each `torch.int32` value stores eight `torch_npu.int4` values.
  <!-- end id9 -->
  <!-- npu="950" id11 -->
  - Ascend 950PR&950DT products: The data type can be `torch.int8`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, `torch_npu.float4_e2m1fn_x2`, or `torch.int32`.
    - `torch.int32` represents matrix multiplication of `torch_npu.int4` data, and each `torch.int32` value stores eight `torch_npu.int4` values.
    - For `torch_npu.hifloat8` and `torch_npu.float4_e2m1fn_x2` carried by `torch.uint8`/`torch.int8`, set the optional parameter `x1_dtype` to the corresponding type. The dtype of `x1` itself then no longer takes effect, but `x1` must still have an 8-bit data type to ensure the correct shape. In PyTorch 2.8 and later single-operator (eager) mode, a native `torch.float4_e2m1fn_x2` tensor can be passed directly, in which case `x1_dtype` can retain its default value `None`. In graph mode, `torch_npu.float4_e2m1fn_x2` must be passed explicitly.
    - When the data type is `torch_npu.float4_e2m1fn_x2`, two FP4 values are packed into one 8-bit value.
  <!-- end id11 -->

- **`x2`** (`Tensor`): Required. Input tensor representing the right matrix in matrix multiplication. The data layout can be ND. For FRACTAL_NZ constraints, see [Constraints](#constraints). The data type can be `torch.int8`, `torch.int32`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, `torch_npu.float4_e2m1fn_x2`, or `torch.float32`. The shape can have 2 to 6 dimensions.

  <!-- npu="310p" id12 -->
  - Atlas inference products: The data type can be `torch.int8`.
  <!-- end id12 -->
  <!-- npu="910b,A3" id13 -->
  - Atlas A2 products and Atlas A3 products: The data type can be `torch.int8` or `torch.int32`. `torch.int32` carries packed `torch_npu.int4` data. It is usually the same as the data type of `x1`. K-G quantization also supports `x1` as `torch.int8` and `x2` as `torch.int32`. For the specific combinations, see [A2/A3 grouped quantization parameter combinations](#a2-a3-grouped-quantization-parameter-combination).
  <!-- end id13 -->
  <!-- npu="950" id15 -->
  - Ascend 950PR&950DT products: The data type can be `torch.int8`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, `torch_npu.float4_e2m1fn_x2`, `torch.float32`, or `torch.int32`.
      - For `torch_npu.hifloat8` and `torch_npu.float4_e2m1fn_x2` carried by `torch.uint8`/`torch.int8`, set the optional parameter `x2_dtype` to the corresponding type. The dtype of `x2` itself then no longer takes effect, but `x2` must still have an 8-bit data type to ensure the correct shape. In PyTorch 2.8 and later single-operator (eager) mode, a native `torch.float4_e2m1fn_x2` tensor can be passed directly, in which case `x2_dtype` can retain its default value `None`. In graph mode, `torch_npu.float4_e2m1fn_x2` must be passed explicitly.
      - When the data type is `torch_npu.float4_e2m1fn_x2`, two FP4 values are packed into one 8-bit value.
      - When the data type is `torch.float32`, the input `torch_npu.float4_e2m1fn_x2` data is carried by `torch.float32`. For details, see the example in [torch_npu.npu_convert_weight_to_int4pack](torch_npu-npu_convert_weight_to_int4pack.md).
      - FRACTAL_NZ data layout support scenarios:
        - Full quantization scenarios: data type `torch.int8` (T-C, T-T, K-C, or K-T quantization only), `torch_npu.hifloat8` (T-C, T-T, K-C, K-T, G-B, or B-B quantization), `torch.float8_e4m3fn` (MX full quantization, T-C, T-T, K-C, K-T, G-B, or B-B quantization), or `torch_npu.float4_e2m1fn_x2` (MX full quantization).
        - Fake-quantization scenarios: MX fake quantization, or T-CG fake quantization with data type `torch.float32`.
  <!-- end id15 -->

- **`scale`** (`Tensor`): Required. Quantization scale, corresponding to x2Scale in the calculation formula. To pass an encoded floating-point `scale`, call `torch_npu.npu_trans_quant_param` in advance. In eager mode, this API returns `torch.int64`; in TorchAir graph mode, the output of the corresponding GE node is `torch.uint64`. For the packed INT4 combinations in Table 3, a `scale` of data type `torch.uint64` that already contains a valid encoding is also accepted. The data layout can be ND. Scenarios such as MX full quantization also support the FRACTAL_NZ layout (ScaleNZ); for applicable conditions, see the ScaleNZ constraints in [Constraints](#constraints). For multidimensional shape and dtype constraints, see [Constraints](#constraints). The data type can be `torch.float32`, `torch.int64`, `torch.uint64`, `torch.bfloat16`, `torch.float16`, or `torch.float8_e8m0fnu`. The shape can have 1 to 7 dimensions; in MX full quantization scenarios, it is the number of batch axes of `x2` plus 3, and in other scenarios, see the product-specific constraints.

  <!-- npu="310p" id16 -->
  - Atlas inference products: The data type can be `torch.float32` or `torch.int64`. The shape must be 1D `(t,)`, where `t=1` or `n`, and `n` is the last dimension of `x2`.
  <!-- end id16 -->
  <!-- npu="910b,A3" id17 -->
  - Atlas A2 products and Atlas A3 products: In standard scenarios, the data type can be `torch.float32`, `torch.int64`, or `torch.bfloat16`, and the shape is 1D `(t,)`, where `t=1` or `n`, and `n` is the last dimension of `x2`. For the dtype and shape in G-B and K-G quantization scenarios, see [A2/A3 grouped quantization parameter combinations](#a2-a3-grouped-quantization-parameter-combination).
  <!-- end id17 -->
  <!-- npu="950" id19 -->
  - Ascend 950PR&950DT products: The data type can be `torch.float32`, `torch.int64`, `torch.uint64`, `torch.float16`, `torch.bfloat16`, or `torch.float8_e8m0fnu`. In eager mode, a native `torch.float8_e8m0fnu` tensor can retain the default `scale_dtype` value `None`. When `torch.uint8`/`torch.int8` is used to carry the E8M0 encoding, set the optional parameter `scale_dtype` to `torch_npu.float8_e8m0fnu`. The dtype of `scale` itself then no longer takes effect, but `scale` must still have an 8-bit data type to ensure the correct shape. In graph mode, MX quantization scenarios must explicitly pass both `pertoken_scale_dtype` and `scale_dtype` as `torch_npu.float8_e8m0fnu`. The shape can be 1D or multidimensional. In 1D scenarios, the shape must be `(t,)`, where `t=1` or `n`, and `n` matches the n of `x2`. For multidimensional shape and dtype constraints and the ScaleNZ shape, transposition, and calling-mode requirements, see [Constraints](#constraints).
    - FRACTAL_NZ (ScaleNZ) data layout support scenarios:
      - MX full quantization scenario: `x2` uses the FRACTAL_NZ layout (WeightNZ), and the data types of both `x1` and `x2` are `torch.float8_e4m3fn`, or both are `torch_npu.float4_e2m1fn_x2`.
      - MX fake-quantization scenario: `x1` is `torch.float8_e4m3fn`, `x2_dtype` is `torch_npu.float4_e2m1fn_x2`, and `x2` uses the FRACTAL_NZ layout.
  <!-- end id19 -->

- **`offset`** (`Tensor`): Optional. Adjusts the numerical offset after quantization and corresponds to x2Offset or yOffset in the calculation formula. The default value is `None`. Whether it is required and its values depend on the quantization mode. In the A4W4 asymmetric K-G quantization scenario, it is required, the data type must be `torch.float16`, and the shape is 2D and the same as `scale`; this 2D `offset` is supported only in eager mode, and Meta validation in graph mode accepts only 1D `torch.float32`. In A8W8 scenarios where the output data type is `torch.int8`, this parameter is optional, the data type can be `torch.float32`, and the shape is 1D `(t,)`, where `t=1` or `n`, and `n` matches the n of `x2`. In the K-G quantization scenario where `x1` is `torch.int8` and `x2` is `torch.int32`, use a 1D `torch.float32` tensor with shape `(n,)`, corresponding to yOffset in the formula; see [A2/A3 grouped quantization parameter combinations](#a2-a3-grouped-quantization-parameter-combination). In other scenarios, including G-B quantization, MX full quantization, and T-CG fake quantization, pass `None`. The data layout can be ND. The data type can be `torch.float16` or `torch.float32`. The shape can have 1 or 2 dimensions.
- **`pertoken_scale`** (`Tensor`): Optional. Scales the original values to match the quantized range and corresponds to x1Scale in the calculation formula. The default value is `None`. The data layout can be ND. For multidimensional shape and dtype constraints, see [Constraints](#constraints). The data type can be `torch.float32` or `torch.float8_e8m0fnu`. The shape can have 1 to 7 dimensions; in MX full quantization scenarios, it is the number of batch axes of `x1` plus 3, and in other scenarios, see the product-specific constraints.

  <!-- npu="310p" id20 -->
  - `pertoken_scale` is not supported on Atlas inference products.
  <!-- end id20 -->
  <!-- npu="910b,A3" id21 -->
  - Atlas A2 products and Atlas A3 products: The data type can be `torch.float32`. In standard scenarios, the shape is 1D `(m,)`, where `m` matches the m dimension of `x1`. For the shapes in G-B and K-G quantization scenarios, see [A2/A3 grouped quantization parameter combinations](#a2-a3-grouped-quantization-parameter-combination).
  <!-- end id21 -->
  <!-- npu="950" id23 -->
  - Ascend 950PR&950DT products: The data type can be `torch.float32` or `torch.float8_e8m0fnu`. In eager mode, a native `torch.float8_e8m0fnu` tensor can retain the default `pertoken_scale_dtype` value `None`. When `torch.uint8`/`torch.int8` is used to carry the E8M0 encoding, set the optional parameter `pertoken_scale_dtype` to `torch_npu.float8_e8m0fnu`. The dtype of `pertoken_scale` itself then no longer takes effect, but it must still have an 8-bit data type to ensure the correct shape. In graph mode, MX quantization scenarios must explicitly pass both `pertoken_scale_dtype` and `scale_dtype` as `torch_npu.float8_e8m0fnu`. The shape can be 1D or multidimensional. In 1D scenarios, the shape must be `(m,)` or `(1,)`. For multidimensional shape and dtype constraints, see [Constraints](#constraints).
  <!-- end id23 -->

- **`bias`** (`Tensor`): Optional. Bias term corresponding to bias in the calculation formula. The default value is `None`. The data layout can be ND. `n` matches the n of `x2`, and `batch` must equal the batch value derived after broadcasting `x1` and `x2`. When the output is 4D, 5D, or 6D, the shape of `bias` must be 1D `(n,)`. When the output is 3D, the shape can be 1D `(n,)` or 3D `(batch, 1, n)`. When the output is 2D, the shape can be 1D `(n,)` or 2D `(1, n)`; the 2D form is supported only in some quantization scenarios of some products, as described in the product-specific constraints below, and is not supported for A8W8 scenarios in graph mode, where `bias` supports only 1D or 3D. The data type can be `torch.int32`, `torch.bfloat16`, `torch.float16`, or `torch.float32`. The shape can have 1 to 3 dimensions.

  <!-- npu="310p,A3,910b" id82 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: When the output is 2D, `bias` supports only 1D `(n,)`; 2D `(1, n)` is not supported.
  <!-- end id82 -->
  <!-- npu="310p" id24 -->
  - Atlas inference products: The data type can be `torch.int32`.
  <!-- end id24 -->
  <!-- npu="910b,A3" id71 -->
  - Atlas A2 products and Atlas A3 products: The data type can be `torch.int32`, `torch.bfloat16`, `torch.float16`, or `torch.float32`.
  <!-- end id71 -->
  <!-- npu="950" id73 -->
  - Ascend 950PR&950DT products: The data type can be `torch.int32`, `torch.bfloat16`, `torch.float16`, or `torch.float32`. The shape can be 1D `(n,)`, 2D `(1, n)`, or 3D `(batch, 1, n)`. Note that when the output is 2D, the shape of `bias` can be 1D or 2D.
  <!-- end id73 -->

- **`output_dtype`** (`torch.dtype` or `int`): Optional. Data type of the output tensor. The default value is `None`, which means the output tensor data type is `torch.int8`. The data type can be `torch.int8`, `torch.float16`, `torch.bfloat16`, `torch.int32`, or `torch.float32`.

  <!-- npu="310p" id25 -->
  - Atlas inference products: The data type can be `torch.int8` or `torch.float16`.
  <!-- end id25 -->
  <!-- npu="910b,A3" id26 -->
  - Atlas A2 products and Atlas A3 products: The data type can be `torch.int8`, `torch.float16`, `torch.bfloat16`, or `torch.int32`.
  <!-- end id26 -->
  <!-- npu="950" id28 -->
  - Ascend 950PR&950DT products: The data type can be `torch.int8`, `torch.float16`, `torch.bfloat16`, `torch.float32`, or `torch.int32`.
  <!-- end id28 -->

- **`x1_dtype`** (`int`): Optional. Specifies the actual data type of `x1`. If a value is passed, the dtype of `x1` itself is ignored and the data in `x1` is treated as the specified type for computation. If no value is passed, the dtype of `x1` is used. The default value is `None`. When `torch.uint8`/`torch.int8` is used to carry FP4 encoding, `torch_npu.float4_e2m1fn_x2` must be passed explicitly. In PyTorch 2.8 and later single-operator (eager) mode, passing a native `torch.float4_e2m1fn_x2` tensor allows the default value `None` to be retained. In graph mode, `torch_npu.float4_e2m1fn_x2` must be passed explicitly. The data type can be `torch_npu.float4_e2m1fn_x2` or `torch_npu.hifloat8`.

  <!-- npu="310p,910b,A3" id29 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: Reserved parameter, currently not supported.
  <!-- end id29 -->
  <!-- npu="950" id32 -->
  - Ascend 950PR&950DT products: `torch_npu.float4_e2m1fn_x2` and `torch_npu.hifloat8` are supported.
  <!-- end id32 -->

- **`x2_dtype`** (`int`): Optional. Specifies the actual data type of `x2`. If a value is passed, the dtype of `x2` itself is ignored and the data in `x2` is treated as the specified type for computation. If no value is passed, the dtype of `x2` is used. The default value is `None`. When `torch.uint8`/`torch.int8` is used to carry FP4 encoding, `torch_npu.float4_e2m1fn_x2` must be passed explicitly. In PyTorch 2.8 and later single-operator (eager) mode, passing a native `torch.float4_e2m1fn_x2` tensor allows the default value `None` to be retained. In graph mode, `torch_npu.float4_e2m1fn_x2` must be passed explicitly. The data type can be `torch_npu.float4_e2m1fn_x2` or `torch_npu.hifloat8`.

  <!-- npu="310p,910b,A3" id33 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: Reserved parameter, currently not supported.
  <!-- end id33 -->
  <!-- npu="950" id36 -->
  - Ascend 950PR&950DT products: `torch_npu.float4_e2m1fn_x2` and `torch_npu.hifloat8` are supported.
  <!-- end id36 -->

- **`pertoken_scale_dtype`** (`int`): Optional. Specifies the actual data type of `pertoken_scale`. If a value is passed, the dtype of `pertoken_scale` itself is ignored and the data in `pertoken_scale` is treated as the specified type for computation. If no value is passed, the dtype of `pertoken_scale` is used. The default value is `None`. When a value is passed, it must be `torch_npu.float8_e8m0fnu`; the `pertoken_scale` tensor itself can have dtype `torch.float8_e8m0fnu`, or `torch.uint8`/`torch.int8` can be used to carry the E8M0 encoding. In graph mode, MX quantization scenarios must explicitly pass both `pertoken_scale_dtype` and `scale_dtype` as `torch_npu.float8_e8m0fnu`. Even if both scale shapes can infer the K-axis grouping, omitting either parameter causes a type validation error. The data type can be `torch_npu.float8_e8m0fnu`.

  <!-- npu="310p,910b,A3" id37 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: Reserved parameter, currently not supported.
  <!-- end id37 -->
  <!-- npu="950" id40 -->
  - Ascend 950PR&950DT products: `torch_npu.float8_e8m0fnu` can be passed.
  <!-- end id40 -->

- **`scale_dtype`** (`int`): Optional. Specifies the actual data type of `scale`. If a value is passed, the dtype of `scale` itself is ignored and the data in `scale` is treated as the specified type for computation. If no value is passed, the dtype of `scale` is used. The default value is `None`. When a value is passed, it must be `torch_npu.float8_e8m0fnu`; the `scale` tensor itself can have dtype `torch.float8_e8m0fnu`, or `torch.uint8`/`torch.int8` can be used to carry the E8M0 encoding. In graph mode, MX quantization scenarios must explicitly pass both `pertoken_scale_dtype` and `scale_dtype` as `torch_npu.float8_e8m0fnu`. Even if both scale shapes can infer the K-axis grouping, omitting either parameter causes a type validation error. The data type can be `torch_npu.float8_e8m0fnu`.

  <!-- npu="310p,910b,A3" id41 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: Reserved parameter, currently not supported.
  <!-- end id41 -->
  <!-- npu="950" id44 -->
  - Ascend 950PR&950DT products: `torch_npu.float8_e8m0fnu` can be passed.
  <!-- end id44 -->

- **`group_sizes`** (`List[int]`): Optional. Quantization grouping granularity for the input m direction (`x1` second-to-last dimension), n direction (`x2` last dimension), and k direction (`x1` last dimension/`x2` second-to-last dimension). The format is `[group_m, group_n, group_k]`. The list must contain three elements, and each element must be in the range [0, 65535], where `0` means that the API automatically infers the value from the input shape. For valid values in each quantization mode, see [Constraints](#constraints); for example, MX quantization uses `[1, 1, 32]`, G-B quantization uses `[1, 128, 128]`, and B-B quantization uses `[128, 128, 128]`. The default value is `None`.
- **`y_scale`** (`Tensor`): Optional. Dequantizes the output result and corresponds to yScale in the calculation formula. The default value is `None`. In T-CG fake-quantization scenarios, this parameter is required, with a 2D shape `(1, n)`, where `n` matches the n of `x2`. In MX fake-quantization scenarios, pass `None`. The data type can be `torch.int64` or `torch.uint64`; to pass `torch.uint64`, obtain it through `torch_npu.npu_trans_quant_param`, and graph mode supports only `torch.int64`. The shape has 2 dimensions.

  <!-- npu="310p,910b,A3" id45 -->
  - Atlas inference products, Atlas A2 products, and Atlas A3 products: Reserved parameter, currently not supported.
  <!-- end id45 -->
  <!-- npu="950" id48 -->
  - Ascend 950PR&950DT products: This parameter is supported only in T-CG fake-quantization scenarios. For applicable FP4 and `torch.float32` packed-weight combinations, see [Table 10](#table10). The shape is 2D `(1, n)`, where `n` matches the n of `x2`. Single-operator (eager) mode supports `torch.int64` and `torch.uint64`; graph mode supports only `torch.int64`.
  <!-- end id48 -->

## Return Values

**`out`** (`Tensor`): Result of the quantized matrix multiplication. Broadcasting of the batch dimensions of `x1` and `x2` is supported. The output batch is the broadcast batch, `m` matches the m of `x1`, and `n` matches the n of `x2`, giving the form `(batch, m, n)`, where batch may be absent. The data type is determined by `output_dtype`: `torch.int8`, `torch.float16`, `torch.bfloat16`, `torch.int32`, or `torch.float32`. The shape can have 2 to 6 dimensions.

- If `output_dtype` is `torch.float16`, the output data type is `torch.float16`.
- If `output_dtype` is `torch.int8` or `None`, the output data type is `torch.int8`.

<!-- npu="950,A3,910b" id49 -->
- Atlas A2 products, Atlas A3 products, and Ascend 950PR&950DT products:
  - If `output_dtype` is `torch.bfloat16`, the output data type is `torch.bfloat16`.
  - If `output_dtype` is `torch.int32`, the output data type is `torch.int32`.
<!-- end id49 -->
<!-- npu="950" id50 -->
- Ascend 950PR&950DT products: If `output_dtype` is `torch.float32`, the output data type is `torch.float32`.
<!-- end id50 -->

## Constraints

- This API supports single-operator mode and TorchAir graph mode. For details about the restrictions, see the description of each scenario.
- **Common constraints**:
  - When the data layout of `x2` needs to be FRACTAL_NZ, the ND data layout is usually converted to the FRACTAL_NZ data layout through `torch_npu.npu_format_cast`.
  - When the data type of the output `out` is `torch.int8` or `torch.float16` and there is no `pertoken_scale`, passing `torch.float32` directly for `scale` is not supported in graph mode.
  - When `x1` and `x2` are `torch.int8`, the output data type is `torch.int32` and `bias` is either `torch.int32` or not provided, each `scale` does not actually participate in the calculation. The calculation formula is out = x1@x2 + bias. When `bias` is not provided, the calculation formula is out = x1@x2.

### Product and Scenario Constraints

<!-- npu="950" id51 -->
- Constraints for Ascend 950PR&950DT products:
  - **Empty tensor description**: `x1`, `x2`, and `scale` usually cannot be empty tensors. In special cases, if `x2` uses the ND data layout, an empty tensor is returned as the output for an empty tensor with m or n = 0. If `x2` is in FRACTAL_NZ data layout, an empty tensor is returned as the output for an empty tensor with m = 0.
  - **Fake-quantization data preprocessing scheme**:
    - The preprocessing scheme that uses `torch_npu.npu_format_cast` and `torch_npu.npu_convert_weight_to_int4pack` for fake-quantization inputs, including inputs where `torch_npu.float4_e2m1fn_x2` data is carried by `torch.float32`, will be deprecated in a later version. To ensure that preprocessing results meet the operator input requirements, starting from TorchNPU 26.3.0, use [torch_npu.npu_weight_quant_preprocess](torch_npu-npu_weight_quant_preprocess.md) uniformly before calling this API. That API selects a chip-affine data type and layout for the input, so you do not need to choose them manually. Its outputs `out_weight`, `out_weight_scale`, `out_weight_offset`, and `out_bias` can be passed directly to `x2`, `scale`, `offset`, and `bias` of this API.
    - To pass `y_scale` of type `torch.int64`, additionally call [torch_npu.npu_trans_quant_param](torch_npu-npu_trans_quant_param.md).
  - **Constraints related to x1 and x2**:
    - `x2` data layout (full quantization): When the scenario is T-C, T-T, K-C, or K-T quantization (and the data type of `x2` is `torch.int8`, `torch_npu.hifloat8`, or `torch.float8_e4m3fn`), mx quantization (and the data type of `x2` is `torch.float8_e4m3fn` or `torch_npu.float4_e2m1fn_x2`), or G-B or B-B quantization (and the data type of `x2` is `torch.float8_e4m3fn` or `torch_npu.hifloat8`), converting `x2` to the FRACTAL_NZ data layout is supported. For WeightNZ, neither of the last two dimensions (k and n) of the original ND tensor `x2` can be 1. The shape of `scale` depends on the quantization mode and is `(1,)` for both T-T and K-T quantization.
    - `x2` data layout (fake quantization): The scenarios in which `x2` supports the ND data layout include the eager mode of mx fake quantization and the eager mode, static graph mode, and dynamic graph mode of T-CG fake quantization. In the ND data layout, the data type of `x2` is `torch_npu.float4_e2m1fn_x2` (one `torch.uint8` or `torch.int8` value carries two `torch_npu.float4_e2m1fn_x2` values). The scenarios in which `x2` supports the FRACTAL_NZ data layout include the eager mode, static graph mode, and dynamic graph mode of mx fake quantization and T-CG fake quantization. In the FRACTAL_NZ data layout, `x2` supports `torch.float32` or `torch_npu.float4_e2m1fn_x2`: all FRACTAL_NZ scenarios support `torch.float32`, where one `torch.float32` value carries eight `torch_npu.float4_e2m1fn_x2` values; `torch_npu.float4_e2m1fn_x2` is supported only in mx fake-quantization scenarios.
  - **Constraints related to scale and pertoken_scale**:
    - In mx, G-B, and B-B quantization, when `scale` uses the ND data layout, its transposition must be consistent with that of `x2`. The transposition of `pertoken_scale` must be consistent with that of `x1`. In mx quantization, the batch dimension of `scale` must be consistent with the batch dimension of `x2`, and the batch dimension of `pertoken_scale` must be consistent with the batch dimension of `x1`. When graph mode is used, the transposition node must be written in the graph.
    - When the data types of the input `x1` and `x2` are `torch.float8_e4m3fn`, `torch.float8_e5m2`, or `torch_npu.hifloat8` and there is no `pertoken_scale`, passing `torch.float32` directly for `scale` is not supported in graph mode.
  - **ScaleNZ constraints**:
    - Only single-operator calls for MX full quantization or MX fake-quantization A8W4 (eager mode) are supported; TorchAir graph mode is not supported. MX full quantization requires that the data types of `x1` and `x2` are both `torch.float8_e4m3fn` or both `torch_npu.float4_e2m1fn_x2`; MX fake-quantization A8W4 requires `x1` to be `torch.float8_e4m3fn` and `x2_dtype` to be `torch_npu.float4_e2m1fn_x2`. `x2` must be in FRACTAL_NZ data layout (WeightNZ), the actual data types of `scale` and `pertoken_scale` are both FLOAT8_E8M0, `pertoken_scale` retains the ND data layout, and other parameters follow the constraints of the corresponding quantization mode.
    - For MX full quantization, call `torch_npu.npu_format_cast` to convert `scale` to the FRACTAL_NZ layout. For MX fake quantization, call `torch_npu.npu_weight_quant_preprocess` to preprocess `x2` and `scale` together and enable ScaleNZ.
    - `torch_npu.npu_format_cast` invocation guidance:
      - The logical shape of `scale` before and after conversion is `(batch, ceil(k/64), n, 2)` and does not change with the transposition state of `x2`. After conversion, the underlying storage shape is `(batch, ceil(n/16), ceil(k/64), 16, 2)`. `k` and `n` are the logical dimensions of matrix multiplication, and `batch` is consistent with the batch dimension of `x2`. The E8M0 conversion of `npu_format_cast` supports 3D or 4D input, that is, no batch axis or one batch axis.
      - Before calling `npu_format_cast`, arrange the scale data in the logical axis order described above and keep it contiguous. For example, when the original shape is `(batch, n, ceil(k/64), 2)`, run `transpose(-3, -2).contiguous()` with the ND data layout to adjust the data before format conversion. Do not change only the shape by using `reshape`. The converted ScaleNZ must maintain contiguous logical strides and a `storage_offset()` of `0`, and must not be transposed again with `x2`. The API validates parameters such as the shape, and the caller must ensure that the scale data correctly corresponds to the K groups and N channels of the weight.
      - When `torch.uint8` or `torch.int8` is used to carry E8M0 encoding, specify `customize_dtype=torch_npu.float8_e8m0fnu` and `input_dtype=torch_npu.float8_e8m0fnu` for format conversion. For matrix multiplication, declare the actual scale types through `scale_dtype` and `pertoken_scale_dtype`. These parameters do not convert ordinary integer values into E8M0 encoding. A native `torch.float8_e8m0fnu` tensor can use its own dtype.
    - The MXFP4 shape is calculated by using the logical `k` and `n`, and the axis length of the packed 8-bit tensor cannot be used instead. For example, when non-transposed `x2` is carried by an 8-bit tensor, its shape is `(batch, k, n/2)`, while the corresponding ScaleNZ logical shape is still `(batch, ceil(k/64), n, 2)`. `x1` supports only non-transposed input, and other restrictions are the same as those in the existing WeightNZ scenarios.
  - **Batch consistency-related constraints**: See the [Deterministic/Batch Consistency](#determinismbatch-consistency) section.
<!-- end id51 -->
<!-- npu="A3,910b,310p" id52 -->
- Atlas inference products, Atlas A2 products, Atlas A3 products constraints:
  - Empty tensor description: The input `x1`, `x2`, and `scale` cannot be empty tensors.
  - Constraints related to `x2`
    - Atlas inference products: `x2` must be transposed first and then converted to FRACTAL_NZ.
    - Atlas A2 products, Atlas A3 products: You are advised to convert `x2` to FRACTAL_NZ without transposing it.
<!-- end id52 -->
<!-- npu="310p" id53 -->
- Data type constraints on parameters in Atlas inference products scenarios

    **Table 1** Atlas inference accelerator cards

    | x1 | x2 | scale | offset | bias | pertoken_scale | output_dtype |
    | --- | --- | --- | --- | --- | --- | --- |
    | `torch.int8` | `torch.int8` | `torch.int64`/`torch.float32` | None | `torch.int32`/None | None | `torch.float16` |
    | `torch.int8` | `torch.int8` | `torch.int64`/`torch.float32` | `torch.float32`/None | `torch.int32`/None | None | `torch.int8` |

<!-- end id53 -->
<!-- npu="A3,910b" id54 -->
- Data type constraints on parameters in Atlas A2 products and Atlas A3 products scenarios:

    **Table 2** Atlas A2 training products/Atlas A2 inference products and Atlas A3 training products/Atlas A3 inference products<a id="table2"></a>

    | x1 | x2 | scale | offset | bias | pertoken_scale | output_dtype |
    | --- | --- | --- | --- | --- | --- | --- |
    | `torch.int8` | `torch.int8` | `torch.int64`/`torch.float32` | None | `torch.int32`/None | None | `torch.float16` |
    | `torch.int8` | `torch.int8` | `torch.int64`/`torch.float32` | `torch.float32`/None | `torch.int32`/None | None | `torch.int8` |
    | `torch.int8` | `torch.int8` | `torch.float32`/`torch.bfloat16` | None | `torch.int32`/`torch.bfloat16`/`torch.float32`/`torch.float16`/None | `torch.float32`/None | `torch.bfloat16` |
    | `torch.int8` | `torch.int8` | `torch.float32` | None | `torch.int32`/`torch.bfloat16`/`torch.float32`/`torch.float16`/None | `torch.float32` | `torch.float16` |
    | `torch.int32` | `torch.int32` | `torch.int64`/`torch.float32` | None | `torch.int32`/None | None | `torch.float16` |
    | `torch.int8` | `torch.int8` | `torch.float32`/`torch.bfloat16` | None | `torch.int32`/None | None | `torch.int32` |

    **Atlas A2 products, Atlas A3 products Grouped Quantization Parameter Combination**<a id="a2-a3-grouped-quantization-parameter-combination"></a>

    The table below lists the G-B quantization and K-G quantization parameters when `x1` is `torch.int8`. \(m, k\) is the shape of `x1`, \(n\) is the number of columns in the matrix multiplication result.

    | Quantization Mode | `x2` | `scale` | `pertoken_scale` | `offset` | `bias` | `output_dtype` | `group_sizes` |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | G-B | `torch.int8`, \(n, k\) continuous tensor transpose to \(k, n\) | `torch.float32`, \(\lceil n/128\rceil, \lceil k/128\rceil\) continuous tensor transpose to \(\lceil k/128\rceil, \lceil n/128\rceil\) | `torch.float32`, \(m, \lceil k/128\rceil\) | `None` | `torch.float32`, \(n,\) | `torch.bfloat16` | `[1, 128, 128]` |
    | K-G | `torch.int32`, \(k, \lceil n/8\rceil\) | `torch.int64` or `torch.uint64`, \(\lceil k/256\rceil, n\) | `torch.float32`, \(m, 1\) | `torch.float32`, \(n,\) | `None` | `torch.float16` or `torch.bfloat16` | `[0, 0, 256]` |

    For other shape requirements, refer to the group quantization constraints for Atlas A2 products and Atlas A3 products in [aclnnQuantMatmulV5](https://gitcode.com/cann/ops-nn/blob/9.2.0/matmul/quant_batch_matmul_v4/docs/aclnnQuantMatmulV5.md).
<!-- end id54 -->
<!-- npu="950" id55 -->
- Data type constraints on parameters in each quantization scenario for Ascend 950PR&950DT products

    The dtype, shape, and value of the `x1`, `x2`, `scale`, `pertoken_scale`, and `group_sizes` parameters affect each other in different quantization scenarios. For non-transposed `x1` and `x2`, the relationships are as follows.

    **Table 3** T-C and T-T quantization data type combinations<a id="table3"></a>

    | x1 | x2 | scale | pertoken_scale | offset | bias | output_dtype |
    | --- | --- | --- | --- | --- | --- | --- |
    | `torch.int32` | `torch.int32` | `torch.int64`/`torch.uint64` | None | None | None/`torch.int32` | `torch.float16` |
    | `torch.int8` | `torch.int8` | `torch.int64` | None | None | None/`torch.int32` | `torch.float16`/`torch.bfloat16` |
    | `torch.int8` | `torch.int8` | `torch.int64` | None | None/`torch.float32` | None/`torch.int32` | `torch.int8` |
    | `torch.int8` | `torch.int8` | `torch.float32`/`torch.bfloat16` | None | None | None/`torch.int32`/`torch.float32`/`torch.bfloat16` | `torch.bfloat16` |
    | `torch.int8` | `torch.int8` | `torch.float32`/`torch.bfloat16` | None | None | None/`torch.int32` | `torch.int32` |
    | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.int64` | None | None | None/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float32` | `torch.float32` | None | None/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.int64` | None | None | None/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.float32` | `torch.float32` | None | None/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |

    > **T-C and T-T quantization scenario description**
    > - In T-T quantization scenarios, the shape of `pertoken_scale` is `(1,)` or None, and the shape of `scale` is `(1,)`.
    > - In T-C quantization scenarios, the shape of `pertoken_scale` is `(1,)` or None, and the shape of `scale` is `(n,)`, where n is the same as the n of `x2`.
    > - When the data types of `x1` and `x2` are `torch.float8_e4m3fn`, `torch.float8_e5m2`, or `torch_npu.hifloat8`, static quantization and dynamic quantization are distinguished. In static quantization, the data type of `scale` is `torch.int64`; in dynamic quantization, the data type of `scale` is `torch.float32`. When the data types of `x1` and `x2` are `torch.int8` or `torch.int32`, dynamic T-C or dynamic T-T quantization is not supported.
    > - In static quantization scenarios, when `x1` and `x2` are `torch_npu.int4` or `torch.int32`, `x1` supports 2 to 6 dimensions, and `x2` supports only 2 dimensions.
    > - In static quantization scenarios, when the input types of both `x1` and `x2` are `torch_npu.hifloat8`, static graph mode and dynamic graph mode are supported when the data layout of `x2` is ND. When the data layout of `x2` is FRACTAL_NZ, only static graph mode is supported, and dynamic graph mode is not supported.

    **Table 4** K-C and K-T quantization data type combinations<a id="table4"></a>

    | x1 | x2 | scale | pertoken_scale | offset | bias | output_dtype |
    | --- | --- | --- | --- | --- | --- | --- |
    | `torch.int32` | `torch.int32` | `torch.float32`/`torch.bfloat16` | `torch.float32` | None | None/`torch.int32`/`torch.float32`/`torch.bfloat16` | `torch.bfloat16` |
    | `torch.int32` | `torch.int32` | `torch.float32` | `torch.float32` | None | None/`torch.int32`/`torch.float32`/`torch.float16` | `torch.float16` |
    | `torch.int8` | `torch.int8` | `torch.float32`/`torch.bfloat16` | `torch.float32` | None | None/`torch.int32`/`torch.float32`/`torch.bfloat16` | `torch.bfloat16` |
    | `torch.int8` | `torch.int8` | `torch.float32` | `torch.float32` | None | None/`torch.int32`/`torch.float32`/`torch.float16` | `torch.float16` |
    | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float32` | `torch.float32` | None | None/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.float32` | `torch.float32` | None | None/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |

    > **K-C and K-T quantization scenario description**
    > - In K-C quantization scenarios, the shape of `pertoken_scale` is `(m,)` and the shape of `scale` is `(n,)`, where m is the same as the m of `x1`, and n is the same as the n of `x2`.
    > - In K-T quantization scenarios, the shape of `pertoken_scale` is `(m,)` and the shape of `scale` is `(1,)`, where m is the same as the m of `x1`.
    > - When `x2` uses FRACTAL_NZ and both inputs are `torch.int8`, you can transpose `x1` and `x2` independently. If both inputs are `torch.float8_e4m3fn` or both are `torch_npu.hifloat8`, `x1` must be non-transposed when `x2` uses FRACTAL_NZ.

    **Table 5** G-B and B-B quantization data type combinations<a id="table5"></a>

    | x1 | x2 | scale | pertoken_scale | offset | bias | output_dtype |
    | --- | --- | --- | --- | --- | --- | --- |
    | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float32` | `torch.float32` | None | None | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.float32` | `torch.float32` | None | None | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | `torch.int8` | `torch.int8` | `torch.float32` | `torch.float32` | None | `torch.float32` | `torch.bfloat16` |

    **Table 6** Relationship between G-B and B-B quantization parameters, shape, and dtype<a id="table6"></a>

    | Quantization Mode | x1_dtype | x2_dtype | scale Data Type | pertoken_scale Data Type | y_scale Data Type | x1 Shape | x2 Shape | scale Shape | pertoken_scale Shape | y_scale Shape | group_sizes Value |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | B-B full quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float32` | `torch.float32` | None | (batch, m, k) | (batch, k, n) | (batch, ceil(k/128), ceil(n/128)) | (batch, ceil(m/128), ceil(k/128)) | None | [128,128,128] |
    | B-B full quantization | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.float32` | `torch.float32` | None | (batch, m, k) | (batch, k, n) | (batch, ceil(k/128), ceil(n/128)) | (batch, ceil(m/128), ceil(k/128)) | None | [128,128,128] |
    | G-B full quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float32` | `torch.float32` | None | (batch, m, k) | (batch, k, n) | (batch, ceil(k/128), ceil(n/128)) | (batch, m, ceil(k/128)) | None | [1,128,128] |
    | G-B full quantization | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.float32` | `torch.float32` | None | (batch, m, k) | (batch, k, n) | (batch, ceil(k/128), ceil(n/128)) | (batch, m, ceil(k/128)) | None | [1,128,128] |
    | G-B full quantization | `torch.int8` | `torch.int8` | `torch.float32` | `torch.float32` | None | (batch, m, k) | (batch, k, n) | (batch, ceil(k/128), ceil(n/128)) | (batch, m, ceil(k/128)) | None | [1,128,128] |

    > **G-B and B-B quantization scenario description**
    > - In G-B quantization scenarios, only `torch.int8` inputs support `bias`; `bias` is not supported in other scenarios.
    > - In B-B quantization scenarios, `torch.int8` inputs are not supported, and `bias` is not supported.
    > - Dimensions with a value of 0 in `group_sizes` are inferred automatically. The `group_sizes` values in the preceding table are those used when automatic inference is not enabled.
    > - When the data layout of `x2` is FRACTAL_NZ, only non-transposed `x1` is supported.

    **Table 7** MX quantization data type combinations<a id="table7"></a>

    | Quantization Mode | x1 | x2 | scale | pertoken_scale | offset | bias | output_dtype |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | mx full quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | None/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | mx full quantization | `torch_npu.float4_e2m1fn_x2` | `torch_npu.float4_e2m1fn_x2` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | None/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | mx fake-quantization | `torch.float8_e4m3fn` | `torch_npu.float4_e2m1fn_x2`/`torch.float32` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | None/`torch.bfloat16`/`torch.float16` | `torch.bfloat16`/`torch.float16` |

    **Table 8** Relationship between MX quantization parameters shape and dtype<a id="table8"></a>

    | Quantization Mode | x1_dtype | x2_dtype | scale Data Type | pertoken_scale Data Type | y_scale Data Type | x1 Shape | x2 Shape | scale Shape | pertoken_scale Shape | y_scale Shape | group_sizes Value |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | mx full quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | (batch, m, k) | (batch, k, n) | (batch, ceil(k/64), n, 2) | (batch, m, ceil(k/64), 2) | None | [1,1,32] |
    | mx full quantization | `torch_npu.float4_e2m1fn_x2` | `torch_npu.float4_e2m1fn_x2` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | (batch, m, k) | (batch, k, n) | (batch, ceil(k/64), n, 2) | (batch, m, ceil(k/64), 2) | None | [1,1,32] |
    | mx fake-quantization | `torch.float8_e4m3fn` | `torch_npu.float4_e2m1fn_x2` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | (m, k) | (n, k/2) | (n, k/64, 2) | (m, k/64, 2) | None | [1,1,32] |
    | mx fake-quantization | `torch.float8_e4m3fn` | `torch.float32` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | (m, k) | (n, k/8) | (n, k/64, 2) | (m, k/64, 2) | None | [1,1,32] |

    > **MX Quantization Scenario Explanation**:
    > - In mx full quantization scenarios, when the input types of both `x1` and `x2` are `torch_npu.float4_e2m1fn_x2`, the inner axis must be an even number, and k must be greater than 2.
    > - In mx full quantization scenarios, when the input types of both `x1` and `x2` are `torch_npu.float4_e2m1fn_x2` and the data layout of `x2` is FRACTAL_NZ, only non-transposed `x1` is supported, and k or n must not be 1.
    > - In mx full quantization scenarios, when `scale` uses the ND data layout and the input types of both `x1` and `x2` are `torch_npu.float4_e2m1fn_x2`, static graph mode and dynamic graph mode are supported when the data layout of `x2` is ND. When the data layout of `x2` is FRACTAL_NZ, only static graph mode is supported, and dynamic graph mode is not supported.
    > - In mx full quantization dynamic graph mode, `scale` must use the ND data layout. When `x2` is `torch.float8_e4m3fn`/`torch.float8_e5m2` (ND data layout), `torch.float8_e4m3fn` (FRACTAL_NZ data layout), or `torch_npu.float4_e2m1fn_x2` (ND data layout), both of the following conditions must be satisfied: k is greater than 64, and neither the batch axis dimension of `x1` nor that of `x2` is 1.
    > - In mx full quantization scenarios, when `x2` is in FRACTAL_NZ data layout, the data types of `x1` and `x2` must both be `torch_npu.float4_e2m1fn_x2` or both be `torch.float8_e4m3fn`.
    > - In mx full quantization scenarios, only the last three axes of `scale` and `pertoken_scale` with the ND data layout support non-contiguous tensors. ScaleNZ must meet the continuity requirements described above.
    > - In mx fake-quantization scenarios, when the data type of `x1` is `torch.float8_e4m3fn` and the data type of `x2` is `torch_npu.float4_e2m1fn_x2`, only non-transposed `x1` and transposed `x2` are supported. If the data layout of `x2` is ND, k must be a multiple of 8, and the values of k and n must not exceed 2<sup>31</sup>-1. Graph mode is not supported in this scenario. If the data layout of `x2` is FRACTAL_NZ, k and n must be multiples of 8 and their values must not exceed 2<sup>31</sup>-1. Graph mode is supported in this scenario, but k must be greater than 64.
    > - In mx fake-quantization scenarios, when the data type of `x1` is `torch.float8_e4m3fn` and `x2_dtype` is `torch.float32`, only non-transposed `x1` and transposed `x2` are supported, and `x2` must be in FRACTAL_NZ data layout. The k values of `x1` and `x2` must be multiples of 8 and their values must not exceed 2<sup>31</sup>-1, and the n value of `x2` must be a multiple of 8 and must not exceed 2<sup>31</sup>-1. Graph mode is supported in this scenario, but k must be greater than 64.
    > - In mx fake-quantization scenarios, `bias` is optional. The data type can be `torch.bfloat16` or `torch.float16`, which must be the same as the output data type. The data layout can be ND, and the shape supports 2 dimensions in the form `(1, n)`.
    > - Dimensions with 0 in `group_sizes` will be automatically inferred. The `group_sizes` in the above table are the values when automatic inference is not used. In the full quantization scenario of MX, `group_k` can be inferred from the shape in eager mode when K is a multiple of 64 to get 32. Otherwise (for example, when K=96, it will be inferred as 24), it needs to be explicitly set to 32. In graph mode MX quantization scenarios, both `pertoken_scale_dtype` and `scale_dtype` must be explicitly set to `torch_npu.float8_e8m0fnu`.

    **Table 9** T-CG fake-quantization data type combinations<a id="table9"></a>

    | Quantization Mode | x1 | x2 | scale | pertoken_scale | offset | bias | output_dtype |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | T-CG fake-quantization | `torch.float8_e4m3fn` | `torch_npu.float4_e2m1fn_x2`/`torch.float32` | `torch.bfloat16`/`torch.float16` | None | None | None | `torch.bfloat16`/`torch.float16` |

    **Table 10** Relationship between T-CG fake-quantization parameters, shape, and dtype<a id="table10"></a>

    | x1_dtype | x2_dtype | scale Data Type | pertoken_scale Data Type | y_scale Data Type | x1 Shape | x2 Shape | scale Shape | pertoken_scale Shape | y_scale Shape | group_sizes Value |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `torch.float8_e4m3fn` | `torch_npu.float4_e2m1fn_x2` | `torch.bfloat16`/`torch.float16` | None | `torch.int64` | (m, k) | (n, k/2) | (n, k/32) | None | (1, n) | [1,1,32] |
    | `torch.float8_e4m3fn` | `torch.float32` | `torch.bfloat16`/`torch.float16` | None | `torch.int64` | (m, k) | (k, n/8) | (k/32, n) | None | (1, n) | [1,1,32] |

    > **T-CG fake-quantization scenario description**:
    > - In the T-CG fake-quantization mode, the data type of `y_scale` can be `torch.int64`. The data layout can be ND, and the shape supports 2 dimensions in the form `(1, n)`.
    > - In T-CG fake-quantization scenarios, when the data type of `x1` is `torch.float8_e4m3fn` and `x2_dtype` is `torch_npu.float4_e2m1fn_x2`, `x2` must use the ND data layout, and only non-transposed `x1` and transposed `x2` are supported. The k values of `x1` and `x2` must be multiples of 32 and must not be 32, and their values must not exceed 2<sup>31</sup>-1. The n value of `x2` must not exceed 2<sup>31</sup>-1.
    > - In T-CG fake-quantization scenarios, when the data type of `x1` is `torch.float8_e4m3fn` and `x2_dtype` is `torch.float32`, `x2` must be in FRACTAL_NZ data layout, and only non-transposed `x1` and non-transposed `x2` are supported. The k values of `x1` and `x2` must be multiples of 32 and must not be 32, and their values must not exceed 2<sup>31</sup>-1. The n value of `x2` must be a multiple of 8 and must not exceed 2<sup>31</sup>-1.
    > - `bias` is not supported in T-CG fake-quantization scenarios.
    > - Dimensions with a value of 0 in `group_sizes` are inferred automatically. The `group_sizes` values in the preceding table are those used when automatic inference is not enabled.
<!-- end id55 -->
<!-- npu="A3,910b" id74 -->
- Additional constraints for **`torch_npu.int4`** type computation on Atlas A2 products and Atlas A3 products:

  - When the data types of both `x1` and `x2` are `torch.int32`, each `torch.int32` value stores eight `torch_npu.int4` values. For the input `torch.int32` shape, the last dimension must be reduced by a factor of 8 relative to the shape when the data is of the `torch_npu.int4` type. The last dimension of the shape of `torch_npu.int4` data must be a multiple of 8. For example, to perform an (m, k) x (k, n) matrix multiplication of the `torch_npu.int4` type, data of the `torch.int32` type with shapes (m, k//8) and (k, n//8) must be passed in, where both k and n must be multiples of 8. `x1` can accept only data with the shape (m, k//8) whose data layout is contiguous, and `x2` can accept either data with the shape (k, n//8) whose data layout is contiguous or data with the shape (k//8, n) transposed from contiguous data with the shape (n, k//8).
  - If this API is used in PyTorch graph mode and the environment variable `ENABLE_ACLNN=false`, the `x2` data with the shape (n, k//8) must be transposed before the API is called, and the transposition process must be written in the graph.

    > [!NOTE]  
    > A contiguous data layout means that all adjacent values in the array have contiguous memory addresses, including when the line changes. If the value returned by `Tensor.is_contiguous` is `True`, the tensor data layout is contiguous.
<!-- end id74 -->

## Determinism/Batch Consistency

- Deterministic statement: Deterministic computation is supported by default.

<!-- npu="950" id81 -->
- Batch Consistency Description: Batch consistency is not supported by default on Ascend 950PR&950DT products. Batch consistency can be enabled through the PyTorch switch (torch_npu.npu.set_deterministic_level in the "TorchNPU Custom API"): In T-C quantization and T-T quantization scenarios, when comparing inputs with different m values, if the `pertoken_scale` input is not empty, the value of `pertoken_scale` must not change dynamically with the input value of `x1` and must remain constant; Batch consistency is not supported in B-B quantization scenarios; even if this switch is enabled, the output cannot be guaranteed to meet batch consistency requirements.
<!-- end id81 -->

## Example

- Single-operator call
  - Scenarios with `torch.int8` inputs:

    ```python
    import torch
    import torch_npu
    import logging
    import os
    M = 256
    K = 768
    N = 16
    B = 31
    cpu_x1 = torch.randint(-5, 5, (1, M, K), dtype=torch.int8)
    cpu_x2 = torch.randint(-5, 5, (B, K, N), dtype=torch.int8)
    scale = torch.randn(N, dtype=torch.float32)
    offset = torch.randn(N, dtype=torch.float32)
    bias = torch.randint(-5, 5, (B, 1, N), dtype=torch.int32)
    # Method 1: You can directly call npu_quant_matmul
    npu_out = torch_npu.npu_quant_matmul(cpu_x1.npu(), cpu_x2.npu(), scale.npu(), offset=offset.npu(), bias=bias.npu())

    # Method 2: You can first call npu_trans_quant_param to convert scale and offset from float32 to int64 when output dtype is not torch.bfloat16 and pertoken_scale is none
    scale_1 = torch_npu.npu_trans_quant_param(scale.npu(), offset.npu())
    npu_out = torch_npu.npu_quant_matmul(cpu_x1.npu(), cpu_x2.npu(), scale_1,  bias=bias.npu())
    ```

  <!-- npu="950" id56 -->
  - `torch_npu.hifloat8` type + dual scale scenario. The following is an example. Supported only by Ascend 950PR&950DT products

    ```python
    # This example uses hifloat8 input and two-way scale: passing in the corresponding scaling factors for the right matrix and the left matrix respectively.
    import torch
    import torch_npu
    import logging
    import os
    M = 256
    K = 768
    N = 16
    B = 31
    cpu_x1 = torch.randint(-5, 5, (1, M, K), dtype=torch.int8)
    cpu_x2 = torch.randint(-5, 5, (B, K, N), dtype=torch.int8)
    scale_x2 = torch.randn(1, dtype=torch.float32)
    scale_x1 = torch.randn(1, dtype=torch.float32)
    npu_out = torch_npu.npu_quant_matmul(cpu_x1.npu(), cpu_x2.npu(), scale_x2.npu(), pertoken_scale=scale_x1.npu(), x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8, output_dtype=torch.float16)
    ```
  <!-- end id56 -->
  <!-- npu="950" id57 -->
  - `torch.float8_e4m3fn` type + pertoken_scale scenario. The following is an example. Supported only by Ascend 950PR&950DT products

    ```python
    import torch
    import torch_npu
    import logging
    import os
    M = 256
    K = 768
    N = 16
    B = 31
    cpu_x1 = torch.randint(-5, 5, (1, M, K), dtype=torch.int8).to(torch.float8_e4m3fn)
    cpu_x2 = torch.randint(-5, 5, (B, K, N), dtype=torch.int8).to(torch.float8_e5m2)
    scale_x2 = torch.randn(N, dtype=torch.float32)
    scale_x1 = torch.randn(M, dtype=torch.float32)
    npu_out = torch_npu.npu_quant_matmul(cpu_x1.npu(), cpu_x2.npu(), scale_x2.npu(), pertoken_scale=scale_x1.npu(), output_dtype=torch.float16)
    ```
  <!-- end id57 -->
  <!-- npu="950" id58 -->
  - MX fake-quantization example. Supported only by Ascend 950PR&950DT products.

    ```python
    import torch
    import torch_npu

    m, k, n = 256, 768, 128
    g = (k + 63) // 64
    # weight: float4_e2m1. Each uint8 packs two FP4 values.
    # logical shape: {K, N}, view: {K/2, N}, storage: {N, K/2}
    weight = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8).npu().transpose(0, 1)
    # weight_scale: float8_e8m0, 3-D transposed
    # view: {ceil_div(K, 64), N, 2}, storage: {N, ceil_div(K, 64), 2}
    weight_scale = torch.full((n, g, 2), 127, dtype=torch.uint8).npu().transpose(0, 1)
    bias = torch.randn((1, n), dtype=torch.bfloat16).npu()

    out_weight, out_weight_scale, _, out_bias = torch_npu.npu_weight_quant_preprocess(
        weight, weight_scale,
        x_dtype=torch.float8_e4m3fn, weight_dtype=torch_npu.float4_e2m1fn_x2,
        weight_scale_dtype=torch_npu.float8_e8m0fnu, x_scale_dtype=torch_npu.float8_e8m0fnu,
        bias=bias, k_group_size=32,
    )

    # weight and weight_scale have been converted to WeightNZ and ScaleNZ; pertoken_scale uses the ND layout.
    x1 = torch.randint(-5, 5, (m, k), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
    pertoken_scale = torch.full((m, g, 2), 127, dtype=torch.uint8).npu()
    npu_out = torch_npu.npu_quant_matmul(
        x1, out_weight, out_weight_scale,
        pertoken_scale=pertoken_scale, bias=out_bias,
        x2_dtype=torch_npu.float4_e2m1fn_x2, scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32], output_dtype=torch.bfloat16,
    )
    ```
  <!-- end id58 -->
  <!-- npu="950" id60 -->
  - T-CG fake-quantization example. Supported only by Ascend 950PR&950DT products.

    ```python
    import torch
    import torch_npu

    weight_trans = True

    m, k, n = 64, 256, 128
    k_group_size = 32  # k_group_size is fixed to 32 in T-CG fake-quantization scenarios.
    g = k // k_group_size

    x1 = torch.randint(-5, 5, (m, k), dtype=torch.int8).to(torch.float8_e4m3fn).npu()

    # weight: float4_e2m1. Each uint8 packs two FP4 values.
    # weight_scale: float16, pergroup shape {G, N}
    if weight_trans:
        # Transposed input: pack along K, view shape {K/2, N}, stride [1, K/2]
        # For transposed input, weight_scale must use the same layout as weight (both are transposed views).
        weight = torch.randint(0, 255, (n, k // 2), dtype=torch.uint8).npu().transpose(0, 1)
        weight_scale = torch.randn((n, g), dtype=torch.float16).npu().transpose(0, 1)
    else:
        # Non-transposed input: pack along N, shape {K, N/2}
        weight = torch.randint(0, 255, (k, n // 2), dtype=torch.uint8).npu()
        weight_scale = torch.randn((g, n), dtype=torch.float16).npu()

    out_weight, out_weight_scale, _, _ = torch_npu.npu_weight_quant_preprocess(
        weight,
        weight_scale,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=torch_npu.float4_e2m1fn_x2,
        weight_scale_dtype=torch.float16,
        k_group_size=k_group_size
    )

    # y_scale must be packed from float32 into int64.
    y_scale = torch_npu.npu_trans_quant_param(torch.randn(1, n, dtype=torch.float32).npu())
    npu_out = torch_npu.npu_quant_matmul(x1, out_weight, out_weight_scale, x2_dtype=torch_npu.float4_e2m1fn_x2,
                                        y_scale=y_scale, group_sizes=[0, 0, k_group_size], output_dtype=torch.float16)
    ```
  <!-- end id60 -->
  <!-- npu="950" id61 -->
  - mx full quantization: `torch_npu.float4_e2m1fn_x2` + `torch_npu.float4_e2m1fn_x2` weightNZ type. The following is an example. Supported only by Ascend 950PR&950DT products

    ```python
    import math
    import torch
    import torch_npu
    import logging
    import os
    M = 64
    N = 7168
    K = 2112
    cpu_x1 = torch.randint(-5, 5, (M, int(K/2)), dtype=torch.int8)
    cpu_x2 = torch.randint(-5, 5, (N, int(K/2)), dtype=torch.int8)
    scale_x2 = torch.randint(-5, 5, (N, math.ceil(K/64), 2), dtype=torch.int8)
    scale_x1 = torch.randint(-5, 5, (M, math.ceil(K/64), 2), dtype=torch.int8)
    x1_npu = cpu_x1.npu()
    x2_npu = cpu_x2.npu()
    x2_npu = torch_npu.npu_format_cast(x2_npu, 29)
    scale_x2_npu = scale_x2.npu()
    scale_x1_npu = scale_x1.npu()
    # Call the npu_quant_matmul function and specify x1_dtype and x2_dtype as torch_npu.float4_e2m1fn_x2
    npu_out = torch_npu.npu_quant_matmul(
    x1_npu,
    x2_npu.transpose(-1,-2),
    scale_x2_npu.transpose(0, 1),
    pertoken_scale=scale_x1_npu,
    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
    output_dtype=torch.float16,
    group_sizes=[1,1,32],
    x1_dtype=torch_npu.float4_e2m1fn_x2,
    x2_dtype=torch_npu.float4_e2m1fn_x2,
    scale_dtype=torch_npu.float8_e8m0fnu
    )
    print('npu_out is ', npu_out.cpu())
    ```
  <!-- end id61 -->
  <!-- npu="950" id78 -->
  - MX full quantization: `torch.float8_e4m3fn` + `torch.float8_e4m3fn` WeightNZ and ScaleNZ scenario. The following is an example. Supported only by Ascend 950PR&950DT products.

    ```python
    import torch
    import torch_npu

    M, K, N = 32, 128, 64
    Kg = (K + 63) // 64
    x1 = torch.ones((M, K), dtype=torch.float32).to(torch.float8_e4m3fn).npu()
    x2_nd = torch.ones((K, N), dtype=torch.float32).to(torch.float8_e4m3fn).npu()

    # uint8 stores the original E8M0 code. 127 indicates a scale value of 1.
    pertoken_scale = torch.full((M, Kg, 2), 127, dtype=torch.uint8).npu()
    scale_nk = torch.full((N, Kg, 2), 127, dtype=torch.uint8)
    # Before format conversion, arrange the scale from (N, Kg, 2) to (Kg, N, 2).
    scale_kn = scale_nk.transpose(-3, -2).contiguous().npu()
    scale_nz = torch_npu.npu_format_cast(
        scale_kn, 29,
        customize_dtype=torch_npu.float8_e8m0fnu,
        input_dtype=torch_npu.float8_e8m0fnu,
    )

    # Both transpose states of x2 use the same ScaleNZ in the fixed KN layout.
    for transpose_x2 in (False, True):
        weight = x2_nd.t().contiguous() if transpose_x2 else x2_nd
        weight_nz = torch_npu.npu_format_cast(weight, 29)
        x2 = weight_nz.t() if transpose_x2 else weight_nz
        out = torch_npu.npu_quant_matmul(
            x1, x2, scale_nz,
            pertoken_scale=pertoken_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=torch.float32,
            group_sizes=[1, 1, 32],
        )
        expected = torch.full((M, N), float(K), dtype=torch.float32)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    ```
  <!-- end id78 -->
  <!-- npu="950" id62 -->
  - mx full quantization: `torch_npu.float4_e2m1fn_x2` + `torch_npu.float4_e2m1fn_x2` weightND type. The following is an example. Supported only by Ascend 950PR&950DT products

    ```python
    import math
    import torch
    import torch_npu
    import logging
    import os
    M = 256
    K = 768
    N = 16
    cpu_x1 = torch.randint(-5, 5, (M, int(K/2)), dtype=torch.int8)
    cpu_x2 = torch.randint(-5, 5, (N, int(K/2)), dtype=torch.int8)
    scale_x2 = torch.randint(-5, 5, (N, math.ceil(K/64), 2), dtype=torch.int8)
    scale_x1 = torch.randint(-5, 5, (M, math.ceil(K/64), 2), dtype=torch.int8)

    x1_npu = cpu_x1.npu()
    x2_npu = cpu_x2.npu().transpose(-1,-2)
    scale_x2_npu = scale_x2.npu().transpose(0, 1)
    scale_x1_npu = scale_x1.npu()

    # Call the npu_quant_matmul function and specify x1_dtype and x2_dtype as torch_npu.float4_e2m1fn_x2
    npu_out = torch_npu.npu_quant_matmul(
        x1_npu,
        x2_npu,
        scale_x2_npu,
        pertoken_scale=scale_x1_npu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.float16,
        group_sizes=[1,1,32],
        x1_dtype=torch_npu.float4_e2m1fn_x2,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
        scale_dtype=torch_npu.float8_e8m0fnu
    )
    ```
  <!-- end id62 -->

- Graph mode (ND layout)
  - Scenarios with `torch.float16` outputs:

    ```python
    import torch
    import torch_npu
    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig
    import logging
    from torchair.core.utils import logger
    logger.setLevel(logging.DEBUG)
    import os
    import numpy as np
    # ENABLE_ACLNN specifies whether to use ACLNN. Valid values: true (uses ACLNN execution) or false (uses online compilation).
    os.environ["ENABLE_ACLNN"] = "true"
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    M = 1
    K = 512
    N = 128
    B = 15
    class MyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, scale, offset, bias):
            return torch_npu.npu_quant_matmul(x1, x2, scale, offset=offset, bias=bias, output_dtype=torch.float16)
    cpu_model = MyModel()
    model = cpu_model.npu()
    cpu_x1 = torch.randint(-1, 1, (B, M, K), dtype=torch.int8)
    cpu_x2 = torch.randint(-1, 1, (B, K, N), dtype=torch.int8)
    scale = torch.randn(1, dtype=torch.float32)
    # If pertoken_scale is not specified and the output data type is float16, call npu_trans_quant_param first to convert scale (offset) from float to int64.
    scale_1 = torch_npu.npu_trans_quant_param(scale.npu(), None)
    bias = torch.randint(-1,1, (B, 1, N), dtype=torch.int32)
    # dynamic=True: dynamic graph mode; dynamic=False: static graph mode
    model = torch.compile(cpu_model, backend=npu_backend, dynamic=True)
    npu_out = model(cpu_x1.npu(), cpu_x2.npu(), scale_1, None, bias.npu())
    ```

  <!-- npu="A3,910b" id75 -->
  - Code sample for `torch.bfloat16` outputs. This example applies only to the following products.

    <!-- npu="910b" id63 -->
    - Atlas A2 products
    <!-- end id63 -->
    <!-- npu="A3" id64 -->
    - Atlas A3 products
    <!-- end id64 -->

    ```python
    # ENABLE_ACLNN selects the ACLNN execution path. The compiled model uses int8 input, two scales, and outputs bfloat16.
    import torch
    import torch_npu
    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig
    import logging
    from torchair.core.utils import logger
    logger.setLevel(logging.DEBUG)
    import os
    import numpy as np
    os.environ["ENABLE_ACLNN"] = "true"
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)

    class MyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, scale, offset, bias, pertoken_scale):
            return torch_npu.npu_quant_matmul(x1, x2.t(), scale, offset=offset, bias=bias, pertoken_scale=pertoken_scale, output_dtype=torch.bfloat16)
    cpu_model = MyModel()
    model = cpu_model.npu()
    m = 15
    k = 11264
    n = 6912
    bias_flag = True
    cpu_x1 = torch.randint(-1, 1, (m, k), dtype=torch.int8)
    cpu_x2 = torch.randint(-1, 1, (n, k), dtype=torch.int8)
    scale = torch.randint(-1,1, (n,), dtype=torch.bfloat16)
    pertoken_scale = torch.randint(-1,1, (m,), dtype=torch.float32)

    bias = torch.randint(-1,1, (n,), dtype=torch.bfloat16)
    model = torch.compile(cpu_model, backend=npu_backend, dynamic=True)
    if bias_flag:
        npu_out = model(cpu_x1.npu(), cpu_x2.npu(), scale.npu(), None, bias.npu(), pertoken_scale.npu())
    else:
        npu_out = model(cpu_x1.npu(), cpu_x2.npu(), scale.npu(), None, None, pertoken_scale.npu())
    ```
  <!-- end id75 -->

- Graph mode call (FRACTAL_NZ)

  <!-- npu="950" id65 -->
  - mx full quantization: `torch_npu.float4_e2m1fn_x2` + `torch_npu.float4_e2m1fn_x2` weightNZ type. The following is an example. Supported only by Ascend 950PR&950DT products

    ```python
    import torch
    import math
    import torch_npu
    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig
    import logging
    from torchair.core.utils import logger
    logger.setLevel(logging.DEBUG)
    import os
    import numpy as np
    # ENABLE_ACLNN specifies whether to use ACLNN. Valid values: true (uses ACLNN execution) or false (uses online compilation).
    os.environ["ENABLE_ACLNN"] = "true"
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    class MyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, scale, offset, bias, pertoken_scale):
            return torch_npu.npu_quant_matmul(x1, x2.transpose(-1,-2), scale.transpose(0,1), offset=offset, bias=bias, pertoken_scale=pertoken_scale, output_dtype=torch.bfloat16,group_sizes=[1,1,32],
        x1_dtype=torch_npu.float4_e2m1fn_x2,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        scale_dtype=torch_npu.float8_e8m0fnu
        )
    cpu_model = MyModel()
    model = cpu_model.npu()
    M = 64
    N = 7168
    K = 2112
    cpu_x1 = torch.randint(-5, 5, (M, int(K/2)), dtype=torch.int8).npu()
    cpu_x2 = torch.randint(-5, 5, (N, int(K/2)), dtype=torch.int8).npu()
    scale_x2 = torch.randint(-5, 5, (N, math.ceil(K/64), 2), dtype=torch.int8)
    scale_x1 = torch.randint(-5, 5, (M, math.ceil(K/64), 2), dtype=torch.int8)
    cpu_x2_t_29 = torch_npu.npu_format_cast(cpu_x2, 29)
    #cpu_x2_t_29 = cpu_x2
    model = torch.compile(cpu_model, backend=npu_backend, dynamic=True)
    npu_out = model(cpu_x1, cpu_x2_t_29, scale_x2.npu(), None, None, scale_x1.npu())
    ```
  <!-- end id65 -->
  <!-- npu="950,310p" id76 -->
  - After transposing x2 to \(batch, **n, k**\), convert the format. Example code is as follows, only supporting the following products:

    <!-- npu="310p" id66 -->
    - Atlas inference products
    <!-- end id66 -->
    <!-- npu="950" id67 -->
    - Ascend 950PR&950DT products
    <!-- end id67 -->

    ```python
    import torch
    import torch_npu
    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig
    import logging
    from torchair.core.utils import logger
    logger.setLevel(logging.DEBUG)
    import os
    import numpy as np
    os.environ["ENABLE_ACLNN"] = "true"
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    M = 1
    K = 512
    N = 128
    B = 15
    class MyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, scale, offset, bias):
            return torch_npu.npu_quant_matmul(x1, x2.transpose(2,1), scale, offset=offset, bias=bias)
    cpu_model = MyModel()
    model = cpu_model.npu()
    cpu_x1 = torch.randint(-1, 1, (B, M, K), dtype=torch.int8).npu()
    cpu_x2 = torch.randint(-1, 1, (B, K, N), dtype=torch.int8).npu()
    # Process x2 into a high-bandwidth format(29) offline to improve performance, please ensure that the input is continuous with (batch,n,k) layout
    cpu_x2_t_29 = torch_npu.npu_format_cast(cpu_x2.transpose(2,1).contiguous(), 29)
    scale = torch.randn(1, dtype=torch.float32).npu()
    offset = torch.randn(1, dtype=torch.float32).npu()
    bias = torch.randint(-1,1, (N,), dtype=torch.int32).npu()
    # Process scale from float32 to int64 offline to improve performance
    scale_1 = torch_npu.npu_trans_quant_param(scale, offset)
    model = torch.compile(cpu_model, backend=npu_backend, dynamic=False)
    npu_out = model(cpu_x1, cpu_x2_t_29, scale_1, offset, bias)
    ```
  <!-- end id76 -->

  <!-- npu="950,A3,910b" id77 -->
  - Convert x2 to format after non-transpose \(batch, **k, n**\). Example code is as follows, supported only for the following products:

    <!-- npu="910b" id68 -->
    - Atlas A2 products
    <!-- end id68 -->
    <!-- npu="A3" id69 -->
    - Atlas A3 products
    <!-- end id69 -->
    <!-- npu="950" id70 -->
    - Ascend 950PR&950DT products
    <!-- end id70 -->

    ```python
    import torch
    import torch_npu
    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig
    import logging
    from torchair.core.utils import logger
    logger.setLevel(logging.DEBUG)
    import os
    import numpy as np
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)

    class MyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, scale, offset, bias, pertoken_scale):
            return torch_npu.npu_quant_matmul(x1, x2, scale, offset=offset, bias=bias, pertoken_scale=pertoken_scale, output_dtype=torch.bfloat16)
    cpu_model = MyModel()
    model = cpu_model.npu()
    m = 15
    k = 11264
    n = 6912
    bias_flag = True
    cpu_x1 = torch.randint(-1, 1, (m, k), dtype=torch.int8)
    cpu_x2 = torch.randint(-1, 1, (n, k), dtype=torch.int8)
    # Process x2 into a high-bandwidth format(29) offline to improve performance, please ensure that the input is continuous with (batch,k,n) layout
    x2_notranspose_29 = torch_npu.npu_format_cast(cpu_x2.npu().transpose(1,0).contiguous(), 29)
    scale = torch.randint(-1,1, (n,), dtype=torch.bfloat16)
    pertoken_scale = torch.randint(-1,1, (m,), dtype=torch.float32)

    bias = torch.randint(-1,1, (n,), dtype=torch.bfloat16)
    model = torch.compile(cpu_model, backend=npu_backend, dynamic=True)
    if bias_flag:
        npu_out = model(cpu_x1.npu(), x2_notranspose_29, scale.npu(), None, bias.npu(), pertoken_scale.npu())
    else:
        npu_out = model(cpu_x1.npu(), x2_notranspose_29, scale.npu(), None, None, pertoken_scale.npu())
    ```
  <!-- end id77 -->
