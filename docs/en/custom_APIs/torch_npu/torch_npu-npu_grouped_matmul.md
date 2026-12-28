# torch\_npu.npu\_grouped\_matmul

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

- **API function**: npu_grouped_matmul is an efficient method for performing grouped computations of multiple matrix multiplication (matmul) operations. This API implements batch processing of multiple matrix multiplication operations by combining matmul operations with the same or similar shapes, reducing memory access overhead and computation resource waste, thereby improving computational efficiency. It is typically used in Mixture of Experts (MoE) models to perform matrix multiplication grouped by experts: `weight` is usually multiple tensors (one for each expert), and `group_list` specifies the token range handled by each expert.

    > [!NOTE]
    > This operator currently supports non-quantization, full quantization, and fake-quantization scenarios. The full quantization and non-quantization scenarios are applicable to training or inference scenarios, and the fake-quantization scenario is applicable only to inference scenarios.

  <details>
  <summary><b>Definition of Terms</b></summary>

  - **Quantization granularity**: Describes the distribution method of quantization parameters for a single matrix.
    - **T** (pertensor): Each tensor shares a single quantization parameter.
    - **C** (per-channel): The quantization target is the right matrix, with each channel having independent parameters.
    - **K** (per token): The object of quantization is the left matrix, with each token having independent parameters.
    - **G** (per group): Group along the reduce axis (that is, K axis), with each group having independent parameters.
    - **B** (per block): Blocked on all axes, each block has independent parameters.
  - **Quantization mode**: The combination of quantization granularity of the left matrix and the right matrix, written as 'left granularity-right granularity'.
    - **T-T**: per-tensor-to-per-tensor.
    - **T-C**: per-tensor-to-per-channel.
    - **K-T**: per-token-to-per-tensor.
    - **K-C**: per-token-to-per-channel.
    - **G-B**: per-group-to-per-block.
    - **K-G**: per-token-to-per-group.
    - **K-CG**: per token-per channel-per group, meaning `x` is quantized per token, `weight` is quantized per group, and output is dequantized per channel.
  - **MX quantization**: Microscaling Formats, a low-precision data representation defined by the OCP "Microscaling Formats (MX) Specification." It is a special case of the per-group quantization mode, with a quantization parameter type of `torch.float8_e8m0fnu` and a group size of 32.
  - **Scenario type**: Describes the matrix involved in quantization and the source of its quantization parameters.
    - **Non-quantization**: Neither the left nor right matrix is quantized.
    - **Full quantization**: Both left and right matrices are quantized.
    - **Fake-quantization**: Quantize only the `weight`.
    - **Static quantization**: Quantization parameters are determined in advance.
    - **Dynamic quantization**: Quantization parameters are calculated online by the caller based on input data and passed in through `scale` (corresponding to `weight`) and `per_token_scale` (corresponding to `x`). The operator itself does not generate quantization parameters.

  </details>

- **Formulas**:

    In the following formulas, the $@$ symbol indicates matrix multiplication, and the $\times$ symbol indicates the Hadamard product.

  - Non-quantization scenario (Formula 1), constraints see [Non-quantization Scenario Constraints](#non-quantization-scenario-constraints)

    $$
    y_i = x_i \text{@} \mathit{weight}_i + \mathit{`bias`}_i
    $$

  - Static quantization (T-T, T-C) scenarios (Equation 2), constraints see [Static Quantization Scenario Constraints](#constraints-for-static-quantization-t-t-t-c-scenarios)

    $$
    y_i = (x_i \text{@} \mathit{weight}_i) \times \mathit{scale}_i + \mathit{offset}_i
    $$

    - `x` is a `torch.int8` input and `bias` is a `torch.int32` input (Formula 2-1):

        $$
        y_i = (x_i \text{@} \mathit{weight}_i + \mathit{bias}_i) \times \mathit{scale}_i + \mathit{offset}_i
        $$

    - `x` with data type `torch.int8` and `bias` with data type `torch.bfloat16`, `torch.float16`, or `torch.float32`, without `offset` (Formula 2-2):

        $$
        y_i = (x_i \text{@} \mathit{weight}_i) \times \mathit{scale}_i + \mathit{bias}_i
        $$

  - Dynamic quantization (K-T, K-C, T-T, T-C) scenarios (Equation 3), constraints can be found in [Dynamic Quantization Scenario Constraints](#dynamic-quantization-k-t-k-c-t-t-t-c-scenario-constraints)

    $$
    y_i = (x_i \text{@} \mathit{weight}_i + \mathit{bias}_i) \times \mathit{scale}_i \times \mathit{pertokenscale}_i
    $$

    - `x` with data type `torch.int8` and `bias` with data type `torch.int32` (Formula 3-1):

        $$
        y_i = (x_i \text{@} \mathit{weight}_i + \mathit{bias}_i) \times \mathit{scale}_i \times \mathit{pertokenscale}_i
        $$

    - `x` with data type `torch.int8` and `bias` with data type `torch.bfloat16`, `torch.float16`, or `torch.float32` (Formula 3-2):

        $$
        y_i = (x_i \text{@} \mathit{weight}_i) \times \mathit{scale}_i \times \mathit{pertokenscale}_i + \mathit{bias}_i
        $$

  - Fake quantization (per-channel, per-group) scenarios (Equation 4), constraints see [Fake Quantization Scenario Constraints](#fake-quantization-per-channel-per-group-scenario-constraints)

    $$
    y_i = x_i \text{@} \left((\mathit{weight}_i + \mathit{antiquant\_offset}_i) \times \mathit{antiquant\_scale}_i\right) + \mathit{bias}_i
    $$

  <!-- npu="950" id5 -->
  - Dynamic Quantization (G-B, MX) scenario (Equation 5): Only applicable to Ascend 950PR&950DT products, constraints see [Dynamic Quantization GB-MX Scenario Constraints](#dynamic-quantization-g-b-mx-scenario-constraints)

    $$
    \mathit{y}_i[m,n] = \sum_{j=0}^{\mathit{k}_{\mathit{loops}}-1}\left(\left(\sum_{k=0}^{\mathit{gsk}-1}\left(\mathit{x}_{\mathit{slice},i} \times \mathit{weight}_{\mathit{slice},i}\right)\right)\times\left(\mathit{pertokenscale}_i\left[\frac{m}{\mathit{gsm}},j\right] \times \mathit{scale}_i\left[j,\frac{n}{\mathit{gsn}}\right]\right)\right) + \mathit{bias}_i[n]
    $$

    where gsm, gsn, and gsk represent the quantization block sizes of the M, N, and K axes, respectively; K<sub>i</sub> is the K size of each group; x_slice<sub>i</sub> represents the vector of the mth row of x<sub>i</sub> with a length of gsk; weight_slice<sub>i</sub> represents the vector of the nth column of weight<sub>i</sub> with a length of gsk. The K axis is sliced starting from j*gsk, where j is in the range [0, k_loops), and k_loops=ceil(K<sub>i</sub>/gsk); a final slice whose length is less than gsk is supported.
  <!-- end id5 -->
  <!-- npu="950" id6 -->
  - Fake-quantization (MX) scenario (Equation 6): Only applicable to Ascend 950PR&950DT products. The constraints and weight carrying methods are shown in [Fake-quantization MX scenario constraints](#fake-quantization-mx-scenario-constraints)
    - When x is a `torch.float16` or `torch.bfloat16` input, and the logical type of weight is FP4 (`torch_npu.float4_e2m1fn_x2`) (formula 6-1):

        $$
        y_i = x_i \text{@} (\mathit{weight}_i \times \mathit{antiquant\_scale}_i) + \mathit{bias}_i
        $$

    - When x is a `torch.float8_e4m3fn` input and the logical type of weight is FP4 (`torch_npu.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2`) (formula 6-2):

        $$
        y_i = (x_i \times \mathit{pertokenscale}_i) \text{@} (\mathit{weight}_i \times \mathit{antiquant\_scale}_i) + \mathit{bias}_i
        $$
  <!-- end id6 -->
  <!-- npu="950" id7 -->
  - Fake Quantization (K-CG) scenario (Equation 7): Only applicable to Ascend 950PR&950DT products, constraints see [Fake Quantization K-CG Scenario Constraints](#fake-quantization-k-cg-scene-constraints)

    $$
    y_i = \left(x_i \text{@} (\mathit{weight}_i \times \mathit{antiquant\_scale}_i)\right) \times \mathit{scale}_i \times \mathit{pertokenscale}_i + \mathit{bias}_i
    $$

    where antiquant_scale<sub>i</sub> is the pergroup quantization parameter of the weight matrix, scale<sub>i</sub> is the perchannel quantization parameter of the weight matrix, and pertokenscale<sub>i</sub> is the pertoken quantization parameter.
  <!-- end id7 -->

### Quick Reference Table for Scenarios

<!-- npu="950" id8 -->
- Ascend 950PR&950DT products

  | Scenario | Formula | Main Quantization Parameters | Constraint Description | Example Call |
  | --- | --- | --- | --- | --- |
  | Non-Quantization | Formula 1 | None | [Non-Quantization Scenario Constraints](#non-quantization-scenario-constraints) | [Non-Quantization Scenario Examples](#non-quantization-scenario-example)<br>[Graph Mode Non-Quantization Examples](#examples-of-non-quantization-scenarios-constraints-see-non-quantization-scenario-constraints) |
  | Static Quantization (T-T, T-C) | Formula 2 | `scale` | [Static Quantization (T-T, T-C) Scenario Constraints](#constraints-for-static-quantization-t-t-t-c-scenarios) | [Full Quantization weightnz Example](#full-quantized-weightnz-example)<br>[Graph Mode Full Quantization Example](#full-quantization-example-in-graph-mode), [Graph Mode Full Quantization weightnz Example](#FullQuantWeightNzExample) |
  | Dynamic Quantization (K-T, K-C, T-T, T-C) | Formula 3 | `scale`, `per_token_scale` | [Dynamic Quantization (K-T, K-C, T-T, T-C) Scenario Constraints](#dynamic-quantization-k-t-k-c-t-t-t-c-scenario-constraints) | [K-T Dynamic Quantization Example](#ascend-950pr-950dt-products-torch_npuhifloat8-input-k-t-dynamic-quantization-scenarios) |
  | Fake quantization (perchannel, pergroup) | Formula 4 | `antiquant_scale`, `antiquant_offset` | [Fake quantization (perchannel, pergroup) scenario constraints](#fake-quantization-per-channel-per-group-scenario-constraints) | [pergroup fake quantization example](#pergroup fake-quantization example) |
  | Dynamic Quantization (G-B, MX) | Formula 5 | `scale`, `per_token_scale` | [Dynamic Quantization (G-B, MX) Scenario Constraints](#dynamic-quantization-g-b-mx-scenario-constraints) | [MX Quantization Example](#ascend-950pr-950dt-products-mx-quantization-scenario-example-mxfp8)<br>[Graph Mode G-B Dynamic Quantization Example](#ascend-950pr-950dt-products-g-b-dynamic-quantization-scenario-example-constraints-see-dynamic-quantization-g-b-mx-scenario-constraints), [Graph Mode MX A4W4 Full Quantization Example](#FigureModeMX-a4w4FullQuantizationExample) |
  | Fake Quantization (MX) | Formula 6 | `antiquant_scale`, `per_token_scale` | [Fake Quantization (MX) Scenario Constraints](#fake-quantization-mx-scenario-constraints) | [MX Fake Quantization Example](#MX fake-quantization example)<br>[Graph Mode MX Fake Quantization Example](#ascend-950pr-950dt-products-mx-fake-quantization-scenario-example-x-is-torchfloat16-weight-is-torchfloat32-torch_npufloat4_e2m1fn_x2-antiquant_scale-uses-torchuint8-to-carry-torchfloat8_e8m0fnu-constraints-see-fake-quantization-mx-scenario-constraints) |
  | Fake Quantization (K-CG) | Formula 7 | `antiquant_scale`, `scale`, `per_token_scale` | [Fake Quantization (K-CG) Scenario Constraints](#fake-quantization-k-cg-scene-constraints) | - |
<!-- end id8 -->

<!-- npu="A3,910b" id9 -->
- Atlas A2 products, Atlas A3 products

  | Scenario | Formula | Main Quantization Parameters | Constraint Description | Example Call |
  | --- | --- | --- | --- | --- |
  | Non-Quantization | Formula 1 | None | [Non-Quantization Scenario Constraints](#non-quantization-scenario-constraints) | [Non-Quantization Scenario Examples](#non-quantization-scenario-example)<br>[Graph Mode Non-Quantization Examples](#examples-of-non-quantization-scenarios-constraints-see-non-quantization-scenario-constraints) |
  | Static Quantization (T-T, T-C) | Formula 2 | `scale` | [Static Quantization (T-T, T-C) Scene Constraints](#constraints-for-static-quantization-t-t-t-c-scenarios) | - |
  | Dynamic Quantization (K-T, K-C, T-T, T-C) | Formula 3 | `scale`, `per_token_scale` | [Dynamic Quantization (K-T, K-C, T-T, T-C) Scenario Constraints](#dynamic-quantization-k-t-k-c-t-t-t-c-scenario-constraints) | - |
  | Fake Quantization (perchannel, pergroup) | Formula 4 | `antiquant_scale`, `antiquant_offset` | [Fake Quantization (perchannel, pergroup) Scenario Constraints](#fake-quantization-per-channel-per-group-scenario-constraints) | - |
<!-- end id9 -->

<!-- npu="310p" id10 -->
- Atlas inference products

  | Scenario | Formula | Main Quantization Parameters | Constraint Description | Example Call |
  | --- | --- | --- | --- | --- |
  | Non-Quantization | Formula 1 | None | [Non-Quantization Scenario Constraints](#non-quantization-scenario-constraints) | [Non-Quantization Scenario Examples](#non-quantization-scenario-example)<br>[Graph Mode Non-Quantization Examples](#examples-of-non-quantization-scenarios-constraints-see-non-quantization-scenario-constraints) |
<!-- end id10 -->

<!-- npu="950" id115 -->
### HiFloat8 output

Ascend 950PR&950DT supports HiFloat8 output with grouping along M in PyTorch eager execution. Graph mode does not support HiFloat8 output. This requires a CANN version whose `aclnnGroupedMatmulV5` supports HiFloat8 output. Pass ND `torch.uint8` tensors containing HiFloat8 encodings for X and W, with logical shapes `[M, K]` and `[E, K, N]`. X is non-transposed and W may be a transposed view. Pass `group_list` as a `torch.int64` NPU tensor. The Python `List[int]` overload does not support HiFloat8 output. The example passes the row count for each expert.

Pass an FP32 NPU tensor of shape `[E]` or `[E, 1]` as `scale=[wscale]`, where `wscale[e] = sx[e] * sw[e] * qy[e]`. The factors `sx` and `sw` are dequantization multipliers, and `qy` is the output quantization multiplier. Leave bias, per-token scale, and activation arguments unset. The returned list contains only `y` of shape `[M, N]`, stored as HiFloat8 encodings in `torch.uint8`.

```python
y, = torch_npu.npu_grouped_matmul(
    [x], [weight], scale=[wscale], group_list=group_list,
    split_item=3, group_type=0, group_list_type=1,
    x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8,
    output_dtype=torch_npu.hifloat8,
)
```
<!-- end id115 -->

## Prototype

```python
torch_npu.npu_grouped_matmul(x, weight, *, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None, activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=-1, group_list_type=0, act_type=0, output_dtype=None, tuning_config=None, x_dtype=None, weight_dtype=None, scale_dtype=None, per_token_scale_dtype=None)
```

## Parameters

- **`x`** (`List[Tensor]`): **Required**. Input matrix list representing the left matrices in MatMul.
  - Valid data types:

    <!-- npu="A3,910b" id11 -->
    - Atlas A2 products and Atlas A3 products: `torch.float16`, `torch.float32`, `torch.bfloat16`, `torch.int8`, or `torch_npu.int4`.
    <!-- end id11 -->
    <!-- npu="310p" id12 -->
    - Atlas inference products: `torch.float16`.
    <!-- end id12 -->
    <!-- npu="950" id13 -->
    - Ascend 950PR&950DT products: supports `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch.float16`, `torch.bfloat16`, `torch.float32`, `torch.int8`, `torch_npu.hifloat8`, `torch_npu.float4_e2m1fn_x2`, `torch_npu.float4_e1m2fn_x2`, `torch_npu.int4`. `torch_npu.int4` uses `torch.int8` or `torch.int32` with a value range of \[-8, 7\]. When using an 8-bit integer tensor to carry `torch_npu.hifloat8`/`torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`, specify the actual type via `x_dtype`. In MXA4W4 scenarios from PyTorch 2.8 and above, if `x.dtype` is already `torch.float4_e2m1fn_x2`, `x_dtype` can be omitted. `torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2` stores two values per byte. For grouping along the M-axis, K must be even; for grouping along the K-axis, M must be even. `torch_npu.float4_e1m2fn_x2` is only supported when the `weight` is in FRACTAL_NZ data layout.
    <!-- end id13 -->

  - The maximum length of the list is supported as follows:
    <!-- npu="A3,910b,310p" id109 -->
    - Atlas A2 products, Atlas A3 products, Atlas inference products: the maximum list length is 128.
    <!-- end id109 -->

    <!-- npu="950" id14 -->
    - Ascend 950PR&950DT products: The maximum list length supported in non-quantized scenarios is 1024, the maximum list length supported in fake-quantized scenarios is 128, and fully quantized scenarios only support a single tensor.
    <!-- end id14 -->

  - When `split_item` = 0 or 1, in multi-tensor combination scenarios (multi-multi-multi, single-multi-single, single-multi-multi, multi-multi-single, see [Supported Scenario Constraints](#supported-scenario-constraints)), tensors support 2 to 6-dimensional inputs; in other cases, tensors only support 2-dimensional inputs. For data type combinations and shape constraints under various quantization scenarios, see [Constraint Description](#constraints).

- **`weight`** (`List[Tensor]`): **Required**. Weight matrix list representing the right matrices in MatMul.
  - Supported data layouts are $ND$/$FRACTAL\_NZ$, with the following supported data types:

    <!-- npu="A3,910b" id15 -->
    - Atlas A2 products, Atlas A3 products:
      - When `group_list` is of type `List[int]`, the data type can be `torch.float16`, `torch.float32`, `torch.bfloat16`, or `torch.int8`.
      - When `group_list` is of type `Tensor`, the data type can be `torch.float16`, `torch.float32`, `torch.bfloat16`, `torch_npu.int4`, or `torch.int8`.
    <!-- end id15 -->
    <!-- npu="310p" id16 -->
    - Atlas inference products: `torch.float16`.
    <!-- end id16 -->
    <!-- npu="950" id17 -->
    - Ascend 950PR&950DT products: supports `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch.int8`, `torch_npu.hifloat8`, `torch.bfloat16`, `torch.float16`, `torch.float32`, `torch_npu.float4_e2m1fn_x2`, `torch_npu.float4_e1m2fn_x2`, `torch.int32`, `torch_npu.int4`. `torch_npu.int4` uses `torch.int8` or `torch.int32` with value ranges \[-8, 7\]. When using 8-bit integer tensors to host `torch_npu.hifloat8`/`torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`, specify the actual type via `weight_dtype`. In fake-quantization scenarios, when `torch.float32` is used to package `torch_npu.float4_e2m1fn_x2`, omit `weight_dtype`. In MXA4W4 scenes from PyTorch 2.8 and above, if `weight.dtype` is already `torch.float4_e2m1fn_x2`, `weight_dtype` can be omitted. `torch_npu.float4_e1m2fn_x2` only supports weights in FRACTAL_NZ data layout. For scenario carrying methods, formats, and transpose requirements, see [Constraint Description](#constraints). You can use `torch_npu.npu_format_cast` to change the weight from $ND$ to $FRACTAL\_NZ$.
    <!-- end id17 -->

  - The maximum length of the list is supported as follows:
    <!-- npu="A3,910b,310p" id110 -->
    - Atlas A2 products, Atlas A3 products, Atlas inference products: the maximum list length is 128.
    <!-- end id110 -->

    <!-- npu="950" id18 -->
    - Ascend 950PR & 950DT series: Non-quantized scenarios support a maximum list length of 1024, fake-quantization scenarios support a maximum list length of 128, fully quantized scenarios only support single tensor; For fully quantized MX and `weight` in FRACTAL_NZ data layout, supports multiple `weight` and multi-tensor inputs, with a maximum tensorlist length of 128.
    <!-- end id18 -->

  - Each input tensor can be 2D or 3D.

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`bias`** (`List[Tensor]`): **Optional**. Independent bias term for each grouped MatMul output.
  - Valid data types:

    <!-- npu="A3,910b" id19 -->
    - Atlas A2 products and Atlas A3 products: `torch.float16`, `torch.float32`, or `torch.int32`.
    <!-- end id19 -->
    <!-- npu="310p" id20 -->
    - Atlas inference products: `torch.float16`.
    <!-- end id20 -->
    <!-- npu="950" id21 -->
    - Ascend 950PR&950DT products: The data type is related to the `x` data type and the quantization scenario. The specific combinations in each scenario are detailed in the [Constraint Description](#constraints). If the combination requirements are not met, None must be passed.
    <!-- end id21 -->

  - The list length must be identical to that of `weight`.
  - Each tensor supports 1-dimensional or 2-dimensional input. For shape requirements in different scenarios, see [Constraints](#constraints).

- **`scale`** (`List[Tensor]`): **Optional**. Scaling factor in quantization parameters, used to scale original values to match the quantized range, corresponding to Formula (2) and Formula (3).
  - Valid data types:

    <!-- npu="A3,910b" id22 -->
    - Atlas A2 products and Atlas A3 products: Only the ND data layout is supported.
      - When `group_list` is of type `List[int]`, the data type can be `torch.int64`.
      - When `group_list` is of type `Tensor`, the data type can be `torch.float32`, `torch.bfloat16`, or `torch.int64`.
    <!-- end id22 -->
    <!-- npu="310p" id23 -->
    - Atlas inference products: Only `None` is supported.
    <!-- end id23 -->
    <!-- npu="950" id24 -->
    - Ascend 950PR&950DT products:
      - ND data layout: When the `group_list` input type is `torch.Tensor`, it supports `torch.int64`, `torch.bfloat16`, `torch.float32`, and `torch.float8_e8m0fnu` (for `x` as `torch.float16`/`torch.bfloat16`, the supported types are detailed in [Constraint Description](#constraints)). Among them, when both `x` and `weight` are `torch_npu.int4`, K-C dynamic quantization and K-G quantization scenarios use `torch.uint64`. The S8S4 K-C fake-quantization scenario also uses `torch.uint64`. `torch.float8_e8m0fnu` requires configuring `scale_dtype` as `torch_npu.float8_e8m0fnu`. In this case, the `dtype` of the `scale` itself no longer applies, but it is still necessary to ensure that the `dtype` of `scale` is an 8-bit data type to maintain the correct shape. The specific types supported in each quantization scenario are detailed in [Constraint Description](#constraints).
      - FRACTAL_NZ data layout: Only supports `torch.float8_e8m0fnu`, and `scale_dtype` must be set to `torch_npu.float8_e8m0fnu`.
    <!-- end id24 -->

  - The list length must be identical to that of `weight`.

  <!-- npu="A3,910b" id25 -->
  - Atlas A2 products and Atlas A3 products: Each input tensor must be 1D.
  <!-- end id25 -->
  <!-- npu="950" id26 -->
  - Ascend 950PR&950DT products: The dimensions of each tensor are related to the quantization scenario and the grouping axis. See [Static Quantization Scenario Constraints](#constraints-for-static-quantization-t-t-t-c-scenarios), [Dynamic Quantization Scenario Constraints](#dynamic-quantization-k-t-k-c-t-t-t-c-scenario-constraints), [Fake Quantization Scenario Constraints](#fake-quantization-per-channel-per-group-scenario-constraints), [Dynamic Quantization GB-MX Scenario Constraints](#dynamic-quantization-g-b-mx-scenario-constraints) for details.
  <!-- end id26 -->

- **`offset`** (`List[Tensor]`): **Optional**. Offset in quantization parameters, used to adjust quantized numerical offsets to more accurately represent original floating-point values, corresponding to Formula (2). Currently, only `None` is supported.

  <!-- npu="A3,910b,310p" id111 -->
  - Atlas A2 products, Atlas A3 products, Atlas inference products: only support passing in None.
  <!-- end id111 -->
  <!-- npu="950" id27 -->
  - Ascend 950PR&950DT products: S8S4 In the K-C fake-quantization scene, the `offset` list contains a `torch.float32` tensor with shape \(g, 1, N\). See [Fake-Quantization Scenario Constraints](#fake-quantization-per-channel-per-group-scenario-constraints).
  <!-- end id27 -->

- **`antiquant_scale`** (`List[Tensor]`): **Optional**. Scaling factor in fake-quantization parameters, used to scale original values to match the fake-quantized range, corresponding to Formula (4).
  - Valid data types:

    <!-- npu="A3,910b" id28 -->
    - Atlas A2 products and Atlas A3 products: `torch.float16` or `torch.bfloat16`.
    <!-- end id28 -->
    <!-- npu="310p" id29 -->
    - Atlas inference products: Only `None` is supported.
    <!-- end id29 -->
    <!-- npu="950" id30 -->
    - Ascend 950PR&950DT products: `torch.float16`, `torch.bfloat16`, `torch.float8_e8m0fnu`, among which `torch.float8_e8m0fnu` needs to be carried using `torch.uint8`.
    <!-- end id30 -->

  - The list length must be identical to that of `weight`.
  - The shape of each tensor varies depending on the quantization mode (perchannel, pergroup, MX, K-CG). For details, refer to [Per-Channel/Per-Group Quantization Constraints](#fake-quantization-per-channel-per-group-scenario-constraints), [MX Quantization Constraints](#fake-quantization-mx-scenario-constraints), and [K-CG Quantization Constraints](#fake-quantization-k-cg-scene-constraints).

- **`antiquant_offset`** (`List[Tensor]`): **Optional**. Offset in fake-quantization parameters, used to adjust fake-quantized numerical offsets to more accurately represent original floating-point values, corresponding to Formula (4).
  - Valid data types:

    <!-- npu="A3,910b" id31 -->
    - Atlas A2 products and Atlas A3 products: `torch.float16` or `torch.bfloat16`.
    <!-- end id31 -->
    <!-- npu="310p" id32 -->
    - Atlas inference products: Only `None` is supported.
    <!-- end id32 -->
    <!-- npu="950" id33 -->
    - Ascend 950PR&950DT products: `torch.float16` or `torch.bfloat16`.
    <!-- end id33 -->

  - The list length must be identical to that of `weight`.
  - Each tensor must have an identical input dimension to that of `antiquant_scale`.

- **`per_token_scale`** (`List[Tensor]`): **Optional**. Scaling factor in quantization parameters, used to scale original values to match the quantized range, representing the scaling factor introduced by `x` quantization in `pertoken` quantization parameters, corresponding to Formula (3).
  - When `group_list` is of type `List[int]`, only `None` can be provided.
  - When `group_list` is of type `Tensor`:

    <!-- npu="A3,910b" id34 -->
    - Atlas A2 products, Atlas A3 products: The data type can be `torch.float32`.
    <!-- end id34 -->
    <!-- npu="950" id35 -->
    - Ascend 950PR&950DT products: The data type can be `torch.float32` or `torch.float8_e8m0fnu`. For `torch.float8_e8m0fnu`, `per_token_scale_dtype` needs to be set to `torch_npu.float8_e8m0fnu`. In this case, the `dtype` of `per_token_scale` itself will no longer take effect, but it is still necessary to ensure that the `dtype` of `per_token_scale` is an 8-bit data type to maintain the correct shape.
    <!-- end id35 -->
    <!-- npu="310p" id36 -->
    - Atlas inference products: Only `None` is supported.
    <!-- end id36 -->

  - The list length must be identical to that of `x`.

    <!-- npu="A3,910b" id37 -->
    - Atlas A2 products and Atlas A3 products: Each input tensor must be 1D.
    <!-- end id37 -->
    <!-- npu="950" id38 -->
    - Ascend 950PR&950DT products: The dimensions of each tensor are related to the quantization scenario (MX quantization, MX fake quantization, K-CG fake quantization). For details, see [Dynamic Quantization GB-MX Scenario Constraints](#dynamic-quantization-g-b-mx-scenario-constraints), [Fake Quantization MX Scenario Constraints](#fake-quantization-mx-scenario-constraints), [Fake Quantization K-CG Scenario Constraints](#fake-quantization-k-cg-scene-constraints).
    <!-- end id38 -->

- **`group_list`** (`List[int]`/`torch.Tensor`): **Optional**. Grouping index indicating the index mapping of MatMul along dimension `0` of `x`. The data layout can be $ND$, and the data type can be `torch.int64`.

  <!-- npu="310p" id39 -->
  - Atlas inference products: Only the `torch.Tensor` type is supported. Each input tensor must be 1D, and the length must be identical to that of `weight`.
  <!-- end id39 -->
  <!-- npu="A3,910b" id40 -->
  - Atlas A2 products and Atlas A3 products: Both `List[int]` and `torch.Tensor` types are supported. If the type is `torch.Tensor`, each input tensor must be 1D, and the length must be identical to that of `weight`.
  <!-- end id40 -->
  <!-- npu="950" id41 -->
  - Ascend 950PR&950DT products: Only supports `torch.Tensor` type. The length of the list corresponds to the number of groups: when `group_type` is 0 and `weight` is a single tensor, the length is consistent with the highest dimension E of `weight`. Represented according to `group_list_type`
    - `group_list_type`=0 (cumulative sum): 1D, the values represent the end positions of each group along the grouping axis (for example, `[2, 2, 5]` indicates 3 groups). The last value corresponds to the size of the grouping axis, corresponding to the M axis of `x` when `group_type` is 0, or the K axis when `group_type` is 2, and the last value does not exceed the size of that axis.
    - `group_list_type`=1 (Group Size): 1D, the values represent the size of each group along the grouping axis (for example, `[2, 0, 3]`). The sum of all group sizes (total) must not exceed the size of the grouping axis.
    - `group_list_type`=2 (index + group size): 2D `[E, 2]`, each row is `[groupIdx, groupSize]` (for example, `[[0, 2], [2, 3], [1, 0]]`). The sum of the values in the second column does not exceed the size of the grouping axis.
  <!-- end id41 -->
  - Configuration requirements:
    - When `group_list` is of type `List[int]`, the configuration must be a non-negative increasing sequence, and the length cannot be 0.
    - When `group_list` is of type `Tensor`:
      - When `group_list_type` is set to `0`, `group_list` must be a non-negative monotonically non-decreasing sequence.
      - When `group_list_type` is set to `1`, `group_list` must be a non-negative sequence, and the length cannot be `1`.
      - When `group_list_type` is 2, the shape of `group_list` is [E, 2], where E represents the number of groups. The data is arranged as [[groupIdx0, groupSize0], [groupIdx1, groupSize1], ...], where groupSize is the size of each group along the grouping axis and must be non-negative. All groups with non-zero groupSize are arranged in order of groupIdx at the front, and all groups with groupSize of 0 are arranged in order of groupIdx at the back, ensuring non-zero groups come first, zero-value groups come later, and that each group is internally ordered.

- **`activation_input`** (`List[Tensor]`): **Optional**. Backward input of the activation function. Currently, only `None` is supported.
- **`activation_quant_scale`** (`List[Tensor]`): **Optional**. Reserved parameter. Currently, only `None` is supported.
- **`activation_quant_offset`** (`List[Tensor]`): **Optional**. Reserved parameter. Currently, only `None` is supported.
- **`split_item`** (`int`): **Optional**. Specifies the split mode. The data type can be `int64`.
  - `0` or `1`: The output contains multiple tensors, and the number matches that of `weight`.
  - `2` or `3`: The output is a single tensor.

  <!-- npu="A3,910b,310p" id112 -->
  - Atlas A2 products, Atlas A3 products, Atlas inference products: Supports values 0, 1, 2, 3. The specific value is constrained by the scenario. For details, refer to [Supported Scenario Constraints](#supported-scenario-constraints).
  <!-- end id112 -->
  <!-- npu="950" id42 -->
  - Ascend 950PR&950DT products: Non-quantized and fake-quantized support values 0/1/2/3, fully quantized currently supports values 2 and 3.
  <!-- end id42 -->

- **`group_type`** (`int`): **Optional**. The grouping axis. The data type can be `int64`.
  - When `group_list` is of type `List[int]`, only `None` is supported.
  - When the input type of `group_list` is `Tensor`, if the matrix multiplication is C[m,n] = A[m,k] x B[k,n], the supported enumeration values for `group_type` are: -1 means no grouping; 0 means grouping along the m-axis; 1 means grouping along the n-axis; 2 means grouping along the k-axis.

    <!-- npu="A3,910b" id43 -->
    - Atlas A2 products and Atlas A3 products: Currently, the value can be `-1`, `0`, or `2`.
    <!-- end id43 -->
    <!-- npu="310p" id44 -->
    - Atlas inference products: Currently, only `0` is supported.
    <!-- end id44 -->
    <!-- npu="950" id45 -->
    - Ascend 950PR&950DT products:
      - Non-quantization scenarios support the values -1, 0, and 2. The value 2 is not supported in weightNz scenarios.
      - Full quantization scenarios support taking 0 or 2.
      - Fake-quantization scenarios support the values -1 and 0.
    <!-- end id45 -->

- **`group_list_type`** (`int`): **Optional**. Representation format of `group_list`. The data type can be `int64`.
  - When `group_list` is of type `List[int]`, only `None` is supported.
  - When `group_list` is of type `Tensor`, valid values are `0`, `1`, or `2`.
    - 0: Default value, the values in `group_list` are the cumulative sum (cumsum) results of the group axis sizes. For example, `[2, 2, 5]` represents 3 groups, with the end positions of each group being 2, 2, and 5, respectively.
    - 1: The values in `group_list` represent the size of each group on the grouping axis. For example, `[2, 0, 3]` indicates 3 groups, with sizes of 2, 0, and 3 respectively.
    - 2: The shape of `group_list` is [E, 2], where E represents the number of groups. The data is arranged as [[groupIdx0, groupSize0], [groupIdx1, groupSize1], ...], where groupSize is the size of each group along the grouping axis. For example, `[[0, 2], [2, 3], [1, 0]]` represents the indices and sizes of 3 groups.

    <!-- npu="A3,910b" id46 -->
    - Atlas A2 products and Atlas A3 products: The value `2` is supported only when the data type of `x` and `weight` is `torch.int8`, and `group_type` is set to `0` (m-axis grouping).
    <!-- end id46 -->
    <!-- npu="310p" id47 -->
    - Atlas inference products: The value `2` is not supported.
    <!-- end id47 -->
    <!-- npu="950" id48 -->
    - Ascend 950PR&950DT products:
      - Only supported in full-quantization scenarios and when `group_type` is 0 (M-axis grouping) with a value of 2; not supported in other scenarios.
      - In the K-CG fake-quantization scenario, `group_list_type` only supports the value 1.
    <!-- end id48 -->

- **`act_type`** (`int`): **Optional**. Activation function type. The data type can be `int64`.
  - When `group_list` is of type `List[int]`, only `None` is supported.
  - When `group_list` is of type `Tensor`, valid enum values are: `0` (no activation), `1` (`RELU` activation), `2` (`GELU_TANH` activation), `3` (not supported), `4` (`FAST_GELU` activation), or `5` (`SILU` activation).

    <!-- npu="A3,910b" id49 -->
    - Atlas A2 products, Atlas A3 products: Support input of 0, 1, 2, 4, 5.
    <!-- end id49 -->
    <!-- npu="310p" id50 -->
    - Atlas inference products: Currently, only `0` is supported.
    <!-- end id50 -->
    <!-- npu="950" id51 -->
    - Ascend 950PR&950DT products: Currently supports input values 0, 1, 2, 4, 5. For the specific support range under each quantization scenario, see [Constraint Description](#constraints).
    <!-- end id51 -->

- **`output_dtype`** (`torch.dtype` or `int`): **Optional**. The output data type. Supported configurations include:
  - `None`: Default value. The output data type is identical to that of `x`.
  - Except for HiFloat8 output, `output_dtype` must match the data type of `y`. See the `y` column in the data type tables under [Constraints](#constraints).
  <!-- npu="950" id116 -->
  - For [HiFloat8 output](#hifloat8-output), set `output_dtype` to `torch_npu.hifloat8`. The returned tensor `y` stores HiFloat8 encodings as `torch.uint8`.
  <!-- end id116 -->

- **`tuning_config`** (`List[int]`): **Optional**. The first element in this list specifies the expected number of tokens processed by each expert. During operator tiling, optimization is performed based on this element for higher performance. For details about the usage scenarios, see [Constraints](#constraints). Elements starting from the second element are reserved for future extensions and can be omitted. This parameter can be omitted if it is not used.
  <!-- npu="A3,910b" id113 -->
  - Atlas A2 products, Atlas A3 products: This parameter is currently not supported.
  <!-- end id113 -->
  <!-- npu="310p" id52 -->
  - Atlas inference products: This parameter is not supported currently.
  <!-- end id52 -->
  <!-- npu="950" id53 -->
  - Ascend 950PR&950DT products: Currently only supported in S8S4 K-C and S8S4 K-CG fake-quantization scenarios, as well as in quantization scenario data type combinations that meet the [General Constraints](#general-constraints) (input `x` is `torch.int8` and in the single-tensor single-expert scenario).
    - The first element indicates the expected number of tokens processed by each expert. It supports 0 and positive integers, and the value range is [0, min(M, UINT32_MAX)], where M is the number of rows of the input `x`. The value 0 indicates that no expected value is specified; a positive integer indicates the expected number of tokens processed by each expert and must not be greater than M. Currently, this value is only validated and saved, and does not participate in actual tuning computation.
    - The second element only supports 0 or 1. If set to 0 or not passed, the `weight` special format is not enabled. `weight` is parsed according to the standard \[E, K, N\] logical layout. When set to 1, the `weight` special format is enabled, only supporting perchannel scenarios where `offset` is not empty. In this case, `weight` must be arranged according to \[E, N, K\] and converted to FRACTAL_NZ data layout, with the `weight` list length set to 1. For example, passing `[0, 1]` means no expected token count is specified, and the `weight` special format is enabled.
  <!-- end id53 -->

- **`x_dtype`** (`int`): **Optional**. Real data type of the input `x`. The default value is `None`, which means the real data type of the input `x` is the same as the `dtype` of the input `x`.

  <!-- npu="A3,910b,310p" id54 -->
  - Atlas A2 products, Atlas A3 products, Atlas inference products: This parameter is not supported currently.
  <!-- end id54 -->
  <!-- npu="950" id55 -->
  - Ascend 950PR&950DT products: `torch_npu.hifloat8`, `torch_npu.float4_e2m1fn_x2`, and `torch_npu.float4_e1m2fn_x2` are supported.
  <!-- end id55 -->

- **`weight_dtype`** (`int`): **Optional**. Real data type of the input `weight`. The default value is `None`, which means the real data type of the input `weight` is the same as the `dtype` of the input `weight`. In fake-quantization scenarios where `torch.float32` is used to represent `torch_npu.float4_e2m1fn_x2`, this parameter does not need to be passed.

  <!-- npu="A3,910b,310p" id56 -->
  - Atlas A2 products, Atlas A3 products, Atlas inference products: This parameter is not supported currently.
  <!-- end id56 -->
  <!-- npu="950" id57 -->
  - Ascend 950PR&950DT products: `torch_npu.hifloat8`, `torch_npu.float4_e2m1fn_x2`, and `torch_npu.float4_e1m2fn_x2` are supported.
  <!-- end id57 -->

- **`scale_dtype`** (`int`): **Optional**. Real data type of the input `scale`. The default value is `None`, which means the real data type of the input `scale` is the same as the `dtype` of the input `scale`.

  <!-- npu="A3,910b,310p" id58 -->
  - Atlas A2 products, Atlas A3 products, Atlas inference products: This parameter is not supported currently.
  <!-- end id58 -->
  <!-- npu="950" id59 -->
  - Ascend 950PR&950DT products: Only `torch.float8_e8m0fnu` is supported currently.
  <!-- end id59 -->

- **`per_token_scale_dtype`** (`int`): **Optional**. Real data type of the input `per_token_scale`. The default value is `None`, which means the real data type of `per_token_scale` is the same as the `dtype` of the input `per_token_scale`.

  <!-- npu="A3,910b,310p" id60 -->
  - Atlas A2 products, Atlas A3 products, Atlas inference products: This parameter is not supported currently.
  <!-- end id60 -->
  <!-- npu="950" id61 -->
  - Ascend 950PR&950DT products: Only `torch.float8_e8m0fnu` is supported currently.
  <!-- end id61 -->

## Return Values

**`y`** (`List[Tensor]`): Output tensor. The data layout can be ND.

- When `split_item` is set to `0` or `1`, the number of returned tensors is identical to that of `weight`.
- When `split_item` is set to `2` or `3`, a single tensor is returned.

## Constraints

> [!NOTE]
>
> If the table of scenario constraints involves combinations of data types, optional quantization parameters that are not listed do not need to be passed in the corresponding scenarios. For example, if [non-quantized scenario constraints](#non-quantization-scenario-constraints) involve `x`, `weight`, `y`, `bias`, and `output_dtype`, then optional parameters `scale`, `offset`, `antiquant_scale`, `antiquant_offset`, and `per_token_scale` do not need to be passed.

### General Constraints

- This API can be used in inference scenarios.
- This API supports single-operator mode and TorchAir graph mode.
- The combination of the number of tensors for input `x`, `weight`, and output `y` is called a scenario: 'single' represents a single tensor, 'multiple' represents multiple tensors, and the scenario order is x, weight, y. For example, 'single-multiple-single' means that `x` is a single tensor, `weight` is multiple tensors, and `y` is a single tensor. The supported scenarios and limitations for each product can be found in [Supported Scenario Constraints](#supported-scenario-constraints).
- The size of the last dimension of each tensor in `x` and `weight` should be less than InnerLimit. The last dimension of `x`<sub>i</sub> refers to the K axis of `x`<sub>i</sub> when `x` is not transposed, or the M axis of `x`<sub>i</sub> when `x` is transposed. The last dimension of `weight`<sub>i</sub> refers to the N axis of `weight`<sub>i</sub> when `weight` is not transposed, or the K axis of `weight`<sub>i</sub> when `weight` is transposed.
- The size of each dimension of every tensor in `x` and `weight`, after 32-byte alignment, should all be less than the maximum value of int32, 2147483647.

  <!-- npu="A3,910b" id62 -->
  - Atlas A2 products and Atlas A3 products: The inner dimension limit `InnerLimit` is fixed at `65536`.
  <!-- end id62 -->

- When `split_item` is 0 or 1, the number of returned tensors is the same as `weight`. When it is 2 or 3, one tensor is returned.
- Except for HiFloat8 output, set `output_dtype` to match the data type of `y`. If omitted, the output has the same data type as `x`.
- Requirements for `group_list` configuration values: When the input type is `List[int]`, it must be a non-negative increasing sequence and cannot be of length 0. When the input type is `Tensor`, if `group_list_type` is 0, it must be non-negative and monotonically non-decreasing. If it is 1, it must be non-negative and cannot have length 0. If it is 2, its shape must be [E, 2] and the group size must be non-negative, with non-zero groups placed before zero groups in order.

    <!-- npu="950" id63 -->
  - Ascend 950PR&950DT products: The WeightNZ scenario is described as follows
    - Only fake-quantization and full quantization (input `x`/`weight` data type `torch.int8`, `x`/`weight` data type `torch.float8_e4m3fn`/`torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2` and `scale_dtype` and `per_token_scale_dtype` set to `torch.float8_e8m0fnu`) weight supports $FRACTAL\_NZ$ data format.
    - In fully quantized scenarios, when `weight` is input in $FRACTAL\_NZ$ data format, neither the K axis nor the N axis can be set to 1. In MXFP4 scenarios, K must be greater than 2. If weight is not transposed, N must be greater than 2. MXFP4 scenarios support static graph mode, but dynamic graph mode is not supported. In MXFP4 static graph mode, E must be greater than 1 and K must be greater than 64. When x and weight are both `torch_npu.int4`, graph mode is not supported; K must remain 8-aligned.
  <!-- end id63 -->

  <!-- npu="950" id64 -->
  - Ascend 950PR&950DT products: `tuning_config` usage scenario restrictions
    - S8S4 K-C and S8S4 K-CG fake-quantization scenarios.
    - Quantization scenarios: The input is `torch.int8`, the output is `torch.int32`/`torch.bfloat16`/`torch.float16`/`torch.int8`, and the scenario is single-tensor single-expert. The data types are as follows.

      | x | weight | output_dtype | y |
      | --- | --- | --- | --- |
      | `torch.int8` | `torch.int8` | `torch.int8` | `torch.int8` |
      | `torch.int8` | `torch.int8` | `torch.bfloat16` | `torch.bfloat16` |
      | `torch.int8` | `torch.int8` | `torch.float16` | `torch.float16` |
      | `torch.int8` | `torch.int8` | `torch.int32` | `torch.int32` |
  <!-- end id64 -->

### Supported Scenario Constraints

> [!NOTE]
>
> - Quantization and fake-quantization are supported only when `group_type` is set to `-1` or `0`.
> - Only per-token quantization scenarios support activation function computation. The range of values for `act_type` in each scenario can be found in the constraints for the respective scenario.
> - x, weight, y inputs are TensorList. "Single" = single-element TensorList, "multiple" = multi-element TensorList.

<!-- npu="A3,910b" id65 -->
- Atlas A2 products, Atlas A3 products: The following scenarios are supported when the `group_list` input type is `List[int]`.

  | x | weight | y | split_item | group_list | Other Scenario Restrictions |
  | --- | --- | --- | --- | --- | --- |
  | Multiple | Multiple | Multiple | 0/1 | When the tensor in `x` has more than 2 dimensions, it must be passed as empty; when the tensor in `x` has 2 dimensions and is passed, the difference must correspond one-to-one with the first dimension of the tensor in `x` | The dimensions of the tensors in `x` must be consistent and support 2-6 dimensions; `weight` must be 2-dimensional, and `y` must have the same dimensions as `x` |
  | Single | Multiple | Single | 2/3 | Must be passed, the last value is equal to the first dimension of the tensor in `x` | 1) `x`, `weight`, `y` must be 2-dimensional;<br> 2) The N-axis of each tensor in `weight` must be equal |
  | Single | Multiple | Multiple | 0/1 | Must be passed, the difference must correspond one-to-one with the first dimension of the tensor in `y` | `x`, `weight`, and `y` must be 2-dimensional |
  | Multiple | Multiple | Single | 2/3 | Optional, if provided, the difference must correspond one-to-one with the first dimension of the tensors in `x` | 1) `x`, `weight`, and `y` must be 2-dimensional; <br> 2) The N axis of each tensor in `weight` must be the same |

  The constraints for each quantization scenario under this product are as follows: [Non-quantization](#non-quantization-scenario-constraints), [Static Quantization (T-T, T-C)](#constraints-for-static-quantization-t-t-t-c-scenarios), [Dynamic Quantization (K-T, K-C, T-T, T-C)](#dynamic-quantization-k-t-k-c-t-t-t-c-scenario-constraints), [Fake Quantization (perchannel, pergroup)](#fake-quantization-per-channel-per-group-scenario-constraints).
<!-- end id65 -->

<!-- npu="A3,910b" id66 -->
- Atlas A2 products, Atlas A3 products: The following scenarios are supported when the `group_list` input type is `Tensor`.

  | group_type | x | weight | y | split_item | group_list | transpose | Other Scenario Restrictions |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | -1 | Many | Many | Many | 0/1 | Must pass empty | x not transposed; weight can be transposed (all tensors need to be consistent) | tensors in `x` must have the same dimensions and support 2-6 dimensions, `weight` must be 2-dimensional, `y` dimension is the same as `x` |
  | 0 | Single | Single | Single | 2/3 | Must be passed; see [`group_list`](#parameters) for the value requirements when `group_list_type` is 0/1/2; maximum 1024 groups | x not transposed; weight can be transposed | `weight` must be 3-dimensional, `x` and `y` must be 2-dimensional |
  | 0 | Single | Multiple | Single | 2/3 | Required; for `group_list_type` values of 0/1/2, see [`group_list`](#parameters) for value requirements; maximum 128 groups | x not transposed; weight can be transposed (all tensors must be consistent) | 1) `x`, `weight`, and `y` must be 2-dimensional;<br> 2) The N axis of each tensor in `weight` must be equal |
  | 0 | Many | Many | Single | 2/3 | Optional, if provided must meet the value requirements of `group_list_type` being 0/1/2; maximum 128 groups | x not transposed; weight can be transposed (all tensors need to be consistent) | 1) `x`, `weight`, and `y` must be 2-dimensional; <br> 2) The N axis of each tensor in `weight` must be equal |
  | 2 | single | single | single | 2/3 | Must be passed; see [`group_list`](#parameters) for the value requirements when `group_list_type` is 0/1/2; maximum 1024 groups | x must be transposed; weight not transposed | `x` and `weight` need to be 2-dimensional, `y` needs to be 3-dimensional |

  The constraints for each quantization scenario under this product are as follows: [Non-quantization](#non-quantization-scenario-constraints), [Static Quantization (T-T, T-C)](#constraints-for-static-quantization-t-t-t-c-scenarios), [Dynamic Quantization (K-T, K-C, T-T, T-C)](#dynamic-quantization-k-t-k-c-t-t-t-c-scenario-constraints), [Fake Quantization (perchannel, pergroup)](#fake-quantization-per-channel-per-group-scenario-constraints).
<!-- end id66 -->

<!-- npu="310p" id67 -->
- Atlas inference products: The following scenarios are supported when the `group_list` input type is `Tensor`

  The inputs and outputs support only the `torch.float16` data type. The N-axis size of the output `y` must be a multiple of `16`.

  | group_type | x | weight | y | split_item | group_list | transpose | Other Scenario Restrictions |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 0 | Single | Single | Single | 2/3 | Must be passed; see [`group_list`](#parameters) for the value requirements when `group_list_type` is 0/1; maximum of 1024 groups | x not transposed; weight can be transposed | `weight` must be 3-dimensional, `x` and `y` must be 2-dimensional |

  The constraints for each quantization scenario under this product can be found at: [Non-Quantization](#non-quantization-scenario-constraints).
<!-- end id67 -->

<!-- npu="950" id68 -->
- Ascend 950PR&950DT products: The scenarios supported when the `group_list` input type is `Tensor` are as follows

  > [!NOTE]
  >
  > - Full quantization only supports single-single-single scenarios with `group_type` of 0 and 2, and is only supported for training scenarios with full quantization when the input x and weight are `torch_npu.hifloat8`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, or `torch_npu.float4_e2m1fn_x2`, that is, when `group_type` is 2.
  > - Fake-quantization scenarios support multi-multi-multi scenarios with `group_type` of -1, and single-single-single and single-multi-single scenarios with `group_type` of 0. Single-multi-single indicates that `x` is a single tensor, `weight` is multiple tensors, and `y` is a single tensor.
  >   - perchannel fake-quantization scenarios where the input `x` is `torch.float16`/`torch.bfloat16` and `weight` is `torch.int8`/`torch.int32` (`torch_npu.int4`).
  >   - pergroup fake-quantization scenarios where the input `x` is `torch.float16`/`torch.bfloat16` and `weight` is `torch.int32` (`torch_npu.int4`).
  > - Activation function computation is not supported in fake-quantization scenarios. In full quantization scenarios, when x and weight are `torch.int8`, the quantization mode is static T-C quantization or dynamic K-C quantization, and the scale type is `torch.float32`/`torch.bfloat16`, the `act_type` parameter supports passing 0, 1, 2, 4, 5. In other full quantization scenarios, the `act_type` parameter only supports passing 0.
  > - In non-quantized scenarios, when the data types of `x`, `weight`, and `y` are `torch.float16`/`torch.bfloat16`, the data layout is ND, and `group_type` is 0/-1, the `act_type` parameter supports passing in 0/1/2; in other scenarios, the `act_type` parameter only supports passing in 0.
  > x, weight, y inputs are TensorList. "Single" = single-element TensorList, "Multiple" = multi-element TensorList.

  | group_type | x | weight | y | split_item | group_list | transpose | Other Scenario Restrictions |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | -1 | Many | Many | Many | 0/1 (non-quantized only supports 0) | Must pass empty | x is not transposed; weight can be transposed (all tensors need to be consistent) | 1) Non-quantized/fake-quantized supports `bias` (1D tensor List [(n),...], length must match `weight`);<br> 2) In per-group fake-quantization, the last dimension of `weight` must be even and K must be an integer multiple of group_size;<br> 3) All tensor dimensions in `x` must be consistent (2D for non-quantized and per-group fake-quantization, 2–6D for other scenarios), `weight` must be 2D, `y` is consistent with `x` |
  | 0 | Single | Single | Single | 2/3 | Mandatory; see [`group_list`](#parameters) for the value requirements when `group_list_type` is 0/1/2; maximum 1024 groups | x not transposed; weight can be transposed or not (both `x` and `weight` are `torch_npu.int4`, and when `weight` is ND, only non-transposed is supported) | 1) `weight` single tensor must be 3D, `x` and `y` must be 2D;<br> 2) K-axis cannot be 0;<br> 3) For MX/K-CG fake-quantized `weight`, the last 2 dimensions must be 32B aligned;<br> 4) In quantization scenarios, `bias` is only supported when `x` is `torch.int8`/float4 series; both non-quantized and fake-quantized support `bias`;<br> 5) `bias` shape must be (g, n);<br> 6) MX and per-channel dtypes and transpose exceptions refer to constraints of each scenario |
  | 0 | Single | Many | Single | 2/3 | Must be passed; When `group_list_type` is 0/1/2, the value requirements are shown in [`group_list`](#parameters); Maximum 128 groups (non-quantized 1024) | x does not transpose; weight can be transposed (all tensors must be uniform) | 1) `x` and `y` require 2 dimensions (M, K)/(M, N);<br> 2) `weight` requires 2 dimensions (N, K) or (K, N) and all tensors have equal N-axes;<br> 3) For fully quantized MX and `weight` in FRACTAL_NZ data layout, `bias` is not supported; <br> 4) Non-quantized and fake-quantization scenarios support `bias` (1-dimensional tensorList) |
  | 0 | Many | Many | Single | 2/3 | Optional, if provided must meet the value requirements of `group_list_type` 0/1; maximum 128 groups (1024 for non-quantized) | x not transposed; weight can be transposed (all tensors must be consistent) | 1) `x`, `weight`, and `y` must be 2-dimensional;<br> 2) The N axis of each tensor in `weight` must be equal;<br> 3) Non-quantized scenario supports `bias` (1-dimensional tensor list, length equal to `weight`) |
  | 2 | Single | Single | Single | 2/3 | Required; for values when `group_list_type` is 0/1, see [`group_list`](#parameters); maximum 1024 groups | x must be transposed; weight not transposed | 1) `x` and `weight` need to be 2-dimensional, `y` needs to be 3-dimensional;<br> 2) Single operator mode supports total `K`=0, in graph mode K axis cannot be 0;<br> 3) In fully quantized scenarios, `scale` cannot be `torch.int64`;<br> 4) `bias` is not supported;<br> 5) Only ND to ND input/output is supported |
  | 2 | Single | Multiple | Multiple | 0/1 | Optional, if provided must meet the value requirements of `group_list_type` 0/1; maximum 1024 groups | x must be transposed; weight not transposed | 1) `x`, `weight`, and `y` must be 2-dimensional; <br> 2) The shape of non-group axes cannot be 0; <br> 3) Only ND-to-ND is supported; <br> 4) `bias` is not supported; <br> 5) Only non-quantized scenarios are supported |

  The constraints for each quantization scenario under this product are as follows: [Non-Quantized](#non-quantization-scenario-constraints), [Static Quantization (T-T, T-C)](#constraints-for-static-quantization-t-t-t-c-scenarios), [Dynamic Quantization (K-T, K-C, T-T, T-C)](#dynamic-quantization-k-t-k-c-t-t-t-c-scenario-constraints), [Fake Quantization (perchannel, pergroup)](#fake-quantization-per-channel-per-group-scenario-constraints), [Dynamic Quantization (G-B, MX)](#dynamic-quantization-g-b-mx-scenario-constraints), [Fake Quantization (MX)](#fake-quantization-mx-scenario-constraints), [Fake Quantization (K-CG)](#fake-quantization-k-cg-scene-constraints).
<!-- end id68 -->

### Non-quantization Scenario Constraints

The supported combinations of the number of tensors are shown in [Supported Scenario Constraints](#supported-scenario-constraints).

- The data type combinations of input `x`, `weight`, and output `y`, as well as `bias` and `output_dtype`, must meet the requirements in the table below.

  <!-- npu="950" id69 -->
  - Ascend 950PR&950DT products

    | x | weight | bias | output_dtype | y |
    | --- | --- | --- | --- | --- |
    | `torch.float16` | `torch.float16` | `torch.float16`/`torch.float32` | None | `torch.float16` |
    | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16`/`torch.float32` | None | `torch.bfloat16` |
    | `torch.float32` | `torch.float32` | `torch.float32` | None | `torch.float32` |

    - The maximum length supported by the list is 1024.
    - When `weight` is input as `torch.float16` or `torch.bfloat16` and the last two dimensions of shape are aligned to 32B, the data format supports $FRACTAL\_NZ$.
    - `group_type` supports -1, 0, 2. The value `2` is not supported for `weight` in the FRACTAL_NZ data layout.
    - When the data types of `x`, `weight`, and `y` are `torch.float16`/`torch.bfloat16`, the data layout is $ND$, and `group_type` is 0/-1, `act_type` supports passing 0/1/2; in other scenarios, `act_type` only supports passing 0.
    - `split_item` supports 0/1/2/3. When `x` inputs multiple tensors and `y` outputs multiple tensors, only 0 is supported. When `x` is a single tensor and `y` outputs multiple tensors, only 1 is supported. When `y` is a single tensor, 2/3 are supported.
    - Examples: [Non-quantization scenario example](#non-quantization-scenario-example), [Non-quantization weightNZ example](#Non-quantization-weightNZ-example)
    - Graph pattern scene constraints:
      - `x_dtype` only supports passing in None, and `weight_dtype` only supports passing in None.
      - In scenarios where `x` inputs multiple tensors and `y` outputs multiple tensors, the `split_item` parameter only supports input 0. In scenarios where `x` inputs a single tensor and `y` outputs multiple tensors, the `split_item` parameter only supports input 1. In scenarios where `y` outputs a single tensor, the `split_item` parameter supports inputs 2/3.
      - Example: [Image Mode Non-Quantized Example](#examples-of-non-quantization-scenarios-constraints-see-non-quantization-scenario-constraints)
  <!-- end id69 -->

  <!-- npu="A3,910b" id70 -->
  - Atlas A2 products, Atlas A3 products

    - When the input type of `group_list` is `List[int]`

      | x | weight | bias | output_dtype | y |
      | --- | --- | --- | --- | --- |
      | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float16` |
      | `torch.bfloat16` | `torch.bfloat16` | `torch.float32` | `torch.bfloat16` | `torch.bfloat16` |
      | `torch.float32` | `torch.float32` | `torch.float32` | `torch.float32` | `torch.float32` |

    - When `group_list` is of type `Tensor`

      | x | weight | bias | output_dtype | y |
      | --- | --- | --- | --- | --- |
      | `torch.float16` | `torch.float16` | `torch.float16` | None/`torch.float16` | `torch.float16` |
      | `torch.bfloat16` | `torch.bfloat16` | `torch.float32` | None/`torch.bfloat16` | `torch.bfloat16` |
      | `torch.float32` | `torch.float32` | `torch.float32` | None/`torch.float32` (only if x/weight/y are all single tensors) | `torch.float32` |

    - `group_type` supports values -1, 0, and 2. Transposition of `x` is not supported.
    - `act_type` supports passing in 0, 1, 2, 4, 5.
  <!-- end id70 -->

  <!-- npu="310p" id71 -->
  - Atlas inference products:
    - `x`, `weight`, `bias`, `output_dtype`, and `y` only support the `torch.float16` data type.
    - The size of the n-axis of `y` needs to be a multiple of 16.
    - `group_type` only supports 0, `act_type` only supports passing in 0, and `split_item` only supports 2 or 3.
    - `weight` transposition is supported; `x` transposition is not supported.
  <!-- end id71 -->

### Constraints for Static Quantization (T-T, T-C) Scenarios

The supported combinations of the number of tensors are shown in [Supported Scenario Constraints](#supported-scenario-constraints).

<!-- npu="950" id72 -->
- Ascend 950PR&950DT products

  - The combination of data types for input `x`, `weight`, and output `y` must meet the following table (the input type for `group_list` is `Tensor`).

    | x | weight | bias | scale | output_dtype | y |
    | --- | --- | --- | --- | --- | --- |
    | `torch.int8` | `torch.int8` | `torch.int32`/None | `torch.int64` | `torch.float16`/`torch.bfloat16`/`torch.int8` | `torch.float16`/`torch.bfloat16`/`torch.int8` |
    | `torch.int8` | `torch.int8` | `torch.int32`/`torch.bfloat16`/`torch.float32`/None | `torch.bfloat16`/`torch.float32` | `torch.bfloat16` | `torch.bfloat16` |
    | `torch.int8` | `torch.int8` | `torch.int32`/`torch.float16`/`torch.float32`/None | `torch.float32` | `torch.float16` | `torch.float16` |
    | `torch.int8` | `torch.int8` | `torch.int32`/None | None/`torch.int64` | `torch.int32` | `torch.int32` |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | None | `torch.int64`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | None | `torch.float32` | `torch_npu.hifloat8` (`group_type=0` only) | `torch.uint8` (HiFloat8 encodings) |
    | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | None | `torch.int64`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |

  - The shape constraints of `scale` and `per_token_scale` in a single-scene scenario (where g corresponds to the shape size of `group_list`, M matches the m dimension of x, K matches the k dimension of x, and N matches the n dimension of weight):
    - `scale` is a single tensor, 2D or 1D (shape is (g, N) for C quantization scenario; shape is (g, 1) or (g,) for T quantization scenario). In the `torch.int8` output scenario, only C quantization is supported, with shape (g, N).
    - `per_token_scale` does not need to be assigned a value.

  - HiFloat8 output only supports `group_type=0` (M-axis grouping). For other static quantization scenarios, `group_type` supports values 0 (M-axis grouping) and 2 (K-axis grouping): When `group_type` is 0, `x` only supports non-transposed form, with shape (M, K). When `group_type` is 2, `x` must be transposed, with shape (K, M).
  - `bias` is only supported when the input `x` has `dtype` of `torch.int8`.
  - `act_type`: When `x` and `weight` are `torch.int8`, the quantization mode is static T-C quantization, and the `scale` type is `torch.float32`/`torch.bfloat16`, passing 0, 1, 2, 4, 5 is supported; in all other fully quantized scenarios, only 0 is supported.
  - `scale` as `torch.int64` is not supported in single-only scenarios where `group_type` is `2`.
  - Example: [Full quantization weightnz example](#full-quantized-weightnz-example)
  - Graph pattern scene constraints:
    - If the output data type `y` is `torch.int8`, running in graph mode is not supported.
    - Examples: [Full Quantization in Graph Mode Example](#full-quantization-example-in-graph-mode), [Full Quantization weightnz in Graph Mode Example](#FullQuantWeightNzExample)

<!-- end id72 -->

<!-- npu="A3,910b" id73 -->
- Atlas A2 products, Atlas A3 products

  - When the input type of `group_list` is `List[int]`

    | x | weight | bias | scale | output_dtype | y |
    | --- | --- | --- | --- | --- | --- |
    | `torch.int8` | `torch.int8` | `torch.int32` | `torch.int64` | `torch.int8` | `torch.int8` |

  - When `group_list` is of type `Tensor`

    | x | weight | bias | scale | output_dtype | y |
    | --- | --- | --- | --- | --- | --- |
    | `torch.int8` | `torch.int8` | `torch.int32` | `torch.int64` | None/`torch.int8` | `torch.int8` |
    | `torch.int8` | `torch.int8` | `torch.int32` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` |
    | `torch.int8` | `torch.int8` | `torch.int32` | `torch.float32` | `torch.float16` | `torch.float16` |

  - Quantization and fake-quantization only support scenarios where `group_type` is -1 and 0; Transposition of `x` is not supported.
<!-- end id73 -->

<!-- npu="310p" id74 -->
- Atlas inference products: This scenario is not currently supported.
<!-- end id74 -->

### Dynamic Quantization (K-T, K-C, T-T, T-C) Scenario Constraints

The supported combinations of the number of tensors are shown in [Supported Scenario Constraints](#supported-scenario-constraints).

<!-- npu="950" id75 -->
- Ascend 950PR&950DT products

  - The combination of data types for input `x`, `weight`, and output `y` must meet the following table (the input type for `group_list` is `Tensor`).

    | Scene | x | weight | bias | scale | per_token_scale | output_dtype | y |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | K-T && K-C Dynamic Quantization | `torch.int8` | `torch.int8` | `torch.int32`/`torch.bfloat16`/`torch.float32`/None | `torch.bfloat16`/`torch.float32` | `torch.float32` | `torch.bfloat16` | `torch.bfloat16` |
    | K-T && K-C Dynamic Quantization | `torch.int8` | `torch.int8` | `torch.int32`/`torch.float16`/`torch.float32`/None | `torch.float32` | `torch.float32` | `torch.float16` | `torch.float16` |
    | K-T && K-C Dynamic Quantization | `torch_npu.hifloat8` | `torch_npu.hifloat8` | None | `torch.float32` | `torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | K-T & K-C Dynamic Quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | None | `torch.float32` | `torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | K-C Dynamic Quantization | `torch_npu.int4` | `torch_npu.int4` | None | `torch.uint64` | `torch.float32` | `torch.float16`/`torch.bfloat16` | `torch.float16`/`torch.bfloat16` |
    | K-G Quantization | `torch_npu.int4` | `torch_npu.int4` | None | `torch.uint64` | `torch.float32` | `torch.float16`/`torch.bfloat16` | `torch.float16`/`torch.bfloat16` |
    | T-C && T-T Dynamic Quantization | `torch_npu.hifloat8` | `torch_npu.hifloat8` | None | `torch.float32` | `torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | T-C && T-T Dynamic Quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | None | `torch.float32` | `torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |

  - The shape constraints of `scale` and `per_token_scale` in a single-scene scenario (where g corresponds to the shape size of `group_list`, M matches the m dimension of x, K matches the k dimension of x, and N matches the n dimension of weight)

    | group_type | Quantization Mode | Shape Restriction |
    | --- | --- | --- |
    | 0/2 | K-T && K-C Dynamic Quantization | <li>scale is a single tensor, 2D or 1D (shape is (g, N) for C quantization scenario; shape is (g, 1) or (g,) for T quantization scenario).</li><li>per_token_scale is a single tensor, when group_type equals 0, the shape is 1D (M,); when group_type equals 2, the shape is 2D (g, M).</li> |
    | 0/2 | T-T dynamic quantization | Both scale and per_token_scale are a single tensor. When 2D, the shape is (g, 1); when 1D, the shape is (g, ). |
    | 0/2 | T-C dynamic quantization | <li>scale is a single tensor, with a 2-dimensional shape (g, N).</li><li>per_token_scale is a single tensor, 2-dimensional or 1-dimensional (when 2-dimensional, shape is (g, 1); when 1-dimensional, shape is (g, )).</li> |
    | 0 | K-G Quantization | <li>scale is a single tensor, with shape 3D (E, G, N), $G$ must be divisible by $K$, and $k/G$ must be even</li><li>per_token_scale is a single tensor, with shape 1D (M,)</li> |

  - `group_type` supports values 0 and 2.
  - `act_type` only supports passing in 0 (K-C dynamic quantization and when `scale` is `torch.float32`/`torch.bfloat16`, 0, 1, 2, 4, 5 are supported).
  - Explanation of the fully quantified special scenario of singles

    | `group_type` | Trigger Condition | Quantization Mode Selection |
    | --- | --- | --- |
    | 0 or 2 | N=1, the shape of `scale` is (g, 1), `weight` can be quantized either per-tensor or per-channel | Prefer per-tensor quantization mode |
    | 2 | M=1, the shape of `per_token_scale` is (g, 1), `x` can be quantized per token or per tensor | Prefer per tensor quantization mode |
    | 2 | K<128 and N≤128, the shape of `scale` is 2D (g, 1) | Always process using G-B dynamic quantization; if non-G-B dynamic quantization is needed, `scale` is recommended to be 1D (g,) |
    | 0 | g = M, and the shape of `per_token_scale` is (g,) or (g, 1) | When `per_token_scale` is (g,) (that is, K > 128), `x` selects per-token quantization; when it is (g, 1) (that is, K ≤ 128), the quantization mode follows `weight` selection: perchannel/pertensor → pertensor, perblock → pergroup |
    | 2 | K<128, M≠1 | When N≤128, `x` selects per-group quantization; when N>128, choose according to the `weight` quantization mode: per-channel/per-tensor → per-token, per-block → per-group |
    | 2 | K<128, M=1, the shape of `per_token_scale` is (g, 1) | When N≤128, `x` selects per-group quantization; when N>128, choose according to the `weight` quantization mode: per-channel/per-tensor → per-tensor, per-block → per-group |
    | - | Full quantization `torch_npu.int4` scenario, `x` is per-token quantized, `weight` is per-group quantized | The number of per-groups G must divide K and K/G must be even; after `weight` is transposed as weightNZ, K/G is aligned to 64, K is aligned to 64, and N is aligned to 16 |

  - Examples: [k-t dynamic quantization example](#ascend-950pr-950dt-products-torch_npuhifloat8-input-k-t-dynamic-quantization-scenarios), [full int8 quantization - dynamic k-c example](#full-quant-int8-dynamic-k-c-example), [full int4-perchannel quantization example](#full-quantization-int4-per-channel-example)
  - Graph mode scene constraints (graph mode examples not yet provided)
    - If both `x` and `weight` input types are `torch_npu.int4`, graph mode is not supported for the time being.
<!-- end id75 -->

<!-- npu="A3,910b" id76 -->
- Atlas A2 products, Atlas A3 products

  - When `group_list` is of type `Tensor`

    | Scene | x | weight | bias | scale | per_token_scale | output_dtype | y |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | per-token full quantization | `torch.int8` | `torch.int8` | `torch.int32` | `torch.bfloat16` | `torch.float32` | `torch.bfloat16` | `torch.bfloat16` |
    | per-token full quantization | `torch.int8` | `torch.int8` | `torch.int32` | `torch.float32` | `torch.float32` | `torch.float16` | `torch.float16` |

  - Quantization and fake-quantization only support scenarios where `group_type` is -1 and 0; Transposition of `x` is not supported.
<!-- end id76 -->

<!-- npu="310p" id77 -->
- Atlas inference products: This scenario is not currently supported.
<!-- end id77 -->

### Fake-quantization (per-channel, per-group) scenario constraints

The supported combinations of the number of tensors are shown in [Supported Scenario Constraints](#supported-scenario-constraints).

<!-- npu="950" id78 -->
- Ascend 950PR&950DT products

  - The combination of data types for input `x`, `weight`, and output `y` must meet the following table (the input type of `group_list` is `Tensor`); for the K-CG fake quantization scenario (including S8S4 K-CG), the data types, shapes, and required parameters (`scale` and `per_token_scale`) are detailed in [Fake Quantization (K-CG) Scenario Constraints](#fake-quantization-k-cg-scene-constraints).

    | Scene | x | weight | bias | antiquant_scale | antiquant_offset | output_dtype | y |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | per-channel fake quantization | `torch.float16`/`torch.bfloat16` | `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.hifloat8` | `torch.float16`/`torch.bfloat16`/`torch.float32`/None | `torch.float16`/`torch.bfloat16` | None | `torch.float16`/`torch.bfloat16`/None | `torch.float16`/`torch.bfloat16` |
    | per-channel fake quantization | `torch.float16`/`torch.bfloat16` | `torch.int8`/`torch.int32` (`torch_npu.int4`) | `torch.float16`/`torch.bfloat16`/`torch.float32`/None | `torch.float16`/`torch.bfloat16` | `torch.float16`/`torch.bfloat16`/None | `torch.float16`/`torch.bfloat16`/None | `torch.float16`/`torch.bfloat16` |
    | pergroup fake quantization | `torch.float16`/`torch.bfloat16` | `torch.int32`(`torch_npu.int4`) | `torch.float16`/`torch.float32`/None | `torch.float16`/`torch.bfloat16` | `torch.float16`/`torch.bfloat16`/None | `torch.float16`/`torch.bfloat16`/None | `torch.float16`/`torch.bfloat16` |
    | S8S4 K-C Fake Quantization | `torch.int8` | `torch_npu.int4` | `torch.float32` | None | None | `torch.float16`/`torch.bfloat16` | `torch.float16`/`torch.bfloat16` |

  - The shape restrictions for `antiquant_scale`, `scale`, and `per_token_scale` in each mode are as follows (where g is the shape size of `group_list`, M and K correspond to the m and k of x, and N corresponds to the n of weight).

    | group_type | Quantization Mode | Shape Restriction |
    | --- | --- | --- |
    | -1 | perchannel | antiquant_scale is multiple tensors, and each tensor is 1D with the shape (ni). |
    | 0 | perchannel | antiquant_scale is a single tensor with a 2-dimensional shape (g, N). |
    | -1 | pergroup | <li>group_size supports 32/64/128/256, the pergroup count G=k/gs, and K must be divisible by gs.</li><li>antiquant_scale/antiquant_offset are multiple tensors, and each tensor is 2D with the shape (Gi, ni) and is fixed as non-transposed.</li> |
    | 0 | pergroup | <li>group_size supports 32/64/128/256, the number of pergroup G = k/gs, and K must be divisible by gs.</li><li>antiquant_scale/antiquant_offset is a single tensor, with a shape of 3 dimensions (g, G, N), and is fixed as non-transposed.</li> |
    | 0 | S8S4 K-C | Both scale and offset are a single tensor with the shape (g, 1, N); per_token_scale is a single tensor with the shape (M). |

  - `group_type` supports values -1 and 0, but activation function calculation is not supported (`act_type` only supports passing in 0).
  - For S8S4 K-C fake quantization, `scale` uses `torch.uint64`. When `offset` is configured, its data type is `torch.float32`.
  - When `weight` is of type `torch.float32`/`torch.int32`, you can use [torch_npu.npu_convert_weight_to_int4pack](torch_npu-npu_convert_weight_to_int4pack.md) to achieve 1 `torch.float32` carrying 8 `torch_npu.float4_e2m1fn_x2` or 1 `torch.int32` carrying 8 `torch_npu.int4` inputs, and `weight_dtype` is not passed at this time. When `weight` is `torch_npu.int4`, packing operation is also required.
  - In the MXA8W4 scenario, `weight` can use `torch.uint8` to carry FP4 (`torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`), with each byte storing two FP4 values. `E=1` and `K=64` are not supported in either static graph or dynamic graph mode, where E is the number of groups.
  - In per-group scenarios, the last dimension of `weight` must be even, and K must be an integer multiple of `group_size`; in multi-multi-multi scenarios, `weight` not being transposed is not supported.
  - Graph pattern scene constraints:
    - `offset`, `activation_input`, `activation_quant_scale`, and `activation_quant_offset` only support passing in None.
    - `x_dtype` only supports passing None, and `weight_dtype` supports passing None or `torch_npu.hifloat8`.
    - In the per-group quantization scenario where `x_dtype` is `torch.float16`/`torch.bfloat16` and `weight_dtype` is `torch_npu.int4`, running in graph mode is not supported.
  - Examples: [a16w4 fake-quantization example](#ascend-950pr-950dt-products-a16w4-example-of-a-fake-quantization-scenario), [pergroup fake-quantization example](#pergroup fake-quantization example), [s8s4-k-c fake-quantization example](#ascend-950pr-950dt-products-s8s4-k-c-fake-quantization-example)
<!-- end id78 -->

<!-- npu="A3,910b" id79 -->
- Atlas A2 products, Atlas A3 products

  - When the input type of `group_list` is `List[int]`

    | x | weight | bias | antiquant_scale | antiquant_offset | output_dtype | y |
    | --- | --- | --- | --- | --- | --- | --- |
    | `torch.float16` | `torch.int8` | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float16` |
    | `torch.bfloat16` | `torch.int8` | `torch.float32` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` |

  - When `group_list` is of type `Tensor`

    | x | weight | bias | antiquant_scale | antiquant_offset | output_dtype | y |
    | --- | --- | --- | --- | --- | --- | --- |
    | `torch.float16` | `torch.int8`/`torch_npu.int4` | `torch.float16` | `torch.float16` | `torch.float16` | None/`torch.float16` | `torch.float16` |
    | `torch.bfloat16` | `torch.int8`/`torch_npu.int4` | `torch.float32` | `torch.bfloat16` | `torch.bfloat16` | None/`torch.bfloat16` | `torch.bfloat16` |

  - If the type of `weight` is `torch.int8`, only the per-channel mode is supported. If the type of `weight` is `torch_npu.int4`, both per-channel and per-group modes are supported. For per-group mode, the number of groups G or G<sub>i</sub> must be able to divide the corresponding k<sub>i</sub> exactly. If `weight` is a multi-tensor, define the per-group length s<sub>i</sub> = k<sub>i</sub> / G<sub>i</sub>, and it is required that all s<sub>i</sub> (i=1,2,...,g) are equal.
  - If the type of `weight` is `torch_npu.int4`, then the last dimension of each tensor group in `weight` should be even. The last dimension of '<sub>weight'i</sub> refers to the N-axis of <sub>weight'i</sub> when `weight` is not transposed, or the K-axis of '<sub>weight'i</sub> when transposed. And in pergroup scenarios, when `weight` is transposed, the pergroup length s<sub>i</sub> must be even. tensor transpose: refers to a scenario where the tensor shape is \[M,K\], the stride is \[1,M\], and the data layout is \[K,M\], that is, non-continuous tensor.
  - `torch_npu.int4` type data is not currently supported by PyTorch. When needed, `torch.int32` data can be used to represent `torch_npu.int4` through the [torch_npu.npu_quantize](torch_npu-npu_quantize.md) API.
  - Quantization and fake-quantization only support scenarios where `group_type` is -1 and 0; Transposition of `x` is not supported.
<!-- end id79 -->

<!-- npu="310p" id80 -->
- Atlas inference products: This scenario is not currently supported.
<!-- end id80 -->

### Dynamic Quantization (G-B, MX) Scenario Constraints

The supported combinations of the number of tensors are shown in [Supported Scenario Constraints](#supported-scenario-constraints).

<!-- npu="950" id81 -->
- Ascend 950PR&950DT products

  - The combination of data types for input `x`, `weight`, and output `y` must meet the following table (the input type for `group_list` is `Tensor`).

    | Scene | x | weight | bias | scale | per_token_scale | output_dtype | y |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | MXA8W8 (fully quantized) | $ND$ supports `torch.float8_e4m3fn`/`torch.float8_e5m2`, $FRACTAL\_NZ$ supports `torch.float8_e4m3fn` | $ND$ supports `torch.float8_e4m3fn`/`torch.float8_e5m2`, $FRACTAL\_NZ$ supports `torch.float8_e4m3fn` | None | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | MXA4W4 (fully quantized) | Differentiated by `weight` format: $ND$ supports `torch_npu.float4_e2m1fn_x2`, $FRACTAL\_NZ$ supports `torch_npu.float4_e1m2fn_x2`/`torch_npu.float4_e2m1fn_x2` | $ND$ supports `torch_npu.float4_e2m1fn_x2`, $FRACTAL\_NZ$ supports `torch_npu.float4_e1m2fn_x2`/`torch_npu.float4_e2m1fn_x2` | `torch.float32`/None | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | G-B Dynamic Quantization | `torch_npu.hifloat8` | `torch_npu.hifloat8` | None | `torch.float32` | `torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |
    | G-B Dynamic Quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | None | `torch.float32` | `torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` | `torch.float16`/`torch.bfloat16`/`torch.float32` |

  - The shape constraints of `scale` and `per_token_scale` in a single-scene scenario (where g corresponds to the shape size of `group_list`, M matches the m dimension of x, K matches the k dimension of x, and N matches the n dimension of weight)

    | group_type | Quantization Mode | Shape Restriction |
    | --- | --- | --- |
    | 0 | MX Quantization | In calculation formula (5), gsm = gsn = 1, gsk = 32. Both scale and per_token_scale are single tensors. The shape of scale supports (g, N, ceil(K/64), 2) or (g, ceil(K/64), N, 2), while the shape of per_token_scale only supports (M, ceil(K/64), 2). When the input x is `torch_npu.float4_e2m1fn_x2`, K must be even and not equal to 2. When the weight is not transposed, N must also be even. |
    | 2 | MX Quantization | In calculation formula (5), gsm = gsn = 1, gsk = 32. Both scale and per_token_scale are single tensors. The scale shape only supports (K//64 + g, N, 2), and the per_token_scale shape only supports (K//64 + g, M, 2). When the input x is `torch_npu.float4_e2m1fn_x2` and K is 1, M and N must not be 2. |
    | 0 | G-B Dynamic Quantization | In calculation formula (5), gsm = 1, gsn = gsk = 128. The scale is a single tensor; the scale is 3-dimensional, with shape (g, ceil(K/128), ceil(N/128)) or (g, ceil(N/128), ceil(K/128)).<br>per_token_scale is a single tensor; per_token_scale is 2-dimensional, with shape (M, ceil(K/128)). |
    | 2 | G-B Dynamic Quantization | In calculation formula (5), gsm = 1, gsn = gsk = 128. scale is a single tensor, scale is 2-dimensional, shape is (K//128 + g, ceil(N/128)).<br>per_token_scale is a single tensor, per_token_scale is 2-dimensional, shape is (K//128 + g, M) |

  - In MX quantization's M-axis grouped scenario, the `scale` tensor needs to have 4 dimensions for each tensor. In the `weight` multi-tensor input scenario, each tensor should have 3 dimensions and possess the same transpose attributes as `weight`. In MX quantization's K-axis grouped scenario, the `scale` tensor needs to have 3 dimensions for each tensor and possess the same transpose attributes as `weight`.
  - In MX quantization, `per_token_scale` needs to be 3-dimensional for each tensor and must have the same transpose properties as `x`.
  - `group_type` supports values 0 (M-axis grouping) and 2 (K-axis grouping): When `group_type` is 0, `x` only supports non-transposed form, with shape (M, K). When `group_type` is 2, `x` must be transposed, with shape (K, M).
  - When MX is fully quantized and the `weight` is in FRACTAL_NZ data layout, multiple `weight` and multiple tensor inputs are supported, with a maximum list length of 128.
  - `scale` as `torch.int64` is not supported in single-single scenarios where `group_type` is `2`; single-single scenarios with `group_type` equal to 2 only support ND-to-ND input and output.
  - scale NZ affinity format usage constraints:
    - Only MX quantization scenarios are supported, where the `scale` data type is `torch.float8_e8m0fnu`.
    - When using the NZ affinity format with `scale`, `weight` must be in the FRACTAL_NZ data layout.
    - The data types of `x` and `weight` support only `torch.float8_e4m3fn`.
    - Only non-transposed `weight` scenarios are supported.
    - Only `group_type` of 0, that is, M-axis grouping, is supported.
    - Graph mode is not supported; only single-operator mode is supported.
    - In single-tensor scenarios, the storage shape of the scale NZ affinity format is $[E, \lceil N/16 \rceil, \lceil K/64 \rceil, 16, 2]$; in multi-tensor scenarios, the storage shape of each scale tensor is $[\lceil N_i/16 \rceil, \lceil K_i/64 \rceil, 16, 2]$.
  - Examples: [MX Quantization Example](#ascend-950pr-950dt-products-mx-quantization-scenario-example-mxfp8), [G-B Dynamic Quantization Example](#ascend-950pr-950dt-products-g-b-dynamic-quantization-scenario-example), [MXA4W4 Full Quantization Example](#MX-a4w4-full-quantification-example)
  - Graph pattern scene constraints:
    - MX is fully quantized and the `weight` input format is $FRACTAL\_NZ$. If the `weight` input is tensor, graph mode is not supported.
    - Examples: [Graph Mode G-B Dynamic Quantization Example](#ascend-950pr-950dt-products-g-b-dynamic-quantization-scenario-example-constraints-see-dynamic-quantization-g-b-mx-scenario-constraints), [Graph Mode MXA4W4 Full Quantization Example](#FigureModeMX-a4w4FullQuantizationExample)
<!-- end id81 -->

<!-- npu="A3,910b" id82 -->
- Atlas A2 products, Atlas A3 products: This scenario is not currently supported.
<!-- end id82 -->

<!-- npu="310p" id83 -->
- Atlas inference products: This scenario is not currently supported.
<!-- end id83 -->

### Fake-Quantization (MX) Scenario Constraints

The supported combinations of the number of tensors are shown in [Supported Scenario Constraints](#supported-scenario-constraints).

<!-- npu="950" id84 -->
- Ascend 950PR&950DT products

  - The combination of data types for input `x`, `weight`, and output `y` must meet the following table (the input type for `group_list` is `Tensor`).

    | x | weight | bias | antiquant_scale | per_token_scale | output_dtype | y |
    | --- | --- | --- | --- | --- | --- | --- |
    | `torch.float16`/`torch.bfloat16` | `torch.float32` (`torch_npu.float4_e2m1fn_x2`) | `torch.float16`/`torch.bfloat16`/`torch.float32`/None | `torch.float8_e8m0fnu` | None | `torch.float16`/`torch.bfloat16`/None | `torch.float16`/`torch.bfloat16` |
    | `torch.float8_e4m3fn` | `torch.uint8`/`torch.int8` (`torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`) | `torch.float16`/`torch.bfloat16` | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | `torch.float16`/`torch.bfloat16` | `torch.float16`/`torch.bfloat16` |

  - The shape constraints for `antiquant_scale` and `per_token_scale` (where g is the shape size of `group_list`, M and K correspond to the m and k of `x`, respectively, N corresponds to the n of `weight`. When `group_type` is 0, the number of per-group G = K/32, and K must be divisible by 32):
    - `x` is `torch.float16`/`torch.bfloat16`, `weight` is `torch.float32` (in the `torch_npu.float4_e2m1fn_x2` scenario): `antiquant_scale` is a single tensor with a 3-dimensional shape (g, K/32, N).
    - `x` is `torch.float8_e4m3fn`, `weight` is `torch.uint8`/`torch.int8` (carrying `torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`) scenario:
      - G must be an even number.
      - Single scene only: `antiquant_scale` is a single tensor with a 4-dimensional shape (g, N, K/64, 2).
      - Single scene only: `per_token_scale` is a single tensor with a shape of 3 dimensions (M, K/64, 2).
      - Single and multiple single scenarios: Each `weight` corresponds to an `antiquant_scale` (the list length is the same as `weight`), and each tensor in `antiquant_scale` is 3-dimensional, with shape (N, K/64, 2), and the transpose attribute is the same as the corresponding `weight`.
      - Single and multiple single scenarios: `per_token_scale` corresponds to a single `x`, which is a single tensor with a shape of 3 dimensions (M, K/64, 2).

  - `group_type` supports values -1 and 0; `group_list_type` supports values 0 and 1, and supports 2 only in full quantization scenarios when `group_type` is 0.
  - Activation function computation is not supported (`act_type` only supports passing in 0).
  - When `weight` is in FRACTAL_NZ data layout, [WeightNZ Scenario Description](#general-constraints) applies.
  - Transposition requires differentiation according to the combination of the two data types in the above table:
    - `x` is `torch.float16`/`torch.bfloat16`, `weight` is `torch.float32` (holding `torch_npu.float4_e2m1fn_x2`): only supports `x` not transposed and `weight` not transposed.
    - `x` is `torch.float8_e4m3fn`, `weight` is `torch.uint8`/`torch.int8` (carrying `torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`): only supports `x` not transposed and `weight` transposed.
  - `x` is `torch.float8_e4m3fn`, `weight` is `torch.uint8`/`torch.int8` (carrying `torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`): `output_dtype` must be explicitly passed, and the data type of `bias` must be consistent with `output_dtype`.
  - The last two dimensions of `weight` need to be aligned to 32B. When `weight` is of type `torch.float32`/`torch.int32`, it needs to be packed according to the [constraints in the fake quantization scenario](#fake-quantization-per-channel-per-group-scenario-constraints).
  - For fully quantized MX quantization and entering `weight` in the FRACTAL_NZ data layout, single-multi-single scenarios are supported. Passing `bias` is not supported.
  - Examples: [MX fake-quantization example](#MX fake-quantization example), [MXA8W4 fake-quantization single-multiple example](#MXa8w4 fake-quantized single and multi-single example)
  - An example of the graph mode can be seen in [Graph Mode MX Fake-Quantization Example](#ascend-950pr-950dt-products-mx-fake-quantization-scenario-example-x-is-torchfloat16-weight-is-torchfloat32-torch_npufloat4_e2m1fn_x2-antiquant_scale-uses-torchuint8-to-carry-torchfloat8_e8m0fnu-constraints-see-fake-quantization-mx-scenario-constraints), and its constraints are consistent with this section.
<!-- end id84 -->

<!-- npu="A3,910b" id85 -->
- Atlas A2 products, Atlas A3 products: This scenario is not currently supported.
<!-- end id85 -->

<!-- npu="310p" id86 -->
- Atlas inference products: This scenario is not currently supported.
<!-- end id86 -->

### Fake-Quantization (K-CG) Scene Constraints

The supported combinations of the number of tensors are shown in [Supported Scenario Constraints](#supported-scenario-constraints).

<!-- npu="950" id87 -->
- Ascend 950PR&950DT products

  - The combination of data types for input `x`, `weight`, and output `y` must meet the following table (the input type for `group_list` is `Tensor`).

    | x | weight | bias | antiquant_scale | scale | per_token_scale | output_dtype | y |
    | --- | --- | --- | --- | --- | --- | --- | --- |
    | `torch.int8` | `torch.int32` (`torch_npu.int4`) | `torch.float32` | `torch.float16` | `torch.float32` | `torch.float32` | `torch.float16`/`torch.bfloat16` | `torch.float16`/`torch.bfloat16` |

  - `group_list_type` only supports the value 1, in which case the values in `group_list` indicate the size of each group along the grouping axis.
  - `antiquant_scale` is a single tensor with a 3-dimensional shape (g, G, N), where the number per group G = K/gs. The value of gs can be 128, 192, 256, or 512, and it is required that K can be evenly divided by gs.
  - `per_token_scale` is a single tensor with a 1-dimensional shape (M).
  - Regular K-CG sub-scenario: `scale` is a single tensor with a 2-dimensional shape (g, N).
  - S8S4 K-CG subscene: `scale` is a single tensor with a shape of 3 dimensions (g, K/256, N).
  - `group_type` supports taking 0 (M-axis grouping).
  - Activation function computation is not supported (`act_type` only supports passing in 0).
  - The last two dimensions of `weight` need to be aligned to 32B.
<!-- end id87 -->

<!-- npu="A3,910b" id88 -->
- Atlas A2 products, Atlas A3 products: This scenario is not currently supported.
<!-- end id88 -->

<!-- npu="310p" id89 -->
- Atlas inference products: This scenario is not currently supported.
<!-- end id89 -->

## Example

- The following examples are indexed by quantification scenarios:

  - General examples (applicable to all products): [Non-quantization scenario examples](#non-quantization-scenario-example), [Graph mode non-quantization examples](#examples-of-non-quantization-scenarios-constraints-see-non-quantization-scenario-constraints)

  <!-- npu="950" id90 -->
  - Non-quantization: [Non-quantization weightnz example](#Non-quantization-weightNZ-example)
  - Static quantization (T-T, T-C): [Full quantization weightnz example](#full-quantized-weightnz-example)
  - Dynamic Quantization (K-T, K-C, T-T, T-C): [K-T Dynamic Quantization Example](#ascend-950pr-950dt-products-torch_npuhifloat8-input-k-t-dynamic-quantization-scenarios), [Full Quantization int8 - Dynamic K-C Example](#full-quant-int8-dynamic-k-c-example), [Full Quantization int4 - Per Channel Example](#full-quantization-int4-per-channel-example)
  - Fake quantization (perchannel, pergroup): [a16w4 fake quantization example](#ascend-950pr-950dt-products-a16w4-example-of-a-fake-quantization-scenario), [pergroup fake quantization example](#pergroup fake-quantization example), [s8s4-k-c fake quantization example](#ascend-950pr-950dt-products-s8s4-k-c-fake-quantization-example)
  - Dynamic Quantization (G-B, MX): [MX Quantization Example](#ascend-950pr-950dt-products-mx-quantization-scenario-example-mxfp8), [G-B Dynamic Quantization Example](#ascend-950pr-950dt-products-g-b-dynamic-quantization-scenario-example), [MXA4W4 Full Quantization Example](#MX-a4w4-full-quantification-example)
  - Fake Quantization (MX): [MX Fake Quantization Example](#MX fake-quantization example), [MX Fake Quantization MXA8W4 Single-Multiple Example](#MXa8w4 fake-quantized single and multi-single example)
  - Graph Mode (Various Scenarios): [Graph Mode Full Quantization Example](#full-quantization-example-in-graph-mode), [Graph Mode Full Quantization weightnz Example](#FullQuantWeightNzExample), [Graph Mode MX Fake Quantization Example](#ascend-950pr-950dt-products-mx-fake-quantization-scenario-example-x-is-torchfloat16-weight-is-torchfloat32-torch_npufloat4_e2m1fn_x2-antiquant_scale-uses-torchuint8-to-carry-torchfloat8_e8m0fnu-constraints-see-fake-quantization-mx-scenario-constraints), [Graph Mode G-B Dynamic Quantization Example](#ascend-950pr-950dt-products-g-b-dynamic-quantization-scenario-example-constraints-see-dynamic-quantization-g-b-mx-scenario-constraints), [Graph Mode MXA4W4 Full Quantization Example](#FigureModeMX-a4w4FullQuantizationExample)
  <!-- end id90 -->

- Single-operator call

  - Non-quantization scenario example: <a id="non-quantization-scenario-example"></a>

    ```python
    # Example of non-quantized grouped matrix multiplication. group_list divides x according to cumulative row counts, and each group is multiplied by the corresponding weight matrix.
    import torch
    import torch_npu
    M = 256
    K = 256
    N = 256
    g = 2
    x = torch.randint(-1, 1, (M, K), dtype=torch.float16).npu()
    weight = torch.randint(-1, 1, (g, K, N), dtype=torch.float16).npu().transpose(1,2)
    group_list = torch.Tensor([128, 256]).to(torch.int64).npu()
    split_item = 2
    npu_out = torch_npu.npu_grouped_matmul([x], [weight], group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.float16, group_list_type=0)
    ```

  <!-- npu="950" id91 -->
  - Ascend 950PR&950DT products: `torch_npu.hifloat8` input, K-T dynamic quantization scenarios<a id="ascend-950pr-950dt-products-torch_npuhifloat8-input-k-t-dynamic-quantization-scenarios"></a>

    ```python
    import torch
    import torch_npu

    M = 576
    K = 512
    N = 7168
    g = 4
    x = torch.randint(-1, 1, (M, K), dtype=torch.int8).npu()
    weight = torch.randint(-1, 1, (g, N, K), dtype=torch.int8).npu().transpose(1,2)
    x2_scale = torch.randint(-1, 1, (g, 1), dtype=torch.float32).npu()
    x1_scale = torch.randint(-1, 1, (M,), dtype=torch.float32).npu()

    group_list = torch.Tensor([8, 181, 415, 576]).to(torch.int64).npu()
    split_item = 2
    npu_out = torch_npu.npu_grouped_matmul([x], [weight], scale=[x2_scale], per_token_scale = [x1_scale], group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8, group_list_type=0)
    ```
  <!-- end id91 -->
  <!-- npu="950" id92 -->
  - Ascend 950PR&950DT products: MX Quantization Scenario Example-MXFP8<a id="ascend-950pr-950dt-products-mx-quantization-scenario-example-mxfp8"></a>

    ```python
    import math
    import torch
    import torch_npu
    M = 576
    K = 512
    N = 7168
    g = 4
    x = torch.randint(-1, 1, (M, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
    weight = torch.randint(-1, 1, (g, N, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu().transpose(1,2)
    x2_scale = torch.randint(-1, 1, (g, N, math.ceil(K/64), 2), dtype=torch.int8).npu().transpose(1,2)
    x1_scale = torch.randint(-1, 1, (M, math.ceil(K/64), 2), dtype=torch.int8).npu()

    group_list = torch.Tensor([8, 181, 415, 576]).to(torch.int64).npu()
    split_item = 2
    npu_out = torch_npu.npu_grouped_matmul([x], [weight], scale=[x2_scale], per_token_scale = [x1_scale], group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.bfloat16, scale_dtype=torch_npu.float8_e8m0fnu, per_token_scale_dtype=torch_npu.float8_e8m0fnu, group_list_type=0)
    ```
  <!-- end id92 -->
  <!-- npu="950" id93 -->
  - Ascend 950PR&950DT products: G-B Dynamic Quantization Scenario Example<a id="ascend-950pr-950dt-products-g-b-dynamic-quantization-scenario-example"></a>

    ```python
    # G-B
    import math
    import torch
    import torch_npu

    M = 576
    K = 512
    N = 7168
    g = 4
    x = torch.randint(-1, 1, (M, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
    weight = torch.randint(-1, 1, (g, N, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu().transpose(1,2)
    x2_scale = torch.randint(-1, 1, (g, math.ceil(N/128), math.ceil(K/128)), dtype=torch.float32).npu().transpose(1,2)
    x1_scale = torch.randint(-1, 1, (M, math.ceil(K/128)), dtype=torch.float32).npu()

    group_list = torch.Tensor([8, 181, 415, 576]).to(torch.int64).npu()
    split_item = 2
    npu_out = torch_npu.npu_grouped_matmul([x], [weight], scale=[x2_scale], per_token_scale = [x1_scale], group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.bfloat16, group_list_type=0)
    ```
  <!-- end id93 -->
  <!-- npu="950" id94 -->
  - Ascend 950PR&950DT products: Full quantization weightNZ scenario example (x/weight as `torch.int8`)<a id="full-quantized-weightnz-example"></a>

    ```python
    import torch
    import torch_npu
    M = 4
    K = 4
    N = 5
    g = 2
    x = torch.randint(-1, 1, (M, K), dtype=torch.int8).npu()
    weight1 = torch.randint(-1, 1, (g, K, N), dtype=torch.int8).npu()
    torch.npu.config.allow_internal_format = True
    weightnz = torch_npu.npu_format_cast(weight1, 29)
    scale = torch.randint(-1, 1, (g, N), dtype=torch.bfloat16).npu()
    group_list = torch.tensor([2, 4], dtype=torch.int64, device="npu")  # Cumulative end positions of two groups
    split_item = 3
    bias = torch.randint(-1, 1, (g, N), dtype=torch.int32).npu()

    npu_out = torch_npu.npu_grouped_matmul([x], [weightnz], scale=[scale], bias = [bias], group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.bfloat16, group_list_type=0)
    print(npu_out[0].shape, npu_out[0].dtype) #torch.Size([4, 5]) torch.bfloat16 
    ```
  <!-- end id94 -->
  <!-- npu="950" id95 -->
  - Ascend 950PR&950DT products: Example of non-quantization weightNZ scenario<a id="Non-quantization-weightNZ-example"></a>

    ```python
    import torch
    import torch_npu
    M = 1
    K = 256
    N = 256
    g = 1
    x = torch.randint(-1, 1, (M, K), dtype=torch.float16).npu()
    weight = torch.randint(-1, 1, (g, K, N), dtype=torch.float16).npu().transpose(1,2)

    group_list = torch.Tensor([1]).to(torch.int64).npu()
    split_item = 2
    weight_flag = 29
    weight = torch_npu.npu_format_cast(weight, weight_flag)
    npu_out = torch_npu.npu_grouped_matmul([x], [weight], group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.float16, group_list_type=0)
    ```
  <!-- end id95 -->
  <!-- npu="950" id96 -->
  - Ascend 950PR&950DT products: MX (A4W4) Full Quantification Scenario Example - MXFP4<a id="MX-a4w4-full-quantification-example"></a>

    ```python
    import math
    import torch
    import torch_npu
    M = 64
    N = 128
    K = 128
    g = 1
    #Use uint8 to replace two MXFP4s. Here, the inner axis of uint8 needs to be expanded 2 times to match the actual inner axis of MXFP4.
    x = torch.randint(1, 3, (M, int(K/2)), dtype=torch.uint8).npu()

    weight = torch.randint(1, 3, (g, K, int(N/2)), dtype=torch.uint8).npu()

    scale = torch.randint(-1, 1, (g, math.ceil(K/64),N,2), dtype=torch.int8).npu()
    per_token_scale = torch.randint(-1, 1, (M, math.ceil(K/64),2), dtype=torch.int8).npu()

    group_list = torch.tensor([M], dtype=torch.int64).npu()
    split_item = 2
    npu_out = torch_npu.npu_grouped_matmul([x], [weight], scale=[scale], per_token_scale = [per_token_scale], group_list=group_list,
    split_item=split_item, group_type=0, output_dtype=torch.bfloat16, x_dtype=torch_npu.float4_e2m1fn_x2, weight_dtype=torch_npu.float4_e2m1fn_x2,
    scale_dtype=torch_npu.float8_e8m0fnu, per_token_scale_dtype=torch_npu.float8_e8m0fnu, group_list_type=0)
    ```
  <!-- end id96 -->
  <!-- npu="950" id114 -->
  - Ascend 950PR & 950DT series: MX(A4W4) fully quantized K-axis grouping scenario example - MXFP4 (transpose view with `group_type`=2,TN,`x` physical layout \[K, M/2\], transpose view with `per_token_scale` physical layout \[K//64 + g, M, 2\])

    ```python
    import torch
    import torch_npu
    M = 128
    N = 256
    K = 160            # The sum of the lengths of K in each group, here the two groups are 64 and 96 respectively
    g = 2
    S = K // 64 + g    # Number of rows along the K axis for scale/per_token_scale
    # Use uint8 to carry MXFP4 (1 byte carries 2 float4), physical layout [K, M/2], transposed view is [M/2, K]
    x = torch.randint(1, 3, (K, M // 2), dtype=torch.uint8).npu().view(torch.float4_e2m1fn_x2).t()
    weight = torch.randint(1, 3, (K, N // 2), dtype=torch.uint8).npu().view(torch.float4_e2m1fn_x2)
    scale = torch.randint(124, 130, (S, N, 2), dtype=torch.uint8).npu().view(torch.float8_e8m0fnu)
    # per_token_scale physical layout [S, M, 2], transposed view is [M, S, 2]
    per_token_scale = torch.randint(124, 130, (S, M, 2), dtype=torch.uint8).npu().view(torch.float8_e8m0fnu).transpose(0, 1)

    group_list = torch.Tensor([64, 160]).to(torch.int64).npu()
    split_item = 3
    npu_out = torch_npu.npu_grouped_matmul([x], [weight], scale=[scale], per_token_scale = [per_token_scale], group_list=group_list,
    split_item=split_item, group_type=2, output_dtype=torch.bfloat16, x_dtype=torch_npu.float4_e2m1fn_x2, weight_dtype=torch_npu.float4_e2m1fn_x2,
    scale_dtype=torch_npu.float8_e8m0fnu, per_token_scale_dtype=torch_npu.float8_e8m0fnu, group_list_type=0)
    ```
  <!-- end id114 -->
  <!-- npu="950" id97 -->
  - Ascend 950PR&950DT products: (A16W4) Example of a fake quantization scenario<a id="ascend-950pr-950dt-products-a16w4-example-of-a-fake-quantization-scenario"></a>

    ```python
    import numpy as np
    import torch
    import torch.nn as nn
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)

    def call_pta(x, weight, bias, antiquant_scale, antiquant_offset, group_type, split_item, group_list, group_list_type):
            for i in range(len(weight)):
                weight[i] = weight[i].transpose(-2, -1)
            return torch_npu.npu_grouped_matmul(x, weight, bias=bias, antiquant_scale=antiquant_scale,
                                                antiquant_offset=antiquant_offset, group_list=group_list,
                                                split_item=split_item, group_type=group_type, output_dtype=torch.float16,
                                                group_list_type=group_list_type)

    def main():
        g, m, k, n = 2, 5, 64, 128
        x1 = torch.ones(m, k, dtype=torch.float16)
        x = [x1.npu()]
        weight1 = torch.ones(g, n, k, dtype=torch.int32)
        weight_packed = torch_npu.npu_convert_weight_to_int4pack(weight1.npu())
        weight = [weight_packed.npu()]
        bias1 = torch.ones(g, n, dtype=torch.float16)
        bias = [bias1.npu()]
        antiquant_scale1 = torch.ones(g, n, dtype=torch.float16)
        print(f"antiquant_scale1 shape {antiquant_scale1.shape}")
        antiquant_scale = [antiquant_scale1.npu()]
        antiquant_offset1 = torch.zeros(g, n, dtype=torch.float16)
        antiquant_offset = [antiquant_offset1.npu()]
        group_list = torch.Tensor([2, 3]).to(torch.int64).npu()
        group_list_type = 1
        split_item = 3
        group_type = 0
        custom_output = call_pta(x, weight, bias, antiquant_scale, antiquant_offset, group_type, split_item, group_list,
                              group_list_type)

    if __name__ == '__main__':
        main()
    ```
  <!-- end id97 -->
  <!-- npu="950" id98 -->
  - Ascend 950PR&950DT products MX fake-quantization scenario example (x is `torch.float8_e4m3fn`, weights are stored in `torch.uint8` carrying `torch_npu.float4_e2m1fn_x2` (one `torch.uint8` carries two float4_e2m1), antiquant_scale and per_token_scale are stored in `torch.uint8` carrying `torch.float8_e8m0fnu`) <a id="MX fake-quantization example"></a>

    ```python
    import torch
    import torch_npu

    MX_GROUP_SIZE = 32

    class NetPTA(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x, weight, per_token_scale, antiquant_scale, bias, group_list, group_list_type,
                    output_dtype=torch.bfloat16):
            weight = weight.transpose(-2, -1)
            antiquant_scale = antiquant_scale.transpose(-3, -2)
            bias = [bias] if bias is not None else None
            output = torch_npu.npu_grouped_matmul([x], [weight], bias=bias, group_list=group_list, group_type=0,
                                                  group_list_type=group_list_type, per_token_scale=[per_token_scale],
                                                  antiquant_scale=[antiquant_scale], split_item=2,
                                                  output_dtype=output_dtype, per_token_scale_dtype=torch_npu.float8_e8m0fnu, weight_dtype=torch_npu.float4_e2m1fn_x2)
            return output

    def main():
        g, m, k, n = 4, 16, 512, 128
        output_dtype = torch.bfloat16
        x = torch.ones((m, k)).to(torch.float8_e4m3fn).npu()
        weight = torch.randint(0, 256, (g, n, k//2), dtype=torch.uint8).npu()
        weight = torch_npu.npu_format_cast(weight, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2)
        per_token_scale = torch.randint(124, 130, (m, k // MX_GROUP_SIZE // 2 , 2)).to(torch.uint8).npu()
        antiquant_scale = torch.randint(124, 130, (g, n, k // MX_GROUP_SIZE // 2, 2), dtype=torch.uint8).npu()
        bias = torch.randint(-5, 5, (g, n)).to(output_dtype).npu()
        group_list = torch.Tensor([2, 4, 6, 16]).to(torch.int64).npu()
        group_list_type = 0
        model = NetPTA().npu()
        out = model(x, weight, per_token_scale, antiquant_scale, bias, group_list, group_list_type, output_dtype)
        print("output")
        print(out[0].cpu())

    if __name__ == '__main__':
        main()
    ```
  <!-- end id98 -->
  <!-- npu="950" id99 -->
  - Ascend 950PR&950DT products: Example of per-group fake-quantization scenario (x is `torch.float16` / `torch.bfloat16`, weights use `torch.int32` to carry `torch_npu.int4`, that is, one `torch.int32` carries 8 `torch_npu.int4`)<a id="pergroup fake-quantization example"></a>

    ```python
    import torch
    import torch_npu

    E, M, N, K, group_size = 2, 32, 128, 256, 32
    group_list = [M // E] * E
    xdtype = torch.bfloat16
    is_multi = True
    transpose_weight = True

    if __name__ == "__main__":
        assert not (is_multi and not transpose_weight), "multi/multi/multi and non-transpose is not supported"

        x = [torch.rand((group_list[i], K), dtype=xdtype, device="npu") for i in range(E)] if is_multi else \
            [torch.rand((M, K), dtype=xdtype, device="npu")]
        weight = [torch_npu.npu_convert_weight_to_int4pack(torch.randint(-8, 7, (N, K) if transpose_weight else (K, N), dtype=torch.int32, device="npu"))
                    for _ in range(E)] if is_multi else \
                  [torch_npu.npu_convert_weight_to_int4pack(torch.randint(-8, 7, (E, N, K) if transpose_weight else (E, K, N), dtype=torch.int32, device="npu"))]
        weight = [w.transpose(-1, -2) if transpose_weight else w for w in weight]
        bias = [torch.rand((N, ), dtype=xdtype if xdtype == torch.float16 else torch.float32, device="npu") for _ in range(E)] if is_multi else \
                [torch.rand((E, N), dtype=xdtype if xdtype == torch.float16 else torch.float32, device="npu")]
        antiquantScale = [torch.rand((K // group_size, N), dtype=xdtype, device="npu") for _ in range(E)] if is_multi else \
                [torch.rand((E, K // group_size, N), dtype=xdtype, device="npu")]
        antiquantOffset = [torch.rand((K // group_size, N), dtype=xdtype, device="npu") for _ in range(E)] if is_multi else \
                [torch.rand((E, K // group_size, N), dtype=xdtype, device="npu")]

        out = torch_npu.npu_grouped_matmul(x, weight, bias=bias,
                                            antiquant_scale=antiquantScale, antiquant_offset=antiquantOffset,
                                            group_list=None if is_multi else torch.Tensor(group_list).to(torch.int64).npu(),
                                            split_item=0 if is_multi else 2,
                                            group_type=-1 if is_multi else 0,
                                            group_list_type=1)
        print([o.shape for o in out])
    ```

  <!-- end id99 -->
  <!-- npu="950" id100 -->
  - Ascend 950PR&950DT products: S8S4 K-C Fake-Quantization Example<a id="ascend-950pr-950dt-products-s8s4-k-c-fake-quantization-example"></a>

    ```python
    import os
    import numpy as np
    import torch
    import torch_npu

    def encode_a8w4_scale(scale_fp32: torch.Tensor) -> torch.Tensor:
        """Encode FP32 scales as the UINT64 carrier required by A8W4."""
        scale_np = scale_fp32.cpu().contiguous().numpy().astype(np.float32)
        scale_bits = scale_np.view(np.uint32)
        scale_bits &= np.uint32(0xFFFFE000)
        encoded = scale_bits.astype(np.uint64)
        encoded |= np.uint64(1 << 46)
        return torch.from_numpy(encoded.copy())

    def main() -> None:
        device_id = int(os.getenv("ASCEND_DEVICE_ID", "0"))
        torch.npu.set_device(device_id)

        m, n, k, expert_num = 64, 128, 256, 1

        x = torch.randint(-128, 128, (m, k), dtype=torch.int8).npu()

        # INT32 carries logical INT4 values in [-8, 7] before NPU packing.
        weight_i32 = torch.randint(
            -8, 8, (expert_num, k, n), dtype=torch.int32
        ).npu()
        weight_i4 = torch_npu.npu_convert_weight_to_int4pack(weight_i32)

        # A non-empty offset selects Per-channel mode. Both tensors are [E, 1, N].
        scale_fp32 = torch.rand(expert_num, 1, n) * 0.01 + 0.001
        scale = encode_a8w4_scale(scale_fp32).npu()
        offset = torch.zeros((expert_num, 1, n), dtype=torch.float32).npu()
        per_token_scale = (torch.rand(m, dtype=torch.float32) * 0.01 + 0.001).npu()
        bias = torch.zeros((expert_num, n), dtype=torch.float32).npu()
        group_list = torch.tensor([m], dtype=torch.int64).npu()

        output = torch_npu.npu_grouped_matmul(
            [x],
            [weight_i4],
            bias=[bias],
            scale=[scale],
            offset=[offset],
            antiquant_scale=None,
            antiquant_offset=None,
            per_token_scale=[per_token_scale],
            group_list=group_list,
            split_item=2,
            group_type=0,
            group_list_type=1,
            act_type=0,
            tuning_config=[0],
            # Asymmetric S8S4 K-C (offset is non-empty) requires FP16 output.
            output_dtype=torch.float16,
        )[0]

        torch.npu.synchronize()
    ```
  <!-- end id100 -->
  <!-- npu="950" id101 -->
  - Ascend 950PR&950DT products: Full quantization `torch_npu.int4`, per-channel example<a id="full-quantization-int4-per-channel-example"></a>

    ```python
    import numpy as np
    import torch
    import torch_npu

    def main():
        m, k, n, e = 2048, 1024, 1024, 16
        out_dtype = torch.bfloat16
        npu = "npu"
        print(f"[run] perchannel  shape M={m} K={k} N={n} E={e}  out={out_dtype}")

        x_int = torch.full((m, k), 1, dtype=torch.int8)
        w_int = torch.full((e, k, n), 1, dtype=torch.int8)
        scale_ref = torch.full((e, 1, n), 0.1, dtype=torch.float32).to(torch.bfloat16).to(torch.float32)
        pt_scale = torch.full((m,), 1.0, dtype=torch.float32)
        group_list = torch.arange(1, e + 1) * (m // e)

        # ---- NPU side: int4 quantization packing (ND, non-transposed) ----
        x_quant = torch_npu.npu_quantize(
            x_int.to(torch.float32).to(npu),
            torch.tensor([1.], device=npu), None, torch.quint4x2, -1, False)
        weight_quant = torch_npu.npu_quantize(
            w_int.to(torch.float32).to(npu),
            torch.tensor([1.], device=npu), None, torch.quint4x2, -1, False)

        # ---- scale packing: the bits of (E,1,N) fp32 are placed into the lower 32 bits of int64, with the upper 32 bits = 0 ----
        scale_arr = scale_ref.cpu().numpy().astype(np.float32)
        scale_arr.dtype = np.uint32                               # bit reinterpretation, values unchanged
        packed = np.zeros((e, 1, n * 2), dtype=np.uint32)
        packed[..., ::2] = scale_arr
        packed.dtype = np.int64
        scale_i64 = torch.from_numpy(packed).to(npu)

        y = torch_npu.npu_grouped_matmul(
            [x_quant], [weight_quant],
            bias=None,
            scale=[scale_i64],
            offset=None,
            antiquant_scale=None,
            antiquant_offset=None,
            per_token_scale=[pt_scale.to(npu)],
            group_list=group_list.to(npu),
            split_item=3,
            group_type=0,
            group_list_type=0,
            act_type=0,
            output_dtype=out_dtype,
        )[0]
        torch_npu.npu.synchronize()

    if __name__ == "__main__":
        main()
    ```
  <!-- end id101 -->
  <!-- npu="950" id102 -->
  - Ascend 950PR&950DT products: Full quantization `torch.int8`, dynamic K-C quantization supports activation example <a id="full-quant-int8-dynamic-k-c-example"></a>

    ```python
    # Perform INT8 grouped matrix multiplication by group_list; scale and pertoken provide the weight-side and input-side quantization scales, respectively.
    # act_type selects the activation method after matrix multiplication. The example prints the result shape.
    import torch
    import torch_npu
    x = torch.randint(-1, 1, (4, 4), dtype=torch.int8).npu()
    weight1 = torch.randint(-1, 1, (2, 4, 5), dtype=torch.int8).npu()
    scale = torch.randint(-1, 1, (2, 5), dtype=torch.float32).npu()
    pertoken = torch.randint(-1, 1, (4,), dtype=torch.float32).npu()
    group_list = torch.tensor([2, 4], dtype=torch.int64, device="npu")  # Cumulative end positions of two groups
    split_item = 3
    bias = torch.randint(-1, 1, (2, 5), dtype=torch.int32).npu()
    npu_out = torch_npu.npu_grouped_matmul([x], [weight1], scale=[scale], bias = [bias],    per_token_scale = [pertoken],group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.bfloat16, group_list_type=0, act_type=1)
    print("npu_out[0].shape: ", npu_out[0].shape)
    ```
  <!-- end id102 -->
  <!-- npu="950" id103 -->
  - Ascend 950PR&950DT products: Fake-quantized MXA8W4, single and multi-single scenarios<a id="MXa8w4 fake-quantized single and multi-single example"></a>

    ```python
    import torch
    import torch_npu
    MX_GROUP_SIZE = 32

    def test():
        # 1. Basic parameters
        g, m, k, n = 4, 16, 512, 128
        output_dtype = torch.bfloat16
        # 2. Generate Input x: (m, k)
        x_list = [torch.ones((m, k)).to(torch.float8_e4m3fn).npu()]
        # 3. Generate group_list
        m_per_group = m // g
        group_list = torch.tensor([m_per_group] * g, dtype=torch.int64).npu()
        group_list_type = 1  # the values in group_list indicate the size of each group on the grouping axis.
        # 4. Generate parameters
        weight_list = []
        antiquant_scale_list = []
        bias_list = []
        for i in range(g):
            # shape of a single group of weights: (n, k)
            w = torch.randint(0, 256, (n, k//2), dtype=torch.uint8).npu()
            w_cast = torch_npu.npu_format_cast(w, 29,
                                                customize_dtype=torch.float8_e4m3fn,
                                                input_dtype=torch_npu.float4_e2m1fn_x2).t()
            weight_list.append(w_cast)
            # Assume that scale is also grouped or global. Generate the list here.
            s_k = k // MX_GROUP_SIZE // 2
            s = torch.randint(124, 130, (n, s_k, 2), dtype=torch.uint8).npu().permute(1, 0, 2)
            antiquant_scale_list.append(s)
            # Bias list (g values of (n))
            b = torch.randint(-5, 5, (n,), dtype=output_dtype).npu()
            bias_list.append(b)
        # 5. Prepare per_token_scale
        per_token_scale_list = [torch.randint(124, 130, (m, k // MX_GROUP_SIZE // 2, 2), dtype=torch.uint8).npu()]
        # 6. Execute
        out_list = torch_npu.npu_grouped_matmul(
            x_list,
            weight_list,
            bias=bias_list,
            group_list=group_list,
            group_type=0,
            group_list_type=group_list_type,
            per_token_scale=per_token_scale_list,
            antiquant_scale=antiquant_scale_list,
            split_item=2,
            output_dtype=output_dtype,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            weight_dtype=torch_npu.float4_e2m1fn_x2
        )
    if __name__ == '__main__':
        test()
    ```
  <!-- end id103 -->

- Graph mode call

  - Examples of non-quantization scenarios: (Constraints see [Non-Quantization Scenario Constraints](#non-quantization-scenario-constraints)) <a id="examples-of-non-quantization-scenarios-constraints-see-non-quantization-scenario-constraints"></a>

    ```python
    import torch
    import torch.nn as nn
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig

    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)

    M = 256
    N = 256
    K = 256
    g = 2
    class GMMModel(nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, weight, group_list, split_item):
            return torch_npu.npu_grouped_matmul(x, weight, group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.float16, group_list_type=0)

    def main():
        x1 = torch.ones(M, K, dtype=torch.float16)
        x = [x1.npu()]
        weight1 = torch.ones(g, K, N, dtype=torch.float16)
        weight = [weight1.npu()]
        group_list = torch.Tensor([128, 256]).to(torch.int64).npu()
        split_item = 3
        model = GMMModel().npu()
        model = torch.compile(model, backend=npu_backend, dynamic=False)
        custom_output = model(x, weight, group_list, split_item)
        print(custom_output[0].cpu())

    if __name__ == '__main__':
        main()
    ```

  <!-- npu="950" id104 -->
  - Ascend 950PR&950DT products: Full quantization scenario examples (constraints see [Dynamic Quantization (K-T, K-C, T-T, T-C) Scenario Constraints](#dynamic-quantization-k-t-k-c-t-t-t-c-scenario-constraints))<a id="full-quantization-example-in-graph-mode"></a>

      ```python
      import torch
      import torch.nn as nn
      import torch_npu
      import torchair as tng
      from torchair.configs.compiler_config import CompilerConfig
      import os

      config = CompilerConfig()
      npu_backend = tng.get_npu_backend(compiler_config=config)
      #os.environ["ENABLE_ACLNN"] = "true"
      M = 4
      N = 5
      K = 4
      g = 2
      class GMMModel(nn.Module):
          def __init__(self):
              super().__init__()
          def forward(self, x, weight, scale, group_list, split_item):
              return torch_npu.npu_grouped_matmul(x, weight, scale=scale, group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.bfloat16, group_list_type=0)

      def main():
          x1 = torch.ones(M, K, dtype=torch.int8)
          x = [x1.npu()]
          weight1 = torch.ones(g, K, N, dtype=torch.int8)
          weight = [weight1.npu()]
          scale1 = torch.ones(g, N, dtype=torch.bfloat16).npu()
          scale = [scale1]
          group_list = torch.tensor([2, 4], dtype=torch.int64, device="npu")  # Cumulative end positions of two groups
          split_item = 3

          model = GMMModel().npu()
          model = torch.compile(model, backend=npu_backend, dynamic=False)
          custom_output = model(x, weight, scale, group_list, split_item)
          print(custom_output[0].cpu())

      if __name__ == '__main__':
          main()
      ```
  <!-- end id104 -->
  <!-- npu="950" id105 -->
  - Ascend 950PR&950DT products: Full quantization weightNz scenario example (x/weight as `torch.int8`) (constraints see [Static Quantization (T-T, T-C) Scenario Constraints](#constraints-for-static-quantization-t-t-t-c-scenarios))<a id="FullQuantWeightNzExample"></a>

      ```python
      import torch
      import torch.nn as nn
      import torch_npu
      import torchair as tng
      from torchair.configs.compiler_config import CompilerConfig
      import os
      config = CompilerConfig()
      npu_backend = tng.get_npu_backend(compiler_config=config)
      #os.environ["ENABLE_ACLNN"] = "true"
      M = 4
      N = 5
      K = 4
      g = 2

      class GMMModel(nn.Module):
          def __init__(self):
              super().__init__()
          def forward(self, x, weight, scale, group_list, split_item):
              return torch_npu.npu_grouped_matmul(x, [weight.transpose(1,2)], scale=scale, group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.bfloat16, group_list_type=0)
      def main():
          x1 = torch.ones(M, K, dtype=torch.int8)
          x = [x1.npu()]

          weight3 = torch.ones(g, K, N, dtype=torch.int8).npu().transpose(1,2)
          torch.npu.config.allow_internal_format = True
          weight = torch_npu.npu_format_cast(weight3, 29) # convert weight to the nz format

          scale1 = torch.ones(g, N, dtype=torch.bfloat16).npu()
          scale = [scale1]
          group_list = torch.tensor([2, 4], dtype=torch.int64, device="npu")  # Cumulative end positions of two groups
          split_item = 3
          model = GMMModel().npu()
          model = torch.compile(model, backend=npu_backend, dynamic=False)
          custom_output = model(x, weight, scale, group_list, split_item)
          print(custom_output[0].cpu()) 

      if __name__ == '__main__':
          main()
      ```
  <!-- end id105 -->
  <!-- npu="950" id106 -->
  - Ascend 950PR&950DT products: MX fake quantization scenario example (x is `torch.float16`, weight is `torch.float32` (`torch_npu.float4_e2m1fn_x2`), antiquant_scale uses `torch.uint8` to carry `torch.float8_e8m0fnu`) (constraints see [Fake Quantization (MX) Scenario Constraints](#fake-quantization-mx-scenario-constraints))<a id="ascend-950pr-950dt-products-mx-fake-quantization-scenario-example-x-is-torchfloat16-weight-is-torchfloat32-torch_npufloat4_e2m1fn_x2-antiquant_scale-uses-torchuint8-to-carry-torchfloat8_e8m0fnu-constraints-see-fake-quantization-mx-scenario-constraints"></a>

      Before running, install `ml_dtypes` which provides `float4_e2m1fn`, for example `python -m pip install "ml_dtypes>=0.5.0"`.

      ```python
      import numpy as np
      from ml_dtypes import float4_e2m1fn
      import torch
      import torch.nn as nn
      import torch_npu
      import torchair as tng
      from torchair.configs.compiler_config import CompilerConfig

      config = CompilerConfig()
      npu_backend = tng.get_npu_backend(compiler_config=config)
      m = 1
      k = 64
      n = 64
      g = 2
      E2M1_MIN, E2M1_MAX = -6, 6
      antiquant_group_size = 32
      trans_weight = False

      class GMMModel(nn.Module):
          def __init__(self):
              super().__init__()
          def forward(self, x, weight, antiquant_scale, group_list, split_item):
              return torch_npu.npu_grouped_matmul(x, weight, antiquant_scale=antiquant_scale,
                                                  group_list=group_list,
                                                  split_item=split_item,
                                                  group_type=0, output_dtype=torch.float16, group_list_type=1)

      def main():
          x1 = torch.ones(m, k, dtype=torch.float16)
          x = [x1.npu()]
          weight1 = (E2M1_MIN + (E2M1_MAX - E2M1_MIN) * np.random.random(g * k * n).reshape((g, k, n))).astype(float4_e2m1fn)
          weight1 = torch.from_numpy(weight1.astype(np.float32))
          npu_weight = torch_npu.npu_format_cast(weight1.npu(), 29, customize_dtype=torch.float16)
          weight_packed = torch_npu.npu_convert_weight_to_int4pack(npu_weight)
          weight = [weight_packed.npu()]
          antiquant_scale1 = torch.randint(127, 128, (g, k // antiquant_group_size, n), dtype=torch.uint8)
          print(antiquant_scale1)
          antiquant_scale = [antiquant_scale1.npu()]
          group_list = torch.Tensor([0, 1]).to(torch.int64).npu()
          split_item = 3

          model = GMMModel().npu()
          model = torch.compile(model, backend=npu_backend, dynamic=True)
          custom_output = model(x, weight, antiquant_scale, group_list, split_item)
          print(custom_output[0].cpu())

      if __name__ == '__main__':
          main()
      ```
  <!-- end id106 -->
  <!-- npu="950" id107 -->
  - Ascend 950PR&950DT products: G-B Dynamic Quantization Scenario Example (Constraints see [Dynamic Quantization (G-B, MX) Scenario Constraints](#dynamic-quantization-g-b-mx-scenario-constraints))<a id="ascend-950pr-950dt-products-g-b-dynamic-quantization-scenario-example-constraints-see-dynamic-quantization-g-b-mx-scenario-constraints"></a>

      ```python
      import math
      import torch
      import torch.nn as nn
      import torch_npu
      import torchair as tng
      from torchair.configs.compiler_config import CompilerConfig
      import os

      config = CompilerConfig()
      npu_backend = tng.get_npu_backend(compiler_config=config)
      #os.environ["ENABLE_ACLNN"] = "true"
      M = 576
      N = 7168
      K = 512
      g = 4

      class GMMModel(nn.Module):
          def __init__(self):
              super().__init__()
          def forward(self, x, weight1, scale1, group_list, split_item, pertoken):
              weight1 = weight1.transpose(1,2)
              scale1 = scale1.transpose(1,2)
              scale = [scale1]
              weight = [weight1]
              return torch_npu.npu_grouped_matmul(x, weight, scale=scale, group_list=group_list, split_item=split_item, group_type=0, output_dtype=torch.bfloat16, group_list_type=0, per_token_scale=pertoken)

      def main():
          x1 = torch.ones(M, K, dtype=torch.int8).to(torch.float8_e4m3fn)
          x = [x1.npu()]
          weight1 = torch.ones(g, N, K, dtype=torch.int8).to(torch.float8_e4m3fn).npu()
          scale1 = torch.randint(-1, 1, (g, math.ceil(N/128), math.ceil(K/128)), dtype=torch.float32).npu()
          pertoken1 = torch.randint(-1, 1, (M, math.ceil(K/128)), dtype=torch.float32).npu()
          pertoken = [pertoken1]
          group_list = torch.Tensor([8, 181, 415, 576]).to(torch.int64).npu()
          split_item = 3

          model = GMMModel().npu()
          model = torch.compile(model, backend=npu_backend, dynamic=False)
          custom_output = model(x, weight1, scale1, group_list, split_item, pertoken)
          print(custom_output[0].cpu())

      if __name__ == '__main__':
          main()
      ```
  <!-- end id107 -->
  <!-- npu="950" id108 -->
  - Ascend 950PR&950DT products: MXA4W4 Full Quantization Scenario Example (Constraints see [Dynamic Quantization (G-B, MX) Scenario Constraints](#dynamic-quantization-g-b-mx-scenario-constraints))<a id="FigureModeMX-a4w4FullQuantizationExample"></a>

      ```python
      import math
      import torch
      import torch.nn as nn
      import torch_npu
      import torchair as tng
      from torchair.configs.compiler_config import CompilerConfig
      import os

      config = CompilerConfig()
      npu_backend = tng.get_npu_backend(compiler_config=config)
      #os.environ["ENABLE_ACLNN"] = "true"

      class GMMModel(nn.Module):
          def __init__(self):
              super().__init__()
          def forward(self, x, weight, scale, per_token_scale, group_list, split_item):
              return torch_npu.npu_grouped_matmul([x], [weight], scale=[scale], per_token_scale = [per_token_scale], group_list=group_list,
        split_item=split_item, group_type=0, output_dtype=torch.bfloat16, x_dtype=torch_npu.float4_e2m1fn_x2, weight_dtype=torch_npu.float4_e2m1fn_x2,
        scale_dtype=torch_npu.float8_e8m0fnu, per_token_scale_dtype=torch_npu.float8_e8m0fnu, group_list_type=0)

      def main():
          M = 64
          N = 128
          K = 128
          g = 1
          x = torch.randint(1, 3, (M, int(K/2)), dtype=torch.uint8).npu()
          weight = torch.randint(1, 3, (g, K, int(N/2)), dtype=torch.uint8).npu()
          scale = torch.randint(-1, 1, (g, math.ceil(K/64),N,2), dtype=torch.int8).npu()
          per_token_scale = torch.randint(-1, 1, (M,math.ceil(K/64),2), dtype=torch.int8).npu()
          group_list = torch.tensor([M], dtype=torch.int64).npu()
          split_item = 2
          model = GMMModel().npu()
          model = torch.compile(model, backend=npu_backend, dynamic=False)
          custom_output = model(x, weight, scale, per_token_scale, group_list, split_item)

      if __name__ == '__main__':
          main()
      ```
  <!-- end id108 -->
