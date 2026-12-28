# torch\_npu.npu\_grouped\_matmul\_finalize\_routing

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

A fused operator that combines GroupedMatMul and MoeFinalizeRouting. GroupedMatMul performs separate computations for each expert, while MoeFinalizeRouting maps the GroupedMatMul results back to the original token positions and aggregates them based on the routing relationships. The two operations are performed in sequence to form a complete MoE output path.

- **MoE**: Mixture-of-Experts. Each token is assigned to one or more experts for computation based on the routing results.
- MoEFinalizeRouting: The MoE routing finalization process, which fills the computation results of each expert back into the original token order according to the routing index, and aggregates multiple expert results for the same token to obtain the final output.

## Prototype

```python
torch_npu.npu_grouped_matmul_finalize_routing(x, w, group_list, *, scale=None, bias=None, offset=None, pertoken_scale=None, shared_input=None, logit=None, row_index=None, dtype=None, shared_input_weight=1.0, shared_input_offset=0, output_bs=0, group_list_type=1, x_dtype=None, w_dtype=None, scale_dtype=None, pertoken_scale_dtype=None)
```

## Parameters

- **`x`** (`Tensor`): **Required**. Left matrix for matrix computation. Non-contiguous tensors are not supported. The data type can be `torch.int8`. The data layout can be ND. The shape of this parameter is `(m, k)`. The value range of `m` is [1, 16 \* 1024 \* 8].

  <!-- npu="A3,910b" id4 -->
  - Atlas A2 products and Atlas A3 products: The data type can be `torch.int8`.
  <!-- end id4 -->
  <!-- npu="950" id5 -->
  - Ascend 950PR&950DT products:
    - In MX quantization scenarios, the data type can be `torch.float8_e5m2`, `torch.float8_e4m3fn`, or `torch_npu.float4_e2m1fn_x2`. For the float4 series, the optional parameter `x_dtype` needs to be set to the corresponding type. In this case, the `dtype` of `x` itself will no longer take effect, but `x` must still have an 8-bit data type to ensure the shape is correct. Additionally, the inner axis `k` of float4 must be even to ensure that 8 bits can be converted into 2 float4 values.
    - In pertoken quantization scenarios, the data type can be `torch.int8`, `torch.float8_e4m3fn`, or `torch_npu.hifloat8`.
    - `x` supports m of 0. Other empty tensor scenarios are not supported.
  <!-- end id5 -->

- **`w`** (`Tensor`): **Required**. Right matrix for matrix computation. Non-contiguous tensors are not supported. The data type can be `torch.int8` or `torch_npu.int4`.

  <!-- npu="A3,910b" id6 -->
  - Atlas A2 products, Atlas A3 products: The data type can be `torch.int8` or `torch_npu.int4`.
    - In A8W8 quantization scenarios, the data layout can be `FRACTAL_NZ`, and the shape of this parameter is `(e, n1, k1, k0, n0)`, where `k0` is fixed at `16` and `n0` is fixed at `32`. The `k` dimension in the shape of `x` and the `k1` dimension in the shape of `w` must satisfy the equation: $\mathrm{ceilDiv}(k, 16) = k1$. The value of `e` must be in the range [1, 256]. The value of `k` must be a multiple of `16`. The value of `n` must be a multiple of `32` and greater than or equal to `256`.
    - In A8W4 quantization scenarios, the data layout can be ND, and the shape of this parameter is `(e, k, n)`, where `k` is fixed at `2048` and `n` is fixed at `7168`.
  <!-- end id6 -->
  <!-- npu="950" id7 -->
  - Ascend 950PR&950DT products:
    - In the mx quantization scenario, the data type can be `torch.float8_e5m2`, `torch.float8_e4m3fn`, or `torch_npu.float4_e2m1fn_x2`. For the float4 series, the optional parameter `w_dtype` must be set as the corresponding type. At this point, the `dtype` of `w` itself is no longer active, but the `dtype` of `w` itself must still be guaranteed to be an 8-bit data type to ensure the correct shape; In the float4 scenario, the `K` of the input `x` must be an even number greater than 2, and when `w` is not transposed, the inner axis `N` must be even, to ensure that 8 bits can be converted into two float4s. The dimension is \(e, k, n\).
    - In pertoken quantization scenarios, the data type can be `torch.int8`, `torch.float8_e4m3fn`, or `torch_npu.hifloat8`. The data layout can be `ND` and `FRACTAL_NZ`, and the `torch_npu.npu_format_cast` API can be used to convert ND to the `FRACTAL_NZ` data layout.
    - `w` supports n of 0. Other empty tensor scenarios are not supported.
  <!-- end id7 -->

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`group_list`** (`Tensor`): **Required**. Group sizes for `GroupedMatMul`. Non-contiguous tensors are supported. The data type can be `torch.int64`. The data layout can be ND. The shape of this parameter is `(e,)`, where `e` is identical to that of `w`. The sum of all elements in `group_list` must be less than or equal to `m`. The length of `group_list` must not exceed 1024.
- **`scale`** (`Tensor`): **Optional**. The matrix computation dequantization parameter, corresponding to the `w` matrix. The data layout can be $ND$.

  <!-- npu="A3,910b" id8 -->
  - Atlas A2 products, Atlas A3 products: In A8W8 scenarios, per-channel quantization is supported. Non-contiguous tensors are not supported. The data type can be `torch.float32`, and the dimensions are `(e, n)`, where n = n1*n0. In A8W4 quantization scenarios, the data type can be `torch.int64`, and the dimensions are `(e, 1, n)`.
  <!-- end id8 -->
  <!-- npu="950" id9 -->
  - Ascend 950PR&950DT products:
    - In mx quantization scenarios, the data type can be `torch.float8_e8m0fnu`. When using this format, set `scale_dtype` to `torch_npu.float8_e8m0fnu`. At this point, the `dtype` of `scale` itself no longer takes effect, but you still need to ensure that the `scale` `dtype` is an 8-bit data type to ensure the shape is correct. The non-transpose dimension for `weight` is \(e, k/64, n, 2\), and the transpose dimension for `weight` is \(e, n, k/64, 2\).
    - In pertoken quantization scenarios, the data type can be `torch.float32` or `torch.bfloat16`. The dimensions are `(e, 1, n)`, where `e` and `n` are the same as the `e` and `n` of `w`.
  <!-- end id9 -->

- **`bias`** (`Tensor`): **Optional**. Bias parameter for matrix computation. Non-contiguous tensors are not supported. The data type can be `torch.float32`. The data layout can be ND. The shape of this parameter is `(e, n)`. This parameter is supported only in A8W4 quantization scenarios.

  <!-- npu="A3,910b" id10 -->
  - Atlas A2 products, Atlas A3 products: Only the A8W4 scenario is supported, and the data type can be `torch.float32`.
  <!-- end id10 -->
  <!-- npu="950" id11 -->
  - Ascend 950PR&950DT products: The mx quantization and pertoken quantization scenarios are supported, and the data type can be `torch.bfloat16`.
  <!-- end id11 -->

- **`offset`** (`Tensor`): **Optional**. The offset of the matrix computation quantization parameter, supports non-contiguous tensors. The shape is $(e, 1, n)$. $e$ is the number of groups of `w`, and $n$ is the number of output columns per group. The data type can be `torch.float32`, and the data layout can be $ND$.

  <!-- npu="A3,910b" id12 -->
  - Atlas A2 products, Atlas A3 products: Only the A8W4 quantization scenario is supported.
  <!-- end id12 -->
  <!-- npu="950" id13 -->
  - Ascend 950PR&950DT products: This parameter is not supported currently. Use the default value.
  <!-- end id13 -->

- **`pertoken_scale`** (`Tensor`): **Optional**. Dequantization parameter for the `x` matrix under per-token quantization. Non-contiguous tensors are not supported. The shape of this parameter is `(m,)`, where `m` is identical to that of `x`. The data type can be `torch.float32`. The data layout can be ND.

  <!-- npu="A3,910b" id14 -->
  - Atlas A2 products, Atlas A3 products: The data type can be `torch.float32`. The dimensions are `(m,)`.
  <!-- end id14 -->
  <!-- npu="950" id15 -->
  - Ascend 950PR&950DT products:
    - In mx quantization scenarios, **mandatory parameter**, the data type can be `torch.float8_e8m0fnu`. When using this format, set `pertoken_scale_dtype` to `torch_npu.float8_e8m0fnu`. At this point, the `dtype` of `pertoken_scale` itself will no longer take effect, but you still need to ensure that the `dtype` of `pertoken_scale` is 8-bit to guarantee the correct shape. The dimension is \(m, k/64, 2\).
    - In pertoken quantization scenarios, this is an Optional. Parameter, and the data type can be `torch.float32`. The dimensions are `(m,)`.
  <!-- end id15 -->

- **`shared_input`** (`Tensor`): **Optional**. Output of the shared expert in MoE computation, which must be combined with the MoE expert output. Non-contiguous tensors are not supported. The data type can be `torch.bfloat16`. The data layout can be ND. This shape of this parameter is `(batch/dp, n)`, where `n` is identical to that of `scale`. The value range of `batch/dp` is [1, 2 \* 1024]. The value range of `batch` is [1, 16 \* 1024].
- **`logit`** (`Tensor`): **Optional**. Specifies the routing weight of each token for the MoE experts, with a default value of `None`. When provided, the matrix multiplication result is first multiplied by this weight and then aggregated by index. Non-contiguous tensors are supported. The data layout is $ND$, the dimension is \(m,\), and `m` matches the `m` of `x`.

  <!-- npu="A3,910b" id16 -->
  - Atlas A2 products, Atlas A3 products: The data type can be `torch.float32`.
  <!-- end id16 -->
  <!-- npu="950" id17 -->
  - Ascend 950PR&950DT products: This parameter must be passed. The data type can be `torch.float32`; in MX quantization scenarios where the output is `torch.bfloat16`, `torch.bfloat16` is also supported.
  <!-- end id17 -->

- **`row_index`** (`Tensor`): **Optional**. Output of MoE experts is combined based on this row index, where the values serve as indices for scatter-add combination. Non-contiguous tensors are not supported. The data type can be `torch.int32` or `torch.int64`. The data layout can be ND. The shape of this parameter is `(m,)`, where `m` is identical to that of `x`.

  <!-- npu="A3,910b" id18 -->
  - Atlas A2 products, Atlas A3 products: The data type can be `torch.int32` or `torch.int64`.
  <!-- end id18 -->
  <!-- npu="950" id19 -->
  - Ascend 950PR&950DT products:
    - In MX quantization scenarios, this parameter is required. When the output is `torch.float32`, `torch.int64` is supported. When the output is `torch.bfloat16`, `torch.int32` is supported.
    - In per-token quantization scenarios, this is a Required. When the input `x` data type is `torch.int8`, the `row_index` the data type can be `torch.int64` or `torch.int32`. When the input `x` data type is `torch.float8_e4m3fn` or `torch_npu.hifloat8`, the `row_index` the data type can be `torch.int64`.
  <!-- end id19 -->

- **`dtype`** (`ScalarType`): **Optional**. Output type of the `GroupedMatMul` computation. This API supports only `dtype` values 0 and 2, not 1.

  <!-- npu="A3,910b" id20 -->
  - Atlas A2 products, Atlas A3 products: `0` indicates `torch.float32`, `1` indicates `torch.float16`, and `2` indicates `torch.bfloat16`. The default value is `0`.
  <!-- end id20 -->
  <!-- npu="950" id21 -->
  - Ascend 950PR&950DT products: `0` indicates `torch.float32`, `1` indicates `torch.float16`, and `2` indicates `torch.bfloat16`. The default value is `0`. In MX quantization scenarios where the weight is in `FRACTAL_NZ` data layout and `bias` is `None`, `torch.bfloat16` output is supported.
  <!-- end id21 -->

- **`shared_input_weight`** (`float`): **Optional**. Factor for combining shared expert output with MoE expert output. The `shared_input` is multiplied by this parameter before accumulating with the MoE expert results. The default value is `1.0`.
- **`shared_input_offset`** (`int`): **Optional**. Row offset for combining shared expert and MoE expert outputs. The default value is `0`. When `shared_input` is not `None`, the sum of `shared_input_offset` and the first dimension of `shared_input` must not exceed the first dimension of the output.
- **`output_bs`** (`int`): **Optional**. Maximum size of the first output dimension. The default value is `0`, which uses the first dimension of `x`.
- **`group_list_type`** (`int`): **Optional**. Grouping mode for `GroupedMatMul`. Valid values are: `1` (count mode) or `0` (cumsum mode, representing the prefix sum). The default value is `1`.
- **`x_dtype`** (`int`): **Optional**. Real data type of the input `x`. The default value is `None`.

  <!-- npu="A3,910b" id22 -->
  - Atlas A2 products, Atlas A3 products: This parameter is not supported currently. Use the default value.
  <!-- end id22 -->
  <!-- npu="950" id23 -->
  - Ascend 950PR&950DT products:
    - In mx quantization scenarios, if None is passed, the real data type of the input `x` is the same as the input `dtype`. If a value other than None is passed, the real data type of `x` can be `torch_npu.float4_e2m1fn_x2`.
    - In pertoken quantization scenarios, if None is passed, the real data type of the input `x` is the same as the input `dtype`. If a value other than None is passed, the real data type of `x` can be `torch_npu.hifloat8`.
  <!-- end id23 -->

- **`w_dtype`** (`int`): **Optional**. Real data type of the input `w`. The default value is `None`.

  <!-- npu="A3,910b" id24 -->
  - Atlas A2 products, Atlas A3 products: This parameter is not supported currently. Use the default value.
  <!-- end id24 -->
  <!-- npu="950" id25 -->
  - Ascend 950PR&950DT products:
    - In the MX quantization scenario, if None is passed in, it means that the actual data type of input `w` is the same as the input `dtype`. If it is not None, the actual data type of `w` supports `torch_npu.float4_e2m1fn_x2`.
    - In per-token quantization scenarios, if None is passed, it means the actual data type of input `w` is the same as the input `dtype`. If it is not None, the actual data type of `w` supports `torch_npu.hifloat8`.
  <!-- end id25 -->

- **`scale_dtype`** (`int`): **Optional**. Real data type of the input `scale`. The default value is `None`.

  <!-- npu="A3,910b" id26 -->
  - Atlas A2 products, Atlas A3 products: This parameter is not supported currently. Use the default value.
  <!-- end id26 -->
  <!-- npu="950" id27 -->
  - Ascend 950PR&950DT products: In mx quantization scenarios, if None is passed, the real data type of the input `scale` is the same as the input `dtype`. If a value other than None is passed, this parameter must be set to `torch_npu.float8_e8m0fnu`, indicating that `scale` uses the `torch.float8_e8m0fnu` format.
  <!-- end id27 -->

- **`pertoken_scale_dtype`** (`int`): **Optional**. Real data type of the input `pertoken_scale`. The default value is `None`.

  <!-- npu="A3,910b" id28 -->
  - Atlas A2 products, Atlas A3 products: This parameter is not supported currently. Use the default value.
  <!-- end id28 -->
  <!-- npu="950" id29 -->
  - Ascend 950PR&950DT products: In mx quantization scenarios, if None is passed, the real data type of the input `pertoken_scale` is the same as the input `dtype`. If a value other than None is passed, this parameter must be set to `torch_npu.float8_e8m0fnu`, indicating that `pertoken_scale` uses the `torch.float8_e8m0fnu` format.
  <!-- end id29 -->

## Return Values

**`y`** (`Tensor`): A 2D tensor. Non-contiguous tensors are supported. The shape is `(batch, n)`.

<!-- npu="A3,910b" id30 -->
- Atlas A2 products, Atlas A3 products: The output data type can be `torch.float32`.
<!-- end id30 -->
<!-- npu="950" id31 -->
- Ascend 950PR&950DT products: The output data type can be `torch.float32`. In MX quantization scenarios where the weight is in `FRACTAL_NZ` data layout and `bias` is `None`, `torch.bfloat16` is also supported.
<!-- end id31 -->

## Constraints

- This API can be used in inference and training scenarios.
- This API supports single-operator mode and TorchAir graph mode. When the output is `torch.bfloat16`, only single-operator mode is supported; graph mode is not supported.
- The following table lists the data type combinations supported by the input and output tensors.

  <!-- npu="A3,910b" id32 -->
  - Atlas A2 products, Atlas A3 products

    | x | w | group_list | scale | bias | offset | pertoken_scale | shared_input | logit | row_index | y |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `torch.int8` | `torch.int8` | `torch.int64` | `torch.float32` | None | None | `torch.float32` | `torch.bfloat16` | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.int8` | `torch.int8` | `torch.int64` | `torch.float32` | None | None | `torch.float32` | None | None | `torch.int64` | `torch.float32` |
    | `torch.int8` | `torch_npu.int4` | `torch.int64` | `torch.int64` | `torch.float32` | None | `torch.float32` | `torch.bfloat16` | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.int8` | `torch_npu.int4` | `torch.int64` | `torch.int64` | `torch.float32` | `torch.float32` | `torch.float32` | `torch.bfloat16` | `torch.float32` | `torch.int64` | `torch.float32` |
  <!-- end id32 -->
  <!-- npu="950" id33 -->
  - Ascend 950PR&950DT products

    | x | w | group_list | scale | bias | offset | pertoken_scale | shared_input | logit | row_index | y |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `torch.float8_e5m2` | `torch.float8_e5m2` | `torch.int64` | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | None | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.float8_e5m2` | `torch.float8_e4m3fn` | `torch.int64` | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | None | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.float8_e4m3fn` | `torch.float8_e5m2` | `torch.int64` | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | None | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.float8_e4m3fn` | `torch.float8_e4m3fn` | `torch.int64` | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | None | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch_npu.float4_e2m1fn_x2` | `torch_npu.float4_e2m1fn_x2` | `torch.int64` | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | None | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.float8_e4m3fn` | `torch.float8_e4m3fn` | `torch.int64` | `torch.float8_e8m0fnu` | None | None | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | `torch.float32`/`torch.bfloat16` | `torch.int32` | `torch.bfloat16` |
    | `torch_npu.float4_e2m1fn_x2` | `torch_npu.float4_e2m1fn_x2` | `torch.int64` | `torch.float8_e8m0fnu` | None | None | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | `torch.float32`/`torch.bfloat16` | `torch.int32` | `torch.bfloat16` |
    | `torch.int8` | `torch.int8` | `torch.int64` | `torch.float32` | `torch.bfloat16`/None | None | `torch.float32`/None | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.int8` | `torch.int8` | `torch.int64` | `torch.bfloat16` | `torch.bfloat16`/None | None | `torch.float32`/None | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.int8` | `torch.int8` | `torch.int64` | `torch.float32` | `torch.bfloat16`/None | None | `torch.float32`/None | `torch.bfloat16`/None | `torch.float32` | `torch.int32` | `torch.float32` |
    | `torch.int8` | `torch.int8` | `torch.int64` | `torch.bfloat16` | `torch.bfloat16`/None | None | `torch.float32`/None | `torch.bfloat16`/None | `torch.float32` | `torch.int32` | `torch.float32` |
    | `torch.float8_e4m3fn` | `torch.float8_e4m3fn` | `torch.int64` | `torch.float32` | `torch.bfloat16`/None | None | `torch.float32`/None | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.float8_e4m3fn` | `torch.float8_e4m3fn` | `torch.int64` | `torch.bfloat16` | `torch.bfloat16`/None | None | `torch.float32`/None | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.int64` | `torch.float32` | `torch.bfloat16`/None | None | `torch.float32`/None | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.int64` | `torch.bfloat16` | `torch.bfloat16`/None | None | `torch.float32`/None | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |
    | `torch.float8_e4m3fn` | `torch_npu.float4_e2m1fn_x2` | `torch.int64` | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | None | `torch.float8_e8m0fnu` | `torch.bfloat16`/None | `torch.float32` | `torch.int64` | `torch.float32` |

    > - When the MX-quantized output is `torch.bfloat16`, `w` must use the FRACTAL\_NZ data layout, `bias` must be `None`, `row_index` must be `torch.int32`, and only single-operator mode is supported. Graph mode is not supported.
    >
    > **MxA8W4 scenario description**:
    > - The data type of `x` is `torch.float8_e4m3fn`, and the data type of `w` is `torch_npu.float4_e2m1fn_x2`. The data layout of `w` must be the `FRACTAL_NZ` data layout, and the torch_npu.npu_format_cast API can be used to convert ND to the `FRACTAL_NZ` data layout.
    > - `x` requires non-transpose, `w` requires transpose, `w`'s shape supports \(e, n, k\), requiring e<=1024, and k and n to be 32-aligned. In graph mode scenarios, e cannot be 1, and k>64.
  <!-- end id33 -->

## Example

- Single-operator call

  <!-- npu="A3,910b" id34 -->
  - Atlas A2 products, Atlas A3 products:

    ```python
    # Quantization scenario
    import numpy as np
    import torch
    import torch_npu
    from scipy.special import softmax

    # The A8W8 scenario requires converting weights to FRACTAL_NZ format. Enable internal format support first.
    torch.npu.config.allow_internal_format = True
    m, k, n = 576, 2048, 7168
    batch = 72
    topK = 8
    group_num = 8

    x = np.random.randint(-1, 1, (m, k)).astype(np.int8)
    weight = np.random.randint(-1, 1, (group_num, k, n)).astype(np.int8)
    scale = np.random.normal(0, 0.01, (group_num, n)).astype(np.float32)
    pertoken_scale = np.random.normal(0, 0.01, (m, )).astype(np.float32)
    group_list = np.array([batch] * group_num, dtype=np.int64)
    shared_input = np.random.normal(0, 0.1, (batch // 4, n)).astype(np.float32)
    logit_ori = np.random.normal(0, 0.1, (batch, group_num)).astype(np.float32)
    routing = np.argsort(logit_ori, axis=1)[:, -topK:].astype(np.int32)
    logit = softmax(logit_ori[np.arange(batch).reshape(-1, 1).repeat(topK, axis=1), routing], axis=1).astype(np.float32)
    logit = logit.reshape(m)
    row_index = (np.argsort(routing.reshape(-1)) // topK).astype(np.int64)

    x_clone = torch.from_numpy(x).npu()
    weight_clone = torch.from_numpy(weight).npu()
    FRACTAL_NZ = 29
    weightNz = torch_npu.npu_format_cast(weight_clone, FRACTAL_NZ)
    scale_clone = torch.from_numpy(scale).npu()
    pertoken_scale_clone = torch.from_numpy(pertoken_scale).npu()
    group_list_clone = torch.from_numpy(group_list).npu()
    shared_input_clone = torch.from_numpy(shared_input).to(torch.bfloat16).npu()
    logit_clone = torch.from_numpy(logit).npu()
    row_index_clone = torch.from_numpy(row_index).npu()
    shared_input_offset = batch // 2
    output_bs = batch
    y = torch_npu.npu_grouped_matmul_finalize_routing(x_clone, weightNz,
                group_list_clone, scale=scale_clone, pertoken_scale=pertoken_scale_clone,
                shared_input=shared_input_clone, logit=logit_clone, row_index=row_index_clone,
                shared_input_offset=shared_input_offset, output_bs=output_bs)
    ```
  <!-- end id34 -->
  <!-- npu="950" id35 -->
  - Ascend 950PR&950DT products: mx quantization scenario example - mxfp8

    ```python
    import torch
    import torch_npu
    import math
    import numpy as np
    from scipy.special import softmax
    def gen_input_data_mxfp8_wtrans(M, K, N, E):
        x = torch.randint(-128, 127, (M, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
        weight = torch.randint(-128, 127, (E, N, K), dtype=torch.int8).to(torch.float8_e4m3fn).npu()
        Scale = torch.randint(low=0, high=256, size=(E, N, math.ceil(K / 64), 2), dtype=torch.uint8).npu()
        pertoken_scale = torch.randint(low=0, high=256, size=(M, math.ceil(K / 64), 2), dtype=torch.uint8).npu()
        groupList = torch.tensor([M//2, M//2], dtype=torch.int64).npu()
        return x, weight, Scale, pertoken_scale, groupList
    m, k, n, batch, topK, group_num = 72, 32, 7168, 72, 1, 2
    x_clone, weight_clone, scale_clone, pertoken_scale_clone, group_list_clone = gen_input_data_mxfp8_wtrans(m, k, n, group_num)
    shared_input = np.random.normal(0, 0.1, (batch // 4, n)).astype(np.float32)
    shared_input_clone = torch.from_numpy(shared_input).to(torch.bfloat16).npu()
    logit_ori = np.random.normal(0, 0.1, (batch, group_num)).astype(np.float32)
    routing = np.argsort(logit_ori, axis=1)[:, -topK:].astype(np.int32)
    logit = softmax(logit_ori[np.arange(batch).reshape(-1, 1).repeat(topK, axis=1), routing], axis=1).astype(np.float32)
    logit = logit.reshape(m)
    row_index = (np.argsort(routing.reshape(-1)) // topK).astype(np.int64)
    logit_clone = torch.from_numpy(logit).npu()
    row_index_clone = torch.from_numpy(row_index).npu()
    shared_input_offset = batch // 2
    group_list_type = 1
    output_bs = batch
    x_dtype = None
    w_dtype = None
    scale_dtype = torch_npu.float8_e8m0fnu
    pertoken_scale_dtype = torch_npu.float8_e8m0fnu
    # w transpose
    weight_clone = weight_clone.transpose(1,2)
    scale_clone = scale_clone.transpose(1,2)
    bias = torch.randint(-1, 1, (group_num, n), dtype=torch.bfloat16).npu()
    out = torch_npu.npu_grouped_matmul_finalize_routing(x_clone, weight_clone, group_list_clone,bias=bias,
        scale=scale_clone, pertoken_scale=pertoken_scale_clone, shared_input=shared_input_clone,
        logit=logit_clone, row_index=row_index_clone, shared_input_offset=shared_input_offset, output_bs=output_bs,
        group_list_type=group_list_type,x_dtype=x_dtype, w_dtype=w_dtype, scale_dtype=scale_dtype, pertoken_scale_dtype=pertoken_scale_dtype)
    print(out.cpu())
    print(out.cpu().shape)
    ```

  <!-- end id35 -->
  <!-- npu="950" id36 -->
  - Ascend 950PR&950DT products: pertoken quantization weightNZ scenario example - `torch.int8`

    ```python
    import torch
    import torch_npu
    import math
    import numpy as np
    from scipy.special import softmax
    m, k, n, batch, topK, group_num = 72, 32, 7168, 72, 1, 2
    x_clone = torch.randint(-128, 127, (m, k), dtype=torch.int8).npu()
    weight_clone = torch.randint(-128, 127, (group_num, k, n), dtype=torch.int8).npu()
    # w transpose
    # weight_clone = weight_clone.transpose(1,2)
    FRACTAL_NZ = 29
    weightNZ_clone = torch_npu.npu_format_cast(weight_clone, FRACTAL_NZ)
    scale_clone = torch.randint(low=0, high=256, size=(group_num, 1, n), dtype=torch.float32).npu()
    pertoken_scale_clone = (torch.rand(m, dtype=torch.float32) * 256).npu()
    group_list_clone = torch.tensor([m//2, m//2], dtype=torch.int64).npu()
    shared_input = np.random.normal(0, 0.1, (batch // 4, n)).astype(np.float32)
    shared_input_clone = torch.from_numpy(shared_input).to(torch.bfloat16).npu()
    logit_ori = np.random.normal(0, 0.1, (batch, group_num)).astype(np.float32)
    routing = np.argsort(logit_ori, axis=1)[:, -topK:].astype(np.int32)
    logit = softmax(logit_ori[np.arange(batch).reshape(-1, 1).repeat(topK, axis=1), routing], axis=1).astype(np.float32)
    logit = logit.reshape(m)
    row_index = (np.argsort(routing.reshape(-1)) // topK).astype(np.int64)
    logit_clone = torch.from_numpy(logit).npu()
    row_index_clone = torch.from_numpy(row_index).npu()
    shared_input_offset = batch // 2
    group_list_type = 1
    output_bs = batch
    x_dtype = None
    w_dtype = None
    scale_dtype = None
    pertoken_scale_dtype = None
    bias = torch.randint(-1, 1, (group_num, n), dtype=torch.bfloat16).npu()
    out = torch_npu.npu_grouped_matmul_finalize_routing(x_clone, weightNZ_clone, group_list_clone,bias=bias,
        scale=scale_clone, pertoken_scale=pertoken_scale_clone, shared_input=shared_input_clone,
        logit=logit_clone, row_index=row_index_clone, shared_input_offset=shared_input_offset, output_bs=output_bs,
        group_list_type=group_list_type,x_dtype=x_dtype, w_dtype=w_dtype, scale_dtype=scale_dtype, pertoken_scale_dtype=pertoken_scale_dtype)
    print(out.cpu())
    print(out.cpu().shape)
    ```

  <!-- end id36 -->
  <!-- npu="950" id37 -->
  - Ascend 950PR&950DT products: fake-quantization scenario mxA8W4

    ```python
    import numpy as np
    from ml_dtypes import float4_e2m1fn
    import torch
    import torch_npu
    import math

    def ceil_div(a, b):
        return math.ceil(a / b)
    def fp32_to_fp4_e2m1_u8packed(tensor_in):
        fp4_values = np.array([
            +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
        ], dtype=np.float32)
        x = tensor_in.numpy()
        x_flat = x.reshape(-1, 1)  # (N, 1)
        fp4_values = fp4_values.reshape(1, -1)  # (1, M)
        dist = np.abs(x_flat - fp4_values)  # (N, M)
        indices = np.argmin(dist, axis=1)  # (N,)
        tmp = indices.reshape(-1, 2)
        packed = tmp[:, 0] + (tmp[:, 1] << 4)
        packed = packed.astype(np.uint8)
        shape_out = list(tensor_in.shape)
        shape_out[-1] = shape_out[-1] // 2
        out = torch.from_numpy(packed).reshape(shape_out)
        return out

    g, group_size, m, k, n = 4, 32, 128, 64, 512
    group_list_type = 1  # 0: cumsum 1: count
    output_dtype = torch.float32
    shared_input_weight = 0.5
    shared_input_offset = 2
    output_bs = 8
    # generate data
    x_range = [-1, 1]
    weight_range = [-6, 6]
    scale_range = [0, 2]
    bias_range = [0, 2]
    pertoken_scale_range = [0, 2]
    logit_range = [0, 2]
    shared_input_range = [0, 2]
    row_index_range = [0, 2]
    x = torch.rand((m, k), dtype=torch.float32) * (x_range[1] - x_range[0]) + x_range[0]
    x = x.to(torch.float8_e4m3fn)
    weight = torch.rand((g, n, k), dtype=torch.float32) * (weight_range[1] - weight_range[0]) + weight_range[0]
    weight = fp32_to_fp4_e2m1_u8packed(weight)
    pertoken_scale = torch.rand((m, ceil_div(k, group_size * 2), 2), dtype=torch.float32) * (
        pertoken_scale_range[1] - pertoken_scale_range[0]) + pertoken_scale_range[0]
    pertoken_scale = pertoken_scale.to(torch.float8_e8m0fnu).view(torch.uint8)
    scale = torch.rand((g, n, ceil_div(k, group_size * 2), 2), dtype=torch.float32) * (
        scale_range[1] - scale_range[0]) + scale_range[0]
    scale = scale.to(torch.float8_e8m0fnu).view(torch.uint8)
    bias = torch.rand((g, n), dtype=torch.bfloat16) * (
        bias_range[1] - bias_range[0]) + bias_range[0]
    logit = torch.rand((m,), dtype=torch.float32) * (logit_range[1] - logit_range[0]) + logit_range[0]
    shared_input = torch.rand((output_bs // 2, n), dtype=torch.bfloat16) * (
        shared_input_range[1] - shared_input_range[0]) + shared_input_range[0]
    row_index = torch.randint(low=row_index_range[0], high=row_index_range[1], size=(m,), dtype=torch.int64)
    group_list = torch.Tensor([32, 32, 32, 32]).to(torch.int64)
    weight_npu = weight.npu()
    FRACTAL_NZ = 29
    weight_npu = torch_npu.npu_format_cast(weight_npu, FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn,
                                                input_dtype=torch_npu.float4_e2m1fn_x2)
    # npu
    x_npu = x.npu()
    pertoken_scale_npu = pertoken_scale.npu()
    scale_npu = scale.npu()
    bias_npu = bias.npu()
    logit_npu = logit.npu()
    shared_input_npu = shared_input.npu()
    row_index_npu = row_index.npu()
    group_list_npu = group_list.npu()
    weight_npu = weight_npu.transpose(-1, -2)
    scale_npu = scale_npu.transpose(-2, -3)
    output = torch_npu.npu_grouped_matmul_finalize_routing(x_npu, weight_npu, group_list=group_list_npu,             scale=scale_npu,bias=bias_npu, pertoken_scale=pertoken_scale_npu, shared_input=shared_input_npu,               logit=logit_npu,row_index=row_index_npu,shared_input_weight=shared_input_weight,               shared_input_offset=shared_input_offset, group_list_type=group_list_type,               output_bs=output_bs, scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,               w_dtype=torch_npu.float4_e2m1fn_x2)
    ```

  <!-- end id37 -->

- Graph mode call

  <!-- npu="A3,910b" id38 -->
  - Atlas A2 products, Atlas A3 products:

    ```python
    # Quantization scenario
    import numpy as np
    import torch
    import torch_npu
    import torchair as tng
    from scipy.special import softmax
    from torchair.configs.compiler_config import CompilerConfig

    # The A8W8 scenario requires converting weights to FRACTAL_NZ format. Enable internal format support first.
    torch.npu.config.allow_internal_format = True
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, weight, group_list, scale, pertoken_scale, shared_input, logit, row_index, shared_input_offset, output_bs):
            output = torch_npu.npu_grouped_matmul_finalize_routing(x, weight, group_list,
                        scale=scale, pertoken_scale=pertoken_scale, shared_input=shared_input,
                        logit=logit, row_index=row_index, shared_input_offset=shared_input_offset, output_bs=output_bs)
            return output

    m, k, n = 576, 2048, 7168
    batch = 72
    topK = 8
    group_num = 8

    x = np.random.randint(-10, 10, (m, k)).astype(np.int8)
    weight = np.random.randint(-10, 10, (group_num, k, n)).astype(np.int8)
    scale = np.random.normal(0, 0.01, (group_num, n)).astype(np.float32)
    pertoken_scale = np.random.normal(0, 0.01, (m, )).astype(np.float32)
    group_list = np.array([batch] * group_num, dtype=np.int64)
    shared_input = np.random.normal(0, 0.1, (batch // 4, n)).astype(np.float32)
    logit_ori = np.random.normal(0, 0.1, (batch, group_num)).astype(np.float32)
    routing = np.argsort(logit_ori, axis=1)[:, -topK:].astype(np.int32)
    logit = softmax(logit_ori[np.arange(batch).reshape(-1, 1).repeat(topK, axis=1), routing], axis=1).astype(np.float32)
    logit = logit.reshape(m)
    row_index = (np.argsort(routing.reshape(-1)) // topK).astype(np.int64)

    x_clone = torch.from_numpy(x).npu()
    weight_clone = torch.from_numpy(weight).npu()
    FRACTAL_NZ = 29
    weightNz = torch_npu.npu_format_cast(weight_clone, FRACTAL_NZ)
    scale_clone = torch.from_numpy(scale).npu()
    pertoken_scale_clone = torch.from_numpy(pertoken_scale).npu()
    group_list_clone = torch.from_numpy(group_list).npu()
    shared_input_clone = torch.from_numpy(shared_input).to(torch.bfloat16).npu()
    logit_clone = torch.from_numpy(logit).npu()
    row_index_clone = torch.from_numpy(row_index).npu()
    shared_input_offset = batch // 2
    output_bs = batch

    model = Model().npu()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    y = model(x_clone, weightNz, group_list_clone, scale_clone, pertoken_scale_clone, shared_input_clone, logit_clone, row_index_clone, shared_input_offset, output_bs)
    ```

  <!-- end id38 -->
  <!-- npu="950" id39 -->
  - Ascend 950PR&950DT products: mx quantization scenario example - mxfp4 graph mode call

    ```python
    import numpy as np
    import torch
    import torch_npu
    import torchair as tng
    from scipy.special import softmax
    from torchair.configs.compiler_config import CompilerConfig
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    class Model(torch.nn.Module):
        import torch
        import torch_npu
        def __init__(self):
            super().__init__()
        def forward(self, x, weight, bias, group_list, scale, pertoken_scale, shared_input, logit, row_index, shared_input_offset, output_bs, group_list_type,
            x_dtype, w_dtype, scale_dtype, pertoken_scale_dtype):
            weight = weight.transpose(1, 2)
            scale = scale.transpose(1, 2)
            output = torch_npu.npu_grouped_matmul_finalize_routing(x, weight, group_list,bias=bias,
            scale=scale, pertoken_scale=pertoken_scale, shared_input=None,
            logit=logit, row_index=row_index, shared_input_offset=shared_input_offset, output_bs=output_bs, group_list_type=group_list_type,
                x_dtype=x_dtype, w_dtype=w_dtype, scale_dtype=scale_dtype, pertoken_scale_dtype=pertoken_scale_dtype)
            return output
    # k and n are the logical dimensions of FP4 data.
    m, k, n = 72, 64, 7168
    batch = 72
    topK = group_num = 1
    scale_blocks = k // 64
    scale_clone = torch.full((group_num, n, scale_blocks, 2), 1, dtype=torch.int8).npu()
    pertoken_scale_clone = torch.full((m, scale_blocks, 2), 1, dtype=torch.int8).npu()
    group_list = np.array([batch] * group_num, dtype=np.int64)
    shared_input = np.random.normal(0, 0.1, (batch // 4, n)).astype(np.float32)
    logit_ori = np.random.normal(0, 0.1, (batch, group_num)).astype(np.float32)
    routing = np.argsort(logit_ori, axis=1)[:, -topK:].astype(np.int32)
    logit = softmax(logit_ori[np.arange(batch).reshape(-1, 1).repeat(topK, axis=1), routing], axis=1).astype(np.float32)
    logit = logit.reshape(m)
    row_index = (np.argsort(routing.reshape(-1)) // topK).astype(np.int64)
    x_clone = torch.randint(1, 2, (m, k // 2), dtype=torch.uint8).npu()
    weight_clone = torch.randint(1, 2, (group_num, n, k // 2), dtype=torch.uint8).npu()
    group_list_clone = torch.from_numpy(group_list).npu()
    shared_input_clone = torch.from_numpy(shared_input).to(torch.bfloat16).npu()
    logit_clone = torch.from_numpy(logit).npu()
    row_index_clone = torch.from_numpy(row_index).npu()
    shared_input_offset = batch // 2
    group_list_type = 1
    output_bs = batch
    x_dtype=torch_npu.float4_e2m1fn_x2
    w_dtype=torch_npu.float4_e2m1fn_x2
    scale_dtype=torch_npu.float8_e8m0fnu
    pertoken_scale_dtype=torch_npu.float8_e8m0fnu
    bias = torch.randint(-1, 1, (group_num, n), dtype=torch.bfloat16).npu()
    model = Model().npu()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    y = model(x_clone, weight_clone, bias, group_list_clone, scale_clone, pertoken_scale_clone, shared_input_clone, logit_clone, row_index_clone, shared_input_offset, output_bs, group_list_type, x_dtype, w_dtype, scale_dtype, pertoken_scale_dtype)
    print(y.cpu())
    print(y.cpu().shape)
    ```

  <!-- end id39 -->
  <!-- npu="950" id40 -->
  - Ascend 950PR&950DT products: pertoken quantization weightNZ scenario example - `torch.int8` graph mode call

    ```python
    import numpy as np
    import torch
    import torch_npu
    import torchair as tng
    from scipy.special import softmax
    from torchair.configs.compiler_config import CompilerConfig
    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)
    class Model(torch.nn.Module):
        import torch
        import torch_npu
        def __init__(self):
            super().__init__()
        def forward(self, x, weight, bias, group_list, scale, pertoken_scale, shared_input, logit, row_index, shared_input_offset, output_bs, group_list_type,
            x_dtype, w_dtype, scale_dtype, pertoken_scale_dtype):
            output = torch_npu.npu_grouped_matmul_finalize_routing(x, weight, group_list,bias=bias,
            scale=scale, pertoken_scale=pertoken_scale, shared_input=None,
            logit=logit, row_index=row_index, shared_input_offset=shared_input_offset, output_bs=output_bs, group_list_type=group_list_type,
                x_dtype=x_dtype, w_dtype=w_dtype, scale_dtype=scale_dtype, pertoken_scale_dtype=pertoken_scale_dtype)
            return output
    m, k, n, batch, topK, group_num = 72, 256, 7168, 72, 1, 2
    x_clone = torch.randint(-128, 127, (m, k), dtype=torch.int8).npu()
    weight_clone = torch.randint(-128, 127, (group_num, k, n), dtype=torch.int8).npu()
    # w transpose
    # weight_clone = weight_clone.transpose(1,2)
    FRACTAL_NZ = 29
    weightNZ_clone = torch_npu.npu_format_cast(weight_clone, FRACTAL_NZ)
    scale_clone = torch.randint(low=0, high=256, size=(group_num, 1, n), dtype=torch.float32).npu()
    pertoken_scale_clone = (torch.rand(m, dtype=torch.float32) * 256).npu()
    group_list_clone = torch.tensor([m//2, m//2], dtype=torch.int64).npu()
    shared_input = np.random.normal(0, 0.1, (batch // 4, n)).astype(np.float32)
    shared_input_clone = torch.from_numpy(shared_input).to(torch.bfloat16).npu()
    logit_ori = np.random.normal(0, 0.1, (batch, group_num)).astype(np.float32)
    routing = np.argsort(logit_ori, axis=1)[:, -topK:].astype(np.int32)
    logit = softmax(logit_ori[np.arange(batch).reshape(-1, 1).repeat(topK, axis=1), routing], axis=1).astype(np.float32)
    logit = logit.reshape(m)
    row_index = (np.argsort(routing.reshape(-1)) // topK).astype(np.int64)
    logit_clone = torch.from_numpy(logit).npu()
    row_index_clone = torch.from_numpy(row_index).npu()
    shared_input_offset = batch // 2
    group_list_type = 1
    output_bs = batch
    x_dtype = None
    w_dtype = None
    scale_dtype = None
    pertoken_scale_dtype = None
    bias = torch.randint(-1, 1, (group_num, n), dtype=torch.bfloat16).npu()
    model = Model().npu()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    y = model(x_clone, weightNZ_clone, bias, group_list_clone, scale_clone, pertoken_scale_clone, shared_input_clone, logit_clone, row_index_clone, shared_input_offset, output_bs, group_list_type, x_dtype, w_dtype, scale_dtype, pertoken_scale_dtype)
    print(y.cpu())
    print(y.cpu().shape)
    ```

  <!-- end id40 -->
  <!-- npu="950" id41 -->
  - Ascend 950PR&950DT products: fake-quantization mxA8W4 scenario graph mode

    ```python
    import numpy as np
    from ml_dtypes import float4_e2m1fn
    import torch
    import torch.nn as nn
    import torch_npu
    import torchair as tng
    import math
    from torchair.configs.compiler_config import CompilerConfig
    config = CompilerConfig()
    # config.debug.graph_dump.type = "pbtxt"
    npu_backend = tng.get_npu_backend(compiler_config=config)

    class NetPTA(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, weight, pertoken_scale, scale, bias, logit, shared_input, row_index, group_list,
                    group_list_type,
                    output_bs, shared_input_weight, shared_input_offset):
            weight = weight.transpose(-1, -2)
            scale = scale.transpose(-2, -3)
            output = torch_npu.npu_grouped_matmul_finalize_routing(x, weight, group_list=group_list,
                                                                    scale=scale,
                                                                    bias=bias,
                                                                    pertoken_scale=pertoken_scale,
                                                                    shared_input=shared_input,
                                                                    logit=logit,
                                                                    row_index=row_index,
                                                                    shared_input_weight=shared_input_weight,
                                                                    shared_input_offset=shared_input_offset,
                                                                    group_list_type=group_list_type,
                                                                    output_bs=output_bs,
                                                                    scale_dtype=torch_npu.float8_e8m0fnu,
                                                                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                                                                    w_dtype=torch_npu.float4_e2m1fn_x2)
            return output

    def ceil_div(a, b):
        return math.ceil(a / b)

    def fp32_to_fp4_e2m1_u8packed(tensor_in):
        fp4_values = np.array([
            +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
        ], dtype=np.float32)
        x = tensor_in.numpy()
        x_flat = x.reshape(-1, 1)  # (N, 1)
        fp4_values = fp4_values.reshape(1, -1)  # (1, M)
        dist = np.abs(x_flat - fp4_values)  # (N, M)
        indices = np.argmin(dist, axis=1)  # (N,)
        tmp = indices.reshape(-1, 2)
        packed = tmp[:, 0] + (tmp[:, 1] << 4)
        packed = packed.astype(np.uint8)
        shape_out = list(tensor_in.shape)
        shape_out[-1] = shape_out[-1] // 2
        out = torch.from_numpy(packed).reshape(shape_out)
        return out

    g, group_size, m, k, n, is_dynamic = 4, 32, 128, 256, 512, True
    # mode controls single-operator/graph mode, static graph: 1; dynamic graph: 2
    mode = 2
    group_list_type = 1  # 0: cumsum 1: count
    output_dtype = torch.float32
    shared_input_weight = 0.5
    shared_input_offset = 2
    output_bs = 8
    # generate data
    x_range = [-1, 1]
    weight_range = [-6, 6]
    scale_range = [0, 2]
    bias_range = [0, 2]
    pertoken_scale_range = [0, 2]
    logit_range = [0, 2]
    shared_input_range = [0, 2]
    row_index_range = [0, 2]
    x = torch.rand((m, k), dtype=torch.float32) * (x_range[1] - x_range[0]) + x_range[0]
    x = x.to(torch.float8_e4m3fn)
    weight = torch.rand((g, n, k), dtype=torch.float32) * (weight_range[1] - weight_range[0]) + weight_range[0]
    weight = fp32_to_fp4_e2m1_u8packed(weight)
    pertoken_scale = torch.rand((m, ceil_div(k, group_size * 2), 2), dtype=torch.float32) * (
        pertoken_scale_range[1] - pertoken_scale_range[0]) + pertoken_scale_range[0]
    pertoken_scale = pertoken_scale.to(torch.float8_e8m0fnu).view(torch.uint8)
    scale = torch.rand((g, n, ceil_div(k, group_size * 2), 2), dtype=torch.float32) * (
        scale_range[1] - scale_range[0]) + scale_range[0]
    scale = scale.to(torch.float8_e8m0fnu).view(torch.uint8)
    bias = torch.rand((g, n), dtype=torch.bfloat16) * (
        bias_range[1] - bias_range[0]) + bias_range[0]
    logit = torch.rand((m,), dtype=torch.float32) * (logit_range[1] - logit_range[0]) + logit_range[0]
    shared_input = torch.rand((output_bs // 2, n), dtype=torch.bfloat16) * (
        shared_input_range[1] - shared_input_range[0]) + shared_input_range[0]
    row_index = torch.randint(low=row_index_range[0], high=row_index_range[1], size=(m,), dtype=torch.int64)
    group_list = torch.Tensor([32, 32, 32, 32]).to(torch.int64)
    x_npu = x.npu()
    weight_npu = weight.npu()
    pertoken_scale_npu = pertoken_scale.npu()
    scale_npu = scale.npu()
    bias_npu = bias.npu()
    logit_npu = logit.npu()
    shared_input_npu = shared_input.npu()
    row_index_npu = row_index.npu()
    group_list_npu = group_list.npu()
    FRACTAL_NZ = 29
    weight_npu = torch_npu.npu_format_cast(weight_npu, FRACTAL_NZ, customize_dtype=torch.float8_e4m3fn,
                input_dtype=torch_npu.float4_e2m1fn_x2)
    model = NetPTA().npu()
    if mode == 1:
        model = torch.compile(model, backend=npu_backend, dynamic=False)
    elif mode == 2:
        model = torch.compile(model, backend=npu_backend, dynamic=True)
    out = model(x_npu, weight_npu, pertoken_scale_npu, scale_npu, bias_npu, logit_npu, shared_input_npu, row_index_npu,group_list_npu, group_list_type, output_bs, shared_input_weight, shared_input_offset)
    ```

  <!-- end id41 -->
