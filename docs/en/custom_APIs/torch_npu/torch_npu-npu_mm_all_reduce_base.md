# torch_npu.npu_mm_all_reduce_base

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->

## Function

- Fuses matrix multiplication (MatMul) and all_reduce collective communication operations in Tensor Parallelism (TP) scenarios. The fused kernel implements pipelined parallelism between computation and communication.

- Formulas:
    $$
    output = allreduce\left(x1 \mathbin{@} \left((x2 + antiquantOffset) * antiquantScale\right) + bias + x3\right)
    $$

> [!NOTE]
> When using this API, ensure that the driver firmware package and CANN package are both version 8.0.RC2 or a matching later version. Otherwise, errors such as BUS ERROR will be raised.

## Prototype

```python
torch_npu.npu_mm_all_reduce_base(x1, x2, hcom, *, reduce_op='sum', bias=None, antiquant_scale=None, antiquant_offset=None, x3=None, dequant_scale=None, pertoken_scale=None, comm_quant_scale_1=None, comm_quant_scale_2=None, comm_turn=0, antiquant_group_size=0, group_sizes=None, y_dtype=None, x1_dtype=None, x2_dtype=None, dequant_scale_dtype=None, pertoken_scale_dtype=None, comm_quant_mode=0, comm_mode=None) -> Tensor
```

## Parameters

- **`x1`** (`Tensor`): **Required**. The data type can be `torch.int8`, `torch.float16`, or `torch.bfloat16`. The data layout can be ND. This parameter must be a 2D or 3D tensor.

    <!-- npu="910b" id3 -->
    - Atlas A2 products: The data type can be `torch.int8`, `torch.float16`, or `torch.bfloat16`.
    <!-- end id3 -->
    <!-- npu="950" id4 -->
    - Ascend 950PR&950DT products: The data type can be `torch.int8`, `torch.float16`, `torch.bfloat16`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.hifloat8`, or `torch_npu.float4_e2m1fn_x2`.
    <!-- end id4 -->

- **`x2`** (`Tensor`): **Required**. In non-quantization scenarios, the data type is the same as `x1`. For combinations in quantization and fake-quantization scenarios, see the constraints description. The 0th dimension of the input shape is consistent with the last dimension of `x1`.

    <!-- npu="910b" id5 -->
    - Atlas A2 products: The data layout can be NZ (Ascend-friendly layout) and ND.
    <!-- end id5 -->
    <!-- npu="950" id6 -->
    - Ascend 950PR&950DT products: The data layout can be $ND$.
    <!-- end id6 -->

- **`hcom`** (`string`): **Required**. Name of the communication domain handle, which is obtained by calling the `get_hccl_comm_name` API.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`reduce_op`** (`str`): **Optional**. Type of the reduce operation. Currently, only the default value `sum` is supported.
- **`bias`** (`Tensor`): **Optional**. The default value is `None`. The data layout can be ND. This parameter must be a 1D tensor, and its size must match the last dimension of `output` or `x2`.

    <!-- npu="910b" id7 -->
    - Atlas A2 products: The data type can be `torch.int32`, `torch.float16`, or `torch.bfloat16`.
    <!-- end id7 -->
    <!-- npu="950" id8 -->
    - Ascend 950PR&950DT products: The data type can be `torch.int32`, `torch.float16`, `torch.bfloat16`, or `torch.float32`. In the per-block scenario, only `bias` input being empty is supported.
    <!-- end id8 -->

- **`antiquant_scale`** (`Tensor`): **Optional**. The default value is `None`. This is the coefficient for dequantizing `x2` in a fake quantization scenario. The data type can be `torch.float16` or `torch.bfloat16`, and the data layout can be $ND$. In a fake quantization scenario, the data type needs to be consistent with `x1`.
    - `pertensor` scenario: The shape is `[1]`.
    - `perchannel` scenario: The shape is `[1, n]` or `[n]`, where `n` indicates the size of the last dimension of `x2`.
    - `pergroup` scenario: The shape is `[ceil(k, antiquant_group_size), n]`, where `k` indicates the size of the first dimension of `x2`, `n` indicates the size of the last dimension of `x2`, and `antiquant_group_size` is the group size input for the dequantization computation of the input `x2`.

        > [!NOTE]
        > The calculation logic for $ceil(k, antiquant\_group\_size)$ is $(k + antiquant\_group\_size - 1)/antiquant\_group\_size$, where only the integer part of the result is taken.

- **`antiquant_offset`** (`Tensor`): **Optional**. The default value is `None`. The coefficient for dequantizing `x2` in a fake-quantization scenario. The data type can be `torch.float16` or `torch.bfloat16`, and the data layout can be $ND$. The data type and shape need to be consistent with `antiquant_scale`.
- **`x3`** (`Tensor`): **Optional**. Offset added after MatMul computation. The data type can be `torch.float16` or `torch.bfloat16`. The data layout can be ND. The data type and shape must be identical to those of `output`.

    <!-- npu="910b" id9 -->
    - Atlas A2 products: The data type can be `torch.float16` or `torch.bfloat16`.
    <!-- end id9 -->
    <!-- npu="950" id10 -->
    - Ascend 950PR&950DT products: The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`.
    <!-- end id10 -->

- **`dequant_scale`** (`Tensor`): **Optional**. The default value is `None`. Dequantization scale applied after the MatMul computation. The data layout can be ND. The following quantization scenarios are supported:
    - `pertensor` scenario: The shape is `[1]`.
    - `perchannel` scenario: The shape is `[n]` or `[1, n]`, where `n` indicates the size of the last dimension of `x2`.
    - MXFP quantization scenario: When the data type is `torch.float8_e8m0fnu`, only transpose is supported. When `x2` has a shape of [n, k], the shape of `x2Scale` is `[n, ceilDiv(k, 64), 2]`, and it must be ensured that ceilDiv(k, 32) is an even number.
    - When perblock quantizing, if `x2` is `(k, n)`, it corresponds to `[ceilDiv(k, 128), ceilDiv(n, 128)]`. If `x2` is `(n, k)`, it corresponds to `[ceilDiv(n, 128), ceilDiv(k, 128)]`.

    <!-- npu="910b" id11 -->
    - Atlas A2 products: The `pertensor` and `perchannel` scenarios are supported. The data type can be `torch.int64`, `torch.uint64`, `torch.bfloat16`, or `torch.float32`.
    <!-- end id11 -->
    <!-- npu="950" id12 -->
    - Ascend 950PR&950DT products: The `pertensor`, `perchannel`, `mx`, and `perblock` scenarios are supported. The data type can be `torch.int64`, `torch.uint64`, `torch.bfloat16`, `torch.float32`, or `torch.float8_e8m0fnu`.
    <!-- end id12 -->

- **`pertoken_scale`** (`Tensor`): **Optional**. Per-token dequantization scale applied after MatMul computation. The data type can be `torch.float32`. When `x1` is `[m, k]`, the shape is `[m]`. When `x1` is `[b, s, k]`, the shape is `[b * s]`.

    <!-- npu="910b" id13 -->
    - Atlas A2 products: The data type can be `torch.float32`.
    <!-- end id13 -->
    <!-- npu="950" id14 -->
    - Ascend 950PR & 950DT series: The data type can be `torch.float32` or `torch.float8_e8m0fnu`. If the data type is `torch.float8_e8m0fnu`, MXFP quantization scenario: shape is \[s, ceilDiv\(k, 64\), 2\] or \[m, ceilDiv\(k, 64\), 2\], and ceilDiv\(k, 32\) must be even. For Perblock quantization, `x1` corresponds to `(m, k)` `[ceilDiv(m, 128), ceilDiv(k, 128)]`', and `x1` corresponds to `(b, s, k)` [b, ceilDiv(s, 128), ceilDiv(k, 128)]'.
    <!-- end id14 -->

- **`comm_quant_scale_1`** (`Tensor`): **Optional**. Quantization and dequantization scale before and after AlltoAll communication. The data type can be `torch.float16` or `torch.bfloat16`. The data layout can be ND. When `x2` is `[k, n]`, the shape is `[1, n]` or `[n]`. Ensure that the data on each rank is consistent and correct.
- **`comm_quant_scale_2`** (`Tensor`): **Optional**. Quantization and dequantization scale before and after AllGather communication. The data type can be `torch.float16` or `torch.bfloat16`. The data layout can be ND. When `x2` is `[k, n]`, the shape is `[1, n]` or `[n]`. Ensure that the data on each rank is consistent and correct.
- **`comm_turn`** (`int`): **Optional**. Communication splitting granularity between ranks. The default value is `0`, indicating the default splitting mode. Currently, only the value `0` is supported.
- **`antiquant_group_size`** (`int`): **Optional**. Group size for dequantizing `x2` in `pergroup` fake-quantization. It describes the size of the data block to be dequantized along the $k$ axis corresponding to a single set of dequantization parameters. When the fake-quantization mode is not `pergroup`, the value of this parameter must be `0`. When the fake-quantization mode is `pergroup`, the value of this parameter must be a multiple of 32 and must be in the range [32, min(k-1, INT_MAX)], where `k` indicates the size of the first dimension of `x2`. The default value is `0`, indicating a non-`pergroup` scenario.
- **group_sizes** (`List[int]`): **Optional**. The default value is `None`. Number of elements in the corresponding dimension that can use a single value from `pertoken_scale` (referred to as $x1Scale$ in the formula) and `dequant_scale` (referred to as $x2Scale$ in the formula) for dequantization. `group_sizes` is defined as [groupSizeM, groupSizeN, groupSizeK]. groupSizeM, groupSizeN, and groupSizeK indicate the number of elements along each dimension that a single dequantization factor applies to. Automatic inference of parameters is supported. If one or more of the parameters groupSizeM, groupSizeN, or groupSizeK decomposed from the calculation formula are set to 0, the operator will automatically infer the corresponding values. The inference principle is: assuming groupSizeM = 0, it means the quantization grouping in the m direction is inferred by the API, with the inference formula groupSizeM = m / scaleM (m must be divisible by scaleM), where m corresponds to the m in the shape of `x1`, and scaleM corresponds to the m in the shape of `x1Scale`.

    <!-- npu="910b" id15 -->
    - Atlas A2 products: **This parameter is not supported currently.**
    <!-- end id15 -->

- **`y_dtype`** (`int`): **Optional**. The default value is `None`. Output data type. Valid values: 5 indicates `torch.float16`, 6 indicates `torch.float32`, and 15 indicates `torch.bfloat16`.

    <!-- npu="910b" id16 -->
    - Atlas A2 products: **This parameter is not supported currently.**
    <!-- end id16 -->

- **`x1_dtype`** (`torch.dtype` or `int`): **Optional**. Default value is `None`, represents the data type of the input. When the data type of `x1` is `torch_npu.hifloat8`, set `x1_dtype` to `torch_npu.hifloat8`. When the data type is `torch_npu.float4_e2m1fn_x2`, set `x1_dtype` to `torch_npu.float4_e2m1fn_x2`.

    <!-- npu="910b" id17 -->
    - Atlas A2 products: **This parameter is not supported currently.**
    <!-- end id17 -->

- **`x2_dtype`** (`torch.dtype` or `int`): **Optional**. The default value is `None`, represents the data type of the input. When the data type of `x2` is `torch_npu.hifloat8`, set `x2_dtype` to `torch_npu.hifloat8`. When the data type is `torch_npu.float4_e2m1fn_x2`, set `x2_dtype` to `torch_npu.float4_e2m1fn_x2`.

    <!-- npu="910b" id18 -->
    - Atlas A2 products: **This parameter is not supported currently.**
    <!-- end id18 -->

- **`dequant_scale_dtype`** (`torch.dtype` or `int`): **Optional**. Default value is `None`, represents the input data type. When the `dequant_scale` data type is `torch.float8_e8m0fnu`, it is necessary to input the `torch.float8_e8m0fnu` type.

    <!-- npu="910b" id19 -->
    - Atlas A2 products: **This parameter is not supported currently.**
    <!-- end id19 -->

- **`pertoken_scale_dtype`** (`torch.dtype` or `int`): **Optional**. The default value is `None`, representing the input data type. When the data type of `pertoken_scale` is `torch.float8_e8m0fnu`, `torch.float8_e8m0fnu` type must be provided.

    <!-- npu="910b" id20 -->
    - Atlas A2 products: **This parameter is not supported currently.**
    <!-- end id20 -->

- **`comm_quant_mode`** (`int`): **Optional**. The default value is `0`. Quantization mode for low-bit communication. The value is 0 or 1. When dynamic quantization low-bit communication is required, the value must be 1.

    <!-- npu="910b" id21 -->
    - Atlas A2 products: **This parameter is not supported currently.**
    <!-- end id21 -->

- **`comm_mode`** (`str`): **Optional**. Communication engine mode. The default value is `None`.

    <!-- npu="910b" id22 -->
    - Atlas A2 products: The values `None` and `ai_cpu` are supported, and both use AICPU communication.
    <!-- end id22 -->
    <!-- npu="950" id23 -->
    - Ascend 950PR&950DT products: The values `None`, `ai_cpu`, and `ccu` are supported. `ai_cpu` and `ccu` directly specify AICPU and CCU communication; `None` uses AICPU communication by default.
    <!-- end id23 -->

## Return Values

`Tensor`

Output tensor. In non-quantized and fake-quantized scenarios, the data type is consistent with `x1`. In fully quantized scenarios, the data type depends on the input combination and supports `torch.float16`, `torch.bfloat16`, and `torch.float32`; for specific combinations, see the constraints description. The 0th dimension of the shape is consistent with the 0th dimension of `x1`. If `x1` is 2-dimensional, the 1st dimension of the shape is consistent with the 1st dimension of `x2`. If `x1` is 3-dimensional, the 1st dimension of the shape is consistent with the 1st dimension of `x1`, and the 2nd dimension of the shape is consistent with the 1st dimension of `x2`.

## Constraints

- This API can be used in inference scenarios.
- This fused operator is disabled in incremental quantization scenarios and enabled in full quantization scenarios.

  <!-- npu="910b" id24 -->
  - Atlas A2 products: host CPU+TS communication is supported.
  <!-- end id24 -->
  <!-- npu="950" id25 -->
  - Ascend 950PR&950DT products: CCU and AICPU communication are supported. CCU supports only intra-node UB domain interconnection, while AICPU supports inter-node UB domain interconnection.
  <!-- end id25 -->

- This API supports single-operator mode and TorchAir graph mode.
- Input `x1` can be 2D or 3D, and `x2` must be 2D, with \(b, s, k\)/\(m, k\), \(k, n\), respectively. The k-axis meets the mm operator parameter requirement, and the k-axis is equal. `bias` currently only supports one dimension, and its dimension size is the same as the last dimension of `output`. The shape of `x3` is the same as the shape of `output`.
- Transposed input is not supported for `x1`. If `x2` is transposed, the size of its first dimension must match the last dimension of `x1`, satisfying the requirements of the MatMul operation.
- The value range of $k$ in `antiquant_group_size` is identical to that in the MatMul operation, `[1, 65535]`. `INT_MAX` must be greater than $(k-1)$.

<!-- npu="910b" id26 -->
- Atlas A2 products:
  - The data type can be `torch.bfloat16`.
  - Empty tensors are not supported for `x1` and `x2`.
  - Configurations of 1, 2, 4, and 8 ranks are supported. Only all-mesh networking over HCCS links is supported.
  - The shapes of `comm_quant_scale_1` and `comm_quant_scale_2` should remain consistent, their `dtype` should match the output dtype, and they are supported only in full quantization scenarios.
<!-- end id26 -->
<!-- npu="950" id27 -->
- Ascend 950PR&950DT products:
  - Non-quantization scenarios: The scenario where k is 0 is supported, and the output is bias + x3. bs/m/n of 0 is supported; in this case, the output passed in must also be an empty tensor. In this scenario, kernel computation is skipped and the result is returned directly.
  - Full quantization scenarios: Empty tensors are not supported.
  - Fake-quantization scenarios: Only empty tensors whose k axis is 0 are supported.
  - Only 1, 2, 4, 8, 16, 32, and 64 ranks are supported. In CCU mode, 1 rank is not supported.
<!-- end id27 -->
- Non-quantization scenarios: The values of b*s, m, k, and n must not exceed 2147483647 (INT32_MAX).
- Full quantization scenarios: The value range of $m$ is [1, 2147483647], and the size of the last dimension for `x1` and `x2` is [1, 65535]. Therefore, the value range of $k$ is [1, 65535]. The value of $n$ can be greater than 65535 only when `x2` with shape `[n, k]` is transposed.
- Fake-quantization scenarios: The value range of $m$ is [1, 2147483647], and the value range of $k$ and $n$ is [1, 65535].
- The computation-communication fusion MC2 operators within a single model support only the same communication domain.

<!-- npu="910b" id28 -->
- Atlas A2 products: the communication-computation fusion operators in a model (AllGatherMatmul, MatmulReduceScatter, and MatmulAllReduce) support only the same communication domain.
<!-- end id28 -->
- In long-sequence scenarios, memory insufficiency or calculation timeout errors can occur as the size of $b/s$ or $m$ increases.
- The data type varies in different scenarios.

    **Table 1** Non-quantization scenarios

    | x1 | x2 | bias | x3 | output | antiquant_scale | antiquant_offset | dequant_scale | comm_quant_scale_1 | comm_quant_scale_2 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float16` | None | None | None | None | None |
    | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | None | None | None | None | None |

    <!-- npu="910b" id29 -->
    **Table 2** Fake quantization scenarios (for Atlas A2 products)

    | x1 | x2 | bias | x3 | output | antiquant_scale | antiquant_offset | dequant_scale | comm_quant_scale_1 | comm_quant_scale_2 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `torch.float16` | `torch.int8` | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float16` | None | None | None |
    | `torch.bfloat16` | `torch.int8` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | None | None | None |
    <!-- end id29 -->

    <!-- npu="950" id30 -->
    **Table 3** Fake quantization scenarios (for Ascend 950PR&950DT products)

    | x1 | x2 | bias | x3 | output | antiquant_scale | antiquant_offset | dequant_scale | comm_quant_scale_1 | comm_quant_scale_2 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `torch.float16` | `torch_npu.hifloat8`/`torch.float8_e4m3fn` | `torch.float16` | `torch.float16` | `torch.float16` | `torch.float16` | None | None | None | None |
    | `torch.bfloat16` | `torch_npu.hifloat8`/`torch.float8_e4m3fn` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | `torch.bfloat16` | None | None | None | None |
    <!-- end id30 -->

    <!-- npu="910b" id31 -->
    **Table 4** Full quantification scenario (for Atlas A2 products)

    | x1 | x2 | bias | x3 | output | antiquant_scale | antiquant_offset | dequant_scale | pertoken_scale | comm_quant_scale_1 | comm_quant_scale_2 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `torch.int8` | `torch.int8` | `torch.int32` | `torch.float16` | `torch.float16` | None | None | `torch.uint64`/`torch.int64` | None | None/`torch.float16` | None/`torch.float16` |
    | `torch.int8` | `torch.int8` | `torch.int32` | `torch.bfloat16` | `torch.bfloat16` | None | None | `torch.bfloat16` | None | None/`torch.bfloat16` | None/`torch.bfloat16` |
    <!-- end id31 -->

    <!-- npu="950" id32 -->
    **Table 5** Fully quantized scenarios (for Ascend 950PR&950DT products)

    | x1 | x2 | bias | x3 | output | antiquant_scale | antiquant_offset | dequant_scale | pertoken_scale | comm_quant_scale_1 | comm_quant_scale_2 |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `torch.int8` | `torch.int8` | `torch.int32` | `torch.float16` | `torch.float16` | None | None | `torch.float32` | `torch.float32` | None/`torch.float16` | None/`torch.float16` |
    | `torch.int8` | `torch.int8` | `torch.int32` | `torch.bfloat16` | `torch.bfloat16` | None | None | `torch.bfloat16` | `torch.float32` | None/`torch.bfloat16` | None/`torch.bfloat16` |
    | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float32` | `torch.float32`/`torch.float16`/`torch.bfloat16` | `torch.float32`/`torch.float16`/`torch.bfloat16` | None | None | `torch.float32` | `torch.float32` | None | None |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.float32` | `torch.float32`/`torch.float16`/`torch.bfloat16` | `torch.float32`/`torch.float16`/`torch.bfloat16` | None | None | `torch.float32` | `torch.float32` | None | None |
    | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float8_e4m3fn`/`torch.float8_e5m2` | `torch.float32` | `torch.float32`/`torch.float16`/`torch.bfloat16` | `torch.float32`/`torch.float16`/`torch.bfloat16` | None | None | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | None |
    | `torch_npu.hifloat8` | `torch_npu.hifloat8` | `torch.float32` | `torch.float32`/`torch.float16`/`torch.bfloat16` | `torch.float32`/`torch.float16`/`torch.bfloat16` | None | None | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | None |
    | `torch_npu.float4_e2m1fn_x2` | `torch_npu.float4_e2m1fn_x2` | `torch.float32` | `torch.float32`/`torch.float16`/`torch.bfloat16` | `torch.float32`/`torch.float16`/`torch.bfloat16` | None | None | `torch.float8_e8m0fnu` | `torch.float8_e8m0fnu` | None | None |

    > [!NOTE]
    > Fully quantized scenario: If `dequant_scale` needs to be passed in as `torch.float32` type, before calling `torch_npu.npu_mm_all_reduce_base`, it is necessary to process `dequant_scale` into `torch.int64` type through the `torch_npu.npu_trans_quant_param` API (for the processing method, see the corresponding API usage instructions).
    <!-- end id32 -->

- In the fully quantized scenario, the dtype and shape value relationships of `x1`, `x2`, `dequant_scale`, `pertoken_scale`, and groupSize under different quantization scenarios are shown in the following table.

    | Quantization Type | x1 | x2 | dequant_scale | pertoken_scale | [groupSizeM,groupSizeN,groupSizeK] | Constraint |
    | --- | --- | --- | --- | --- | --- | --- |
    | per-block quantization | (b,s,k) | (k,n)/(n,k) | (ceilDiv(k,128),ceilDiv(n,128))/(ceilDiv(n,128),ceilDiv(k,128)) | (b,ceilDiv(s,128),ceilDiv(k,128)) | [128,128,128] | - |
    | perblock quantization | (m,k) | (k,n)/(n,k) | (ceilDiv(k,128),ceilDiv(n,128))/(ceilDiv(n,128),ceilDiv(k,128)) | (ceilDiv(m,128),ceilDiv(k,128)) | [128,128,128] | - |
    | MXFP quantization | (b,s,k) | (n,k) | (n,ceilDiv(k,64),2) | (s,ceilDiv(k,64),2) | [1,1,32] | When the `x1` and `x2` input types are `torch_npu.float4_e2m1fn_x2`, ceilDiv(k, 32) must be an even number. |
    | MXFP quantization | (m,k) | (n,k) | (n,ceilDiv(k,64),2) | (m,ceilDiv(k,64),2) | [1,1,32] | When the `x1` and `x2` input types are `torch_npu.float4_e2m1fn_x2`, ceilDiv(k, 32) must be an even number. |

## Example

- Single-operator call

    ```python
    # Bind each rank to the corresponding NPU, initialize the HCCL communication group, and then perform AllReduce on the matrix multiplication results of this card.
    import torch
    import torch_npu
    import torch.distributed as dist
    import torch.multiprocessing as mp
    def run_mm_all_reduce_base(rank, world_size, master_ip, master_port, x1_shape, x2_shape, dtype):
        torch_npu.npu.set_device(rank)
        init_method = 'tcp://' + master_ip + ':' + master_port
        dist.init_process_group(backend="hccl", rank=rank, world_size=world_size, init_method=init_method)
        from torch.distributed.distributed_c10d import _get_default_group
        default_pg = _get_default_group()
        if torch.__version__ > '2.0.1':
            hcom_info = default_pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        else:
            hcom_info = default_pg.get_hccl_comm_name(rank)

        input_ = torch.randn(x1_shape, dtype=dtype).npu()
        weight = torch.randn(x2_shape, dtype=dtype).npu()
        output = torch_npu.npu_mm_all_reduce_base(input_, weight, hcom_info, reduce_op='sum')
        print("output: ", output)

    if __name__ == "__main__":
        worksize = 8
        master_ip = '127.0.0.1'
        master_port = '50001'
        x1_shape = [128, 512]
        x2_shape = [512, 64]
        dtype = torch.float16

        mp.spawn(run_mm_all_reduce_base, args=(worksize, master_ip, master_port, x1_shape, x2_shape, dtype), nprocs=worksize)
    ```

- Graph mode call

  When the `graph_type` of the helper function `define_model` is set to `1`, it uses static shapes and online compilation. When set to `2`, it uses ACLNN graph input that supports dynamic shapes. In this example, `op_type` is used to choose among three matrix multiplication scenarios: `a16w16`, `a16w8`, and `a8w8`.

    Call examples for the NZ data layout in non-quantization, fake-quantization, and full quantization scenarios:

    ```python
    import torch
    import torch_npu
    import torch.distributed as dist
    import torch.multiprocessing as mp
    import numpy as np
    class MM_ALLREDUCE_GRAPH_Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, hcom, reduce_op, bias, antiquant_scale, antiquant_offset, x3, dequant_scale):
            output_npu = torch_npu.npu_mm_all_reduce_base(x1=x1,
                                                          x2=x2,
                                                          hcom=hcom,
                                                          reduce_op=reduce_op,
                                                          bias=bias,
                                                          antiquant_scale=antiquant_scale,
                                                          antiquant_offset=antiquant_offset,
                                                          x3=x3,
                                                          dequant_scale=dequant_scale
                                                          )
            return output_npu

    class MM_ALLREDUCE_A8W8_GRAPH_Model(MM_ALLREDUCE_GRAPH_Model):
        def __init__(self):
            super().__init__()
        def forward(self, x1, x2, hcom, reduce_op, bias, antiquant_scale, antiquant_offset, x3, dequant_scale):
            output_npu = torch_npu.npu_mm_all_reduce_base(x1=x1,
                                                          x2=x2.t(),
                                                          hcom=hcom,
                                                          reduce_op=reduce_op,
                                                          bias=bias,
                                                          antiquant_scale=antiquant_scale,
                                                          antiquant_offset=antiquant_offset,
                                                          x3=x3,
                                                          dequant_scale=dequant_scale
                                                          )
            return output_npu

    def define_model(model, graph_type):
        import torchair
        if graph_type == 1:  # Traditional graph input mode, static shape + online compilation
            npu_backend = torchair.get_npu_backend(compiler_config=None)
            model = torch.compile(model, backend=npu_backend, dynamic=False)
        elif graph_type == 2:  # ACLNN graph input mode, dynamic shape + binary file.
            npu_backend = torchair.get_npu_backend(compiler_config=None)
            model = torch.compile(model, backend=npu_backend, dynamic=True)
        else:
            print("Error type")
        return model

    def get_graph(input, weight, hcom_info, dequant_scale, bias, antiquant_scale, antiquant_offset, x3):
        model = MM_ALLREDUCE_A8W8_GRAPH_Model()
        model = define_model(model, 2)
        output = model(x1=input, x2=weight, hcom=hcom_info, reduce_op="sum", bias=bias, antiquant_scale=antiquant_scale,
                       antiquant_offset=antiquant_offset, x3=x3, dequant_scale=dequant_scale)
        return output

    def run_mc2_a16w16(x1_shape, x2_shape, hcom_info):
        np_input = np.random.uniform(float(-3), float(3), size=x1_shape).astype(np.float16)
        np_weight = np.random.uniform(float(-3), float(3), size=x2_shape).astype(np.float16)
        input = torch.tensor(np_input).npu()
        weight = torch.tensor(np_weight).npu()
        output_a16w16 = get_graph(input, weight, hcom_info, None, None, None, None, None)
        return output_a16w16

    def run_mc2_a8w8(x1_shape, x2_shape, hcom_info):
        np_input = np.random.uniform(float(-3), float(3), size=x1_shape).astype(np.int8)
        np_weight = np.random.uniform(float(-3), float(3), size=x2_shape).astype(np.int8)
        input = torch.tensor(np_input).npu()
        weight = torch.tensor(np_weight).npu()
        # weight_nz = torch_npu.npu_format_cast(weight.contiguous(), 29)
        dequant_scale = torch.randn(x2_shape[0], dtype=torch.float32).uniform_(float(-10), float(10)).npu()
        dequant_scale = torch_npu.npu_trans_quant_param(dequant_scale)
        output_a8w8 = get_graph(input, weight, hcom_info, dequant_scale, None, None, None, None)
        return output_a8w8

    def run_mc2_a16w8(x1_shape, x2_shape, hcom_info):
        np_input = np.random.uniform(float(-3), float(3), size=x1_shape).astype(np.float16)
        np_weight = np.random.uniform(float(-3), float(3), size=x2_shape).astype(np.int8)
        input = torch.tensor(np_input).npu()
        weight = torch.tensor(np_weight).npu()
        # weight_nz = torch_npu.npu_format_cast(weight.contiguous(), 29)
        antiquant_scale = torch.randn(x2_shape[0], dtype=torch.float16).uniform_(float(-1), float(1)).npu()
        antiquant_offset = torch.ones(x2_shape[0], dtype=torch.float16).npu()
        output_a16w8 = get_graph(input, weight, hcom_info, None, None, antiquant_scale, antiquant_offset, None)
        return output_a16w8

    def run_mm_all_reduce_base(rank, world_size, master_ip, master_port, x1_shape, x2_shape, op_type):
        torch_npu.npu.set_device(rank)
        init_method = 'tcp://' + master_ip + ':' + master_port
        dist.init_process_group(backend="hccl", rank=rank, world_size=world_size, init_method=init_method)
        from torch.distributed.distributed_c10d import _get_default_group
        default_pg = _get_default_group()
        if torch.__version__ > '2.0.1':
            hcom_info = default_pg._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        else:
            hcom_info = default_pg.get_hccl_comm_name(rank)
        output = None
        # Non-quantization call
        if op_type == "a16w16":
            output = run_mc2_a16w16(x1_shape, x2_shape, hcom_info)
        # Fake-quantization call
        if op_type == "a16w8":
            output = run_mc2_a16w8(x1_shape, x2_shape, hcom_info)
        # Full-quantization call
        if op_type == "a8w8":
            output = run_mc2_a8w8(x1_shape, x2_shape, hcom_info)
        print("output:", output)
    if __name__ == "__main__":
        worksize = 2
        master_ip = '127.0.0.1'
        master_port = '50001'
        x1_shape = [1280, 5120]
        x2_shape = [640, 5120]
        op_type = "a16w16"
        mp.spawn(run_mm_all_reduce_base, args=(worksize, master_ip, master_port, x1_shape, x2_shape, op_type), nprocs=worksize)
    ```
