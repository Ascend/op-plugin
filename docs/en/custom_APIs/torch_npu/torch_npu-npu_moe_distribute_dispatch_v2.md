# torch_npu.npu_moe_distribute_dispatch_v2

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->

## Function

- **API function**: Must be used together with [torch_npu.npu_moe_distribute_combine_v2](torch_npu-npu_moe_distribute_combine_v2.md) or [torch_npu.npu_moe_distribute_combine_add_rms_norm](torch_npu-npu_moe_distribute_combine_add_rms_norm.md) to implement token dispatch_v2 and combine_v2 in parallel MoE deployment.
    - Dynamic quantization scenarios are supported. Token data is first quantized (optional), then alltoallv communication is performed in the Expert Parallelism (EP) domain, and finally allgatherv communication is performed in the Tensor Parallelism (TP) domain (optional).
    - Special expert scenarios are supported (zero experts, copy experts, and constant experts).

- Description:
    - The return value `expand_idx` of shape `(BS * K,)` in npu_moe_distribute_dispatch is replaced by `assist_info_for_combine` of shape `(A * 128,)` to carry more detailed token information and help torch_npu.npu_moe_distribute_combine_v2 efficiently perform synchronization across all ranks.
    - The input parameter `comm_alg` is added to replace the HCCL_INTRA_PCIE_ENABLE and HCCL_INTRA_ROCE_ENABLE environment variables.

- **Formulas**:
    - Quantization scenarios:
        - If `quant_mode` is 0 (non-quantization):

            $$
            quant\_out = x
            $$

            $$
            alltoall\_x\_out = alltoallv(quant\_out)
            $$

            $$
            expand\_x =
            \begin{cases}
            allgatherv(alltoall\_x\_out), & with TP communication domain \\
            alltoall\_x\_out, & without TP communication domain
            \end{cases}
            $$

        - If `quant_mode` is 1 (static quantization):

            $$
            quant\_out = Cast(CastToFp32(x) \times scales, dstType)
            $$

            $$
            alltoall\_x\_out = alltoallv(quant\_out)
            $$

            $$
            expand\_x =
            \begin{cases}
            allgatherv(alltoall\_x\_out), & with TP communication domain \\
            alltoall\_x\_out, & without TP communication domain
            \end{cases}
            $$

        - When `quant_mode` is set to 2 (dynamic quantization scenario):

            $$
            x\_fp32 = CastToFp32(x) \times scales
            $$

            $$
            dynamic\_scales\_value = dst\_type\_max / Max(Abs(x\_fp32))
            $$

            $$
            quant\_out = Cast(x\_fp32 \times dynamic\_scales\_value, dstType)
            $$

            $$
            alltoall\_x\_out = alltoallv(quant\_out)
            $$

            $$
            alltoall\_dynamic\_scales\_out = alltoallv(1.0 / dynamic\_scales)
            $$

            $$
            expand\_x =
            \begin{cases}
            allgatherv(alltoall\_x\_out), & with TP communication domain \\
            alltoall\_x\_out, & without TP communication domain
            \end{cases}
            $$

            $$
            dynamic\_scales =
            \begin{cases}
            allgatherv(alltoall\_dynamic\_scales\_out), & with TP communication domain \\
            alltoall\_dynamic\_scales\_out, & without TP communication domain
            \end{cases}
            $$

        - If `quant_mode` is 3 (pergroup quantization):

            $$
            x\_fp32 = CastToFp32(x) \times scales
            $$

            $$
            dynamic\_scales\_value = dst\_type\_max / Max(Abs(x\_fp32))
            $$

            $$
            quant\_out = Cast(x\_fp32 \times dynamic\_scales\_value, dstType)
            $$

            $$
            alltoall\_x\_out = alltoallv(quant\_out)
            $$

            $$
            alltoall\_dynamic\_scales\_out = alltoallv(1.0 / dynamic\_scales)
            $$

            $$
            expand\_x =
            \begin{cases}
            allgatherv(alltoall\_x\_out), & with TP communication domain \\
            alltoall\_x\_out, & without TP communication domain
            \end{cases}
            $$

            $$
            dynamic\_scales =
            \begin{cases}
            allgatherv(alltoall\_dynamic\_scales\_out), & with TP communication domain \\
            alltoall\_dynamic\_scales\_out, & without TP communication domain
            \end{cases}
            $$

        - If `quant_mode` is 4 (mxfp quantization):

            $$
            shared\_exp = floor(log_2(max(x))) - emax
            $$

            $$
            dynamic\_scales\_value = 2^{shared\_exp}
            $$

            $$
            quant\_out = Cast(x / dynamic\_scales\_value, dstType)
            $$

            $$
            alltoall\_x\_out = alltoallv(quant\_out)
            $$

            $$
            alltoall\_dynamic\_scales\_out = alltoallv(1.0 / dynamic\_scales)
            $$

            $$
            expand\_x =
            \begin{cases}
            allgatherv(alltoall\_x\_out), & with TP communication domain \\
            alltoall\_x\_out, & without TP communication domain
            \end{cases}
            $$

            $$
            dynamic\_scales =
            \begin{cases}
            allgatherv(alltoall\_dynamic\_scales\_out), & with TP communication domain \\
            alltoall\_dynamic\_scales\_out, & without TP communication domain
            \end{cases}
            $$

        - If `quant_mode` is 5 (mxfp8 quantization clip implementation):

            $$
            max\_abs = max(abs(x))
            $$

            $$
            max\_abs\_clamp = max(max\_abs, 10^{-4})
            $$

            $$
            shared\_exp = ceil(log_2(max\_abs\_clamp / fp8\_max))
            $$

            $$
            dynamic\_scales\_value = 2^{shared\_exp}
            $$

            $$
            quant\_out = CastToFp8(x / dynamic\_scales\_value)
            $$

            $$
            alltoall\_x\_out = alltoallv(quant\_out)
            $$

            $$
            alltoall\_dynamic\_scales\_out = alltoallv(1.0 / dynamic\_scales)
            $$

            $$
            expand\_x =
            \begin{cases}
            allgatherv(alltoall\_x\_out), & with TP communication domain \\
            alltoall\_x\_out, & without TP communication domain
            \end{cases}
            $$

            $$
            dynamic\_scales =
            \begin{cases}
            allgatherv(alltoall\_dynamic\_scales\_out), & with TP communication domain \\
            alltoall\_dynamic\_scales\_out, & without TP communication domain
            \end{cases}
            $$

    - Special expert scenarios:

        Zero expert scenario (`zero_expert_num ≠ 0`):

        $$
        Moe(ori\_x)=0
        $$

        Copy expert scenario (`copy_expert_num ≠ 0`):

        $$
        Moe(ori\_x)=ori\_x
        $$

        Constant expert scenario (`const_expert_num ≠ 0`):

        $$
        Moe(ori\_x)=const\_expert\_alpha\_1*ori\_x+const\_expert\_alpha\_2*const\_expert\_v
        $$

        For details about the `ori_x`, `const_expert_alpha_1`, `const_expert_alpha_2`, and `const_expert_v` parameters, see the [torch_npu.npu_moe_distribute_combine_v2](torch_npu-npu_moe_distribute_combine_v2.md) documentation.

## Prototype

```python
torch_npu.npu_moe_distribute_dispatch_v2(x, expert_ids, group_ep, ep_world_size, ep_rank_id, moe_expert_num, *, scales=None, x_active_mask=None, expert_scales=None, elastic_info=None, performance_info=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, quant_mode=0, global_bs=0, expert_token_nums_type=1, comm_alg="", zero_expert_num=0, copy_expert_num=0, const_expert_num=0, y_dtype=None, x_dtype=None, scales_dtype=None) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)
```

## Parameters

- **`x`** (`Tensor`): **Required**. Token data used for computation and dispatched to other ranks based on `expert_ids`. This parameter must be 2D with shape `(BS, H)`, indicating that there are `BS` tokens. The data type can be `torch.bfloat16` or `torch.float16`. The data layout can be ND. Non-contiguous tensors are supported.

    <!-- npu="910b" id4 -->
    - Atlas A2 products: `torch.int32` is additionally supported. Each `torch.int32` element serves as a packing carrier for eight `torch_npu.int4` values and is passed through bitwise inside the operator.
    <!-- end id4 -->
    <!-- npu="950" id73 -->
    - Ascend 950DT products: additionally supports `torch_npu.hifloat8`, `torch.float8_e4m3fn`, `torch.float8_e5m2`, `torch_npu.float4_e2m1fn_x2`, and `torch_npu.float4_e1m2fn_x2`.
    <!-- end id73 -->

- **expert\_ids**(`Tensor`): **Required**. Top K expert indexes per token, determining which experts each token should be sent to. Requirement is a 2D tensor, shape \(BS, K\). The data type can be `torch.int32`, data layout $ND$, supports non-contiguous tensor. Corresponds to the `expert_ids` input of [torch\_npu.npu\_moe\_distribute\_combine\_v2](torch_npu-npu_moe_distribute_combine_v2.md). The value range for the regular expert index is \[0, moe\_expert\_num\), and K indices in the same row cannot be duplicated.

    <!-- npu="950,A3" id80 -->
    - Atlas A3 products, Ascend 950DT products: For special experts, the index ranges for zero experts, copy experts, and constant experts are specified in the descriptions of `zero_expert_num`, `copy_expert_num`, and `const_expert_num`, respectively.
    <!-- end id80 -->
- **group_ep** (`str`): **Required**. The communication domain name for EP, the communication domain for expert parallelism. The string length range is [1, 128). When TP domain communication is used, the value cannot be the same as `group_tp`.
- **`ep_world_size`** (`int`): **Required**. Size of the EP communication domain.

    <!-- npu="910b" id5 -->
    - Atlas A2 products: The value ranges are as follows:
        - When `comm_alg` is set to `"fullmesh"`: `2`, `3`, `4`, `5`, `6`, `7`, `8`, `16`, `32`, `64`, `128`, or `256`.
        - When `comm_alg` is set to `"hierarchy"`: `16`, `32`, or `64`.
    <!-- end id5 -->
    <!-- npu="A3" id6 -->
    - Atlas A3 products: value support [2,768].
    <!-- end id6 -->
    <!-- npu="950" id7 -->
    - Ascend 950DT products: The value range is [2, 1024].
    <!-- end id7 -->

- **`ep_rank_id`** (`int`): **Required**. Rank ID of the current rank within the EP communication domain. The value range is [0, `ep_world_size`). The `ep_rank_id` values of all ranks within the same EP communication domain must be unique.
- **`moe_expert_num`** (`int`): **Required**. Number of MoE experts. The condition `moe_expert_num % (ep_world_size - shared_expert_rank_num) = 0` must be satisfied.

    <!-- npu="910b,A3" id76 -->
    - Atlas A2 products and Atlas A3 products: The value range is [1, 1024].
    <!-- end id76 -->
    <!-- npu="950" id74 -->
    - Ascend 950DT products: The value range is [1, 2048].
    <!-- end id74 -->

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`scales`** (`Tensor`): **Optional**. Weights of each expert. For more requirements on the shape in different products or scenarios, see [quant_mode constraints](#quant_mode_constraints).
    - This parameter must be passed when the data type of `x` is `torch.int32`, indicating the scaling parameter corresponding to each input token. This parameter must be 1D with shape `(BS,)`. The data type can be `torch.float32`. The data layout can be ND. Non-contiguous tensors are not supported. This parameter is communicated together with the corresponding tokens.

    <!-- npu="A3,910b" id9 -->
    - Atlas A2 products, Atlas A3 products: non-quantization scenarios do not transmit; dynamic quantization scenes can be passed or not. If the transfer value is a 2D tensor and shared experts are present, the shape is \(shared\_expert\_num + moe\_expert\_num, H\). If no shared experts are available, the shape is \(moe\_expert\_num, H\). The data type can be `torch.float32`, the data layout is $ND$, and non-contiguous tensors are not supported.
    <!-- end id9 -->
    <!-- npu="950" id10 -->
    - Ascend 950DT products: The data type can be `torch.float32` or `torch.float8_e8m0fnu`.
        - When `quant_mode` is 0, `None` or valid data can be passed. When valid data is passed, it must be a 2D tensor whose first dimension is bs and whose second dimension is less than or equal to H.
        - When `quant_mode` is 1, valid data must be passed, with a shape of `(1,)`, `(H,)`, `(shared_expert_num+moe_expert_num, H)`, or `(moe_expert_num, H)`.
        - When `quant_mode` is 2 or 3, `None` or valid data can be passed. When valid data is passed, the shape is `(shared_expert_num+moe_expert_num, H)` or `(moe_expert_num, H)`.
        - When `quant_mode` is 4 or 5, use the default value.
    <!-- end id10 -->

- **`x_active_mask`** (`Tensor`): **Optional**. Controls whether tokens participate in communication.

    <!-- npu="910b" id11 -->
    - Atlas A2 products:
        - When `comm_alg` is set to "fullmesh", this parameter must be 1D with shape `(BS,)`. The data type can be `torch.bool`. The data layout must be ND. Non-contiguous tensors are supported. The value `true` indicates that the corresponding token participates in communication, and all `true` values must precede any `false` values. For example, `{true, false, true}` is an invalid input. By default, all tokens participate in communication. When the `BS` values differ across ranks, all tokens must be valid.
        - When `comm_alg` is set to "hierarchy", it is not supported in this version. Use the default value.
    <!-- end id11 -->
    <!-- npu="950,A3" id12 -->
    - Atlas A3 products, Ascend 950DT products: This parameter must be 1D or 2D. When the input is 1D, the shape is `(BS,)`. When the input is 2D, the shape is `(BS, K)`. The data type can be `torch.bool`. The data layout is $ND$. Non-contiguous tensors are supported. When the input is 1D, the value `true` indicates that the corresponding token participates in communication, and all `true` values must precede any `false` values. For example, `{true, false, true}` is an invalid input. When the input is 2D, the value `true` indicates that the `expert_ids` entry corresponding to the current token participates in communication. If all K `torch.bool` values for a token are `false`, the token does not participate in communication. By default, all tokens participate in communication. When the `BS` values differ across ranks, all tokens must be valid.
    <!-- end id12 -->

- **`expert_scales`** (`Tensor`): **Optional**. Top-K expert weights for each token.

    <!-- npu="910b" id13 -->
    - Atlas A2 products: requires a 2D tensor, shape \(BS, K\), supports data type `torch.float32`, data layout $ND$, supports non-contiguous tensor.
    <!-- end id13 -->
    <!-- npu="A3" id14 -->
    - Atlas A3 products: This parameter is not supported currently. Use the default value.
    <!-- end id14 -->
    <!-- npu="950" id15 -->
    - Ascend 950DT products: supports passing `None` or 2D tensors, with valid data as shape \(BS, K\). The data type can be `torch.float32`, data layout $ND$, supports non-contiguous tensor.
    <!-- end id15 -->

- **`elastic_info`** (`Tensor`): **Optional**. Reserved parameter, currently not used. Retain the default value `None`.
- **`performance_info`** (`Tensor`): **Optional**. Communication wait time of the current rank for data from other ranks, in microseconds (us). The communication time incurred by each operator call is accumulated into this tensor. The operator does not clear the tensor automatically. Therefore, before enabling this tensor to record communication time, you must clear it manually. Passing `None` disables communication-time recording. When a valid tensor is provided, this parameter must be 1D with shape `(ep_world_size,)`. The data type can be `torch.int64`. The data layout must be ND. Non-contiguous tensors are supported.
- **`group_tp`** (`str`): **Optional**. TP communication domain name, that is, the communication domain for tensor parallelism. This parameter is required if TP domain communication exists. If there is no TP domain communication, use the default value "".

    <!-- npu="910b" id16 -->
    - Atlas A2 products: In eager mode, use the default value. In graph mode, the value must be identical to that of `group_ep`.
    <!-- end id16 -->
    <!-- npu="A3" id17 -->
    - Atlas A3 products: The string length value range is [0, 128). The value of this parameter must differ from `group_ep`. An empty value is supported only when there is no TP domain.
    <!-- end id17 -->
    <!-- npu="950" id18 -->
    - Ascend 950DT products: TP domain communication is not supported. Use the default input.
    <!-- end id18 -->

- **`tp_world_size`** (`int`): **Optional**. Size of the TP communication domain. This parameter is required only when TP domain communication is involved.

    <!-- npu="910b" id19 -->
    - Atlas A2 products: TP domain communication is not supported. Use the default value `0`.
    <!-- end id19 -->
    <!-- npu="A3" id20 -->
    - Atlas A3 products: When TP domain communication is involved, the value range is [0, 2]. The values `0` and `1` indicate that there is no TP domain communication, and the value `2` indicates that there is TP domain communication.
    <!-- end id20 -->
    <!-- npu="950" id21 -->
    - Ascend 950DT products: TP domain communication is not supported. Use the default value `0`.
    <!-- end id21 -->

- **`tp_rank_id`** (`int`): **Optional**. Rank ID of the current rank within the TP communication domain. This parameter is required only when TP domain communication is involved.

    <!-- npu="910b" id22 -->
    - Atlas A2 products: TP domain communication is not supported. Use the default value.
    <!-- end id22 -->
    <!-- npu="A3" id23 -->
    - Atlas A3 products: When TP domain communication is involved, the value range is [0, 1]. The default value is `0`, and the `tp_rank_id` values of all ranks within the same TP communication domain must be unique. If there is no TP domain communication, pass `0`.
    <!-- end id23 -->
    <!-- npu="950" id24 -->
    - Ascend 950DT products: TP domain communication is not supported. Use the default value `0`.
    <!-- end id24 -->

- **`expert_shard_type`** (`int`): **Optional**. Layout type of shared-expert ranks.

    <!-- npu="910b" id25 -->
    - Atlas A2 products: This parameter is not supported currently. Use the default value.
    <!-- end id25 -->
    <!-- npu="950,A3" id26 -->
    - Atlas A3 products and Ascend 950DT products: Currently, only `0` is supported, indicating that shared-expert ranks are placed before MoE expert ranks.
    <!-- end id26 -->

- **`shared_expert_num`** (`int`): **Optional**. Number of shared experts, where a shared expert can be replicated and deployed across multiple ranks.

    <!-- npu="910b" id27 -->
    - Atlas A2 products: This parameter is not supported currently. Use the default value.
    <!-- end id27 -->
    <!-- npu="950,A3" id28 -->
    - Atlas A3 products and Ascend 950DT products: Valid values are \[0, 4\], where `0` indicates no shared expert and the default value is `1`.
    <!-- end id28 -->

- **`shared_expert_rank_num`** (`int`): **Optional**. Number of shared-expert ranks.

    <!-- npu="910b" id29 -->
    - Atlas A2 products: Expert sharing is not supported. Retain the default value.
    <!-- end id29 -->
    <!-- npu="950,A3" id30 -->
    - Atlas A3 products, Ascend 950DT products: The value range is [0, ep_world_size). A value of 0 indicates that there is no shared expert; a non-zero value requires `shared_expert_rank_num % shared_expert_num = 0`.
    <!-- end id30 -->

- **`quant_mode`** (`int`): **Optional**. Quantization mode.

    <!-- npu="A3,910b" id31 -->
    - Atlas A2 products, Atlas A3 products: 0 indicates non-quantization (default), and 2 indicates dynamic quantization. When `quant_mode` is 2, `dynamic_scales` is not `None`. When `quant_mode` is 0, `dynamic_scales` is `None`. When the data type of `x` is `torch.int32`, only the value 0 is supported, and `dynamic_scales` is not `None`.
    <!-- end id31 -->
    <!-- npu="950" id32 -->
    - Ascend 950DT products: 0 indicates non-quantization (default), 1 indicates static quantization, 2 indicates dynamic per-token quantization, 3 indicates pergroup quantization, 4 indicates mxfp quantization, and 5 indicates the mxfp quantization clip implementation. When `quant_mode` is 2, 3, 4, or 5, `dynamic_scales` is not `None`. When `quant_mode` is 0 or 1, `dynamic_scales` is `None`.
    <!-- end id32 -->

- **`global_bs`** (`int`): **Optional**. Global batch size within the EP domain. When the BS values of each rank are different, `max_bs*ep_world_size` can be passed, where `max_bs` indicates the maximum BS of a single rank. When the BS values of each rank are the same, the value can be 0 or `BS*ep_world_size`.
- **`expert_token_nums_type`** (`int`): **Optional**. Value type of the output `expert_token_nums`. The value range is [0, 1]. `0` indicates the prefix sum of the numbers of tokens received by each expert, and `1` indicates the number of tokens received by each expert (default).
- **`comm_alg`** (`str`): **Optional**. Communication-optimized memory-layout algorithm. The default value is `""`.

    <!-- npu="910b" id33 -->
    - Atlas A2 products: The current version supports `""`, `"fullmesh"`, and `"hierarchy"`. You are advised to use `"hierarchy"` together with driver version 25.0.RC1.1 or later.
        - `""`: If `HCCL_INTRA_PCIE_ENABLE=1` and `HCCL_INTRA_ROCE_ENABLE=0`, the `"hierarchy"` algorithm is used. Otherwise, the `"fullmesh"` algorithm is used. This mode is not recommended.
        - "fullmesh": Token data is sent directly via RDMA to the top K target expert cards.
        - "hierarchy": Token data is sent twice, first across servers and then within a server. RDMA communication is used only between the same-numbered ranks on different servers, and HCCS communication is used within a server.
    <!-- end id33 -->
    <!-- npu="950,A3" id34 -->
    - Atlas A3 products, Ascend 950DT products: The following values are supported: `""`, `"fullmesh_v1"`, and `"fullmesh_v2"`.
        - "fullmesh_v1": The fullmesh_v2 template is not enabled.
        - "fullmesh\_v2": Enables the fullmesh\_v2 template. The BS values of all ranks must be the same.
        <!-- npu="A3" id76 -->
        - Atlas A3 products:
            - "": Default value. Always uses the fullmesh\_v1 template.
        <!-- end id76 -->
        <!-- npu="950" id77 -->
        - Ascend 950DT products:
            - "": Default value. Uses the fullmesh\_v2 template.
        <!-- end id77 -->
    <!-- end id34 -->

    <!-- npu="950" id81 -->
    - Ascend 950DT products: Starting from CANN 9.3.0, when `comm_alg` is `"hierarchy"`, tokens are first sent to the target server through RoCE and then distributed through the intra-server UB Memory path to the rank where the target expert resides. This parameter must be consistent with that of the paired Combine.
    <!-- end id81 -->

- **`zero_expert_num`** (`int`): **Optional**. Number of zero experts.

    <!-- npu="910b" id35 -->
    - Atlas A2 products: Not supported in the current version. Pass `0`.
    <!-- end id35 -->
    <!-- npu="950,A3" id36 -->
    - Atlas A3 products, Ascend 950DT products: The value range is [0, MAX_INT32), where MAX_INT32 = 2^31 - 1. Valid zero-expert IDs are in the range [moe_expert_num, moe_expert_num+zero_expert_num).
    <!-- end id36 -->

- **`copy_expert_num`** (`int`): **Optional**. Number of copy experts.

    <!-- npu="910b" id37 -->
    - Atlas A2 products: Not supported in the current version. Pass `0`.
    <!-- end id37 -->
    <!-- npu="950,A3" id38 -->
    - Atlas A3 products, Ascend 950DT products: The value range is [0, MAX_INT32), where MAX_INT32 = 2^31 - 1. Valid copy-expert IDs are in the range [moe_expert_num+zero_expert_num, moe_expert_num+zero_expert_num+copy_expert_num).
    <!-- end id38 -->

- **`const_expert_num`** (`int`): **Optional**. Number of constant experts.

    <!-- npu="910b" id39 -->
    - Atlas A2 products: Not supported in the current version. Pass `0`.
    <!-- end id39 -->
    <!-- npu="950,A3" id40 -->
    - Atlas A3 products, Ascend 950DT products: The value range is [0, MAX_INT32), where MAX_INT32 = 2^31 - 1. Valid constant-expert IDs are in the range [moe_expert_num+zero_expert_num+copy_expert_num, moe_expert_num+zero_expert_num+copy_expert_num+const_expert_num).
    <!-- end id40 -->

- **`y_dtype`** (`int`): **Optional**. Data type of the output.

    <!-- npu="A3,910b" id41 -->
    - Atlas A2 products and Atlas A3 products: this parameter is not supported currently.
    <!-- end id41 -->
    <!-- npu="950" id42 -->
    - Ascend 950DT products: This parameter should be specified when `quant_mode` is not 0. If not specified, the default type is `torch.int8`.
    <!-- end id42 -->

- **`x_dtype`** (`int`): **Optional**. Specifies the logical data type of `x`. Defaults to `None`, which means data is interpreted according to `x.dtype`. For types that cannot be represented by native PyTorch tensors, pass the corresponding TorchNPU data type enum through this parameter.
- **`scales_dtype`** (`int`): **Optional**. Specifies the logical data type of `scales`. Defaults to `None`, which means the tensor data type of `scales` is used when `scales` is passed. For types that cannot be represented by native PyTorch tensors, pass the corresponding TorchNPU data type enum through this parameter.

## Return Values

- **expand\_x**(`Tensor`): Token data received by this card, required as a 2D tensor, shape \(max\(tp\_world\_size, 1\) \* A, H\), where A represents the maximum number of tokens that can be received in the EP communication domain. Data layout is $ND$, supporting non-contiguous tensor. Output type depends on `quant_mode` and the `y_dtype` configuration on the applicable product; for specific combinations, see [quant\_mode Related Constraints](#quant_mode_constraints).

    <!-- npu="A3,910b" id43 -->
    - Atlas A2 products, Atlas A3 products: The data type can be `torch.bfloat16`, `torch.float16`, or `torch.int8`.
    <!-- end id43 -->
    <!-- npu="910b" id44 -->
    - Atlas A2 products: `torch.int32` is additionally supported in non-quantization scenarios.
    <!-- end id44 -->
    <!-- npu="950" id45 -->
    - Ascend 950DT products: The data type can be `torch.float16`, `torch.bfloat16`, `torch.int8`, `torch.float8_e5m2`, `torch.float8_e4m3fn`, `torch_npu.hifloat8`, `torch_npu.float4_e2m1fn_x2`, or `torch_npu.float4_e1m2fn_x2`.
    <!-- end id45 -->

- **`dynamic_scales`** (`Tensor`): Dynamically quantized parameters obtained through computation, or scaling parameters communicated together with tokens whose data type is `torch.int32`. This output is available only when `quant_mode` is not 0 or 1. When the data type of `x` is `torch.int32` and `quant_mode` is 0, this output is available, and the first several elements corresponding to the actually received token count are valid. The data layout can be ND. Non-contiguous tensors are supported.

    <!-- npu="A3,910b" id46 -->
    - Atlas A2 products, Atlas A3 products: requires 1-dimensional tensors, shape \(A, \), the data type can be `torch.float32`.
    <!-- end id46 -->
    <!-- npu="950" id47 -->
    - Ascend 950DT products: The data type can be `torch.float32` or `torch.float8_e8m0fnu`. For details about the shape requirements in different scenarios, see [quant_mode constraints](#quant_mode_constraints):
        - When `quant_mode` is 0, if the input `x` type is `torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`/`torch_npu.hifloat8` and the `expand_x` type is the same as the input `x` type, this parameter must be a 2D tensor whose first dimension is A. Otherwise, no valid value is output.
        - When `quant_mode` is 2, the shape is `(A,)`. When `quant_mode` is 3, the shape is `(A, ceil(H/128))`.
        - When `quant_mode` is 4 or 5, the shape is `(A, ceil(H/32))` and ceil(H/32) % 2 == 0.
    <!-- end id47 -->

- **`assist_info_for_combine`** (`Tensor`): Number of tokens dispatched to the same expert. This parameter must be 1D with shape `(A * 128,)`. The data type can be `torch.int32`. The data layout can be ND. Non-contiguous tensors are supported. This parameter corresponds to the `assist_info_for_combine` input of [torch_npu.npu_moe_distribute_combine_v2](torch_npu-npu_moe_distribute_combine_v2.md).

    <!-- npu="950" id82 -->
    - Ascend 950DT products: When `comm_alg` is `"hierarchy"`, this tensor also contains cross-server token counts and routing assistance information for Combine. This is an extension of the internal layout and does not mean that the caller must allocate additional space after the tensor is returned. Pass the complete output to Combine unchanged.
    <!-- end id82 -->

- **`expert_token_nums`** (`Tensor`): Number of tokens received by each expert on the current rank. It must be 1D with shape `(local_expert_num,)`. The data type can be `torch.int64`. The data layout can be ND. Non-contiguous tensors are supported.
- **`ep_recv_counts`** (`Tensor`): Number of tokens (represented as a prefix sum) received by each rank in the EP communication domain. This parameter must be 1D. The data type can be `torch.int32`. The data layout can be ND. Non-contiguous tensors are supported. This parameter corresponds to the `ep_send_counts` input of [torch_npu.npu_moe_distribute_combine_v2](torch_npu-npu_moe_distribute_combine_v2.md).

    <!-- npu="910b" id48 -->
    - Atlas A2 products: The output length depends on the EP communication algorithm and the number of participating devices. The hierarchical scheme can attach reduction and communication offset information for combine use after token counting. Pass this tensor directly to the `ep_send_counts` API of the matching combine API.
    <!-- end id48 -->
    <!-- npu="950,A3" id49 -->
    - Atlas A3 products, Ascend 950DT products: The shape must be (ep_world_size*max(tp_world_size, 1)*local_expert_num,).
    <!-- end id49 -->

- **`tp_recv_counts`** (`Tensor`): Number of tokens received by each rank in the TP communication domain. This parameter corresponds to the `tp_send_counts` input of [torch_npu.npu_moe_distribute_combine_v2](torch_npu-npu_moe_distribute_combine_v2.md).

    <!-- npu="950,910b" id50 -->
    - Atlas A2 products, Ascend 950DT products: The TP communication domain is not supported, and this output is not available.
    <!-- end id50 -->
    <!-- npu="A3" id51 -->
    - Atlas A3 products: The TP communication domain is supported. This parameter must be 1D with shape `(tp_world_size,)`. The data type can be `torch.int32`. The data layout is ND. Non-contiguous tensors are supported.
    <!-- end id51 -->

- **`expand_scales`** (`Tensor`): Output after the alltoallv operation is performed on `expert_scales` and `x`.

    <!-- npu="910b" id52 -->
    - Atlas A2 products: requires a 1-dimensional tensor, shape \(A, \), data type supported `torch.float32`, data layout $ND$, support for non-contiguous tensor.
    <!-- end id52 -->
    <!-- npu="A3" id53 -->
    - Atlas A3 products: This output is not supported. `None` is returned.
    <!-- end id53 -->
    <!-- npu="950" id54 -->
    - Ascend 950DT products: When a valid `expert_scales` tensor is passed, the API allocates space for this output, including in the default UB Memory mode. This output must be a 1D tensor with shape \(A, \), data type `torch.float32`, and data layout $ND$. Non-contiguous tensors are supported. RoCE hierarchical communication with `comm_alg` set to `"hierarchy"` requires `expert_scales`, so a valid `expand_scales` output is generated in this scenario. Pass this output to Combine according to the `expand_scales` input constraints of Combine; do not omit the Dispatch output on that basis.
    <!-- end id54 -->

## Constraints

- This API can be used in inference scenarios.
<!-- npu="950" id55 -->
- Communication mode constraints:
    - Ascend 950DT products: UB Memory communication is used by default. Starting from CANN 9.3.0, when `comm_alg` is `"hierarchy"`, intra-server UB Memory and inter-server RoCE communication are used.
<!-- end id55 -->

- This API supports single-operator mode and static graph mode, and must be used together with `npu_moe_distribute_combine_v2` or `npu_moe_distribute_combine_add_rms_norm`.
- Element values inside the `assist_info_for_combine`, `ep_recv_counts`, `tp_recv_counts`, and `expand_scales` tensors output by `npu_moe_distribute_dispatch_v2` can vary across different product models, communication algorithms, or software versions. When using this API, pass these tensors directly to the corresponding parameters of `npu_moe_distribute_combine_v2`. Other service logic of the model must not depend on them.
<!-- npu="950" id83 -->
- Ascend 950DT products: The following constraints also apply to RoCE hierarchical communication scenarios:
    - The EP communication domain contains multiple UB communication domains of the same size. Ranks within each domain are numbered consecutively, and the same local rank in each domain has a RoCE link. The number of ranks in each domain is obtained from the communication topology and does not need to be passed to this API. Complete the network and topology configuration before running the API.
    - Use `npu_moe_distribute_combine_v2` for integrated processing. `enable_pre_reduce` belongs only to Combine and is not a Dispatch parameter. Explicitly disabling pre-reduction requires CANN to provide `aclnnMoeDistributeCombineV6` and support for the corresponding scenario.
    - `quant_mode` supports only `0`, `4`, and `5`. For modes `4` and `5`, pass `None` to `scales`. `expert_scales` must be a valid tensor with shape `(BS, K)`. Pass `None` to `elastic_info` and `performance_info`. Shared expert ranks are not supported.
    - The ranges of BS and K are the same as those of `fullmesh_v1`: `0 < BS <= 512` and `0 < K <= 16`. K is also subject to the total number of available experts. When the BS values of ranks are inconsistent, configure the same non-zero capacity `global_bs=ep_world_size*maxBS`, where `maxBS` does not exceed `512`. Dispatch and Combine must use the same topology, capacity, and `comm_alg`.
    - Pass auxiliary outputs such as `assist_info_for_combine` to the paired Combine unchanged. Do not crop, reorder, or reallocate them according to the internal layout. Set `HCCL_BUFFSIZE` before creating the communication domain. The window capacity must satisfy the requirements of both Dispatch and Combine.
<!-- end id83 -->
- The values of the `group_ep`, `ep_world_size`, `moe_expert_num`, `group_tp`, `tp_world_size`, `expert_shard_type`, `shared_expert_num`, `shared_expert_rank_num`, `global_bs`, and `comm_alg` parameters must remain identical across all ranks during the API call. In addition, the values of `group_ep`, `ep_world_size`, `group_tp`, `tp_world_size`, `expert_shard_type`, `global_bs`, and `comm_alg` must also remain identical across different layers in the network and must match the corresponding parameters in [torch_npu.npu_moe_distribute_combine_v2](torch_npu-npu_moe_distribute_combine_v2.md). When this API configures `comm_alg` as `"fullmesh_v1"` or `"fullmesh_v2"` (supported only by Dispatch), the paired Combine API uses the default empty `comm_alg`; this difference is part of the paired use convention.

<!-- npu="A3" id56 -->
- Atlas A3 products: In this scenario, a single rank contains dual dies. Therefore, "this rank" in the parameter description indicates a single die.
<!-- end id56 -->
- moe\_expert\_num + zero\_expert\_num + copy\_expert\_num + const\_expert\_num < MAX\_INT32.
- Variables used in parameter tensor shapes:
    - `A`: Maximum number of tokens that can be received by the current rank. The value range is as follows:
        - For shared experts, let ranks_per_shared_expert = shared_expert_rank_num / shared_expert_num and max_bs = (BS when `global_bs` is 0; otherwise global_bs / ep_world_size). The following must be satisfied: A >= max_bs * ((ep_world_size + ranks_per_shared_expert - 1) / ranks_per_shared_expert).
        - For MoE experts, when `global_bs` is `0`: `A >= BS * ep_world_size * min(local_expert_num, K)`. When `global_bs` is not `0`: `A >= global_bs * min(local_expert_num, K)`.

    - `H`: Hidden layer size.

        <!-- npu="910b" id57 -->
        - Atlas A2 products:
            - When the data type of `x` is `torch.int32`, only `comm_alg` set to "fullmesh" is supported, and the value range of `H` is (0, 5120], which must be a multiple of 32.
            - When `comm_alg` is set to "fullmesh" and the data type of `x` is not `torch.int32`, the value range of `H` is (0, 7168], which must be a multiple of 32.
            - When `comm_alg` is set to `"hierarchy"` and the driver version is not earlier than 25.0.RC1.1, the value range of `H` is (0, 10 * 1024], and `H` must be a multiple of 32.
        <!-- end id57 -->
        <!-- npu="A3" id58 -->
        - Atlas A3 products: The value is in the range [1024, 8192].
        <!-- end id58 -->
        <!-- npu="950" id59 -->
        - Ascend 950DT products: The value range is [1024, 8192], and when `expand_x` is of the `torch_npu.float4_e2m1fn_x2` or `torch_npu.float4_e1m2fn_x2` type, the value must be an even number.
        <!-- end id59 -->

    - BS: batch sequence size, that is, the number of tokens finally output by the current rank.

        <!-- npu="910b" id60 -->
        - Atlas A2 products: The value range is 0 < BS <= 256.
        <!-- end id60 -->
        <!-- npu="A3" id61 -->
        - Atlas A3 products: the value range is 0<BS≤512. When `comm_alg` is set to "fullmesh_v2", the value range is 0<BS≤256.
        <!-- end id61 -->
        <!-- npu="950" id62 -->
        - Ascend 950DT products: The value range is 0 < BS <= 512.
        <!-- end id62 -->

    - K: number of selected experts. When the `fullmesh_v2` template is used, see the product-specific descriptions below for the value range. In other scenarios, 0 < K <= 16. K must also satisfy `K <= moe_expert_num + zero_expert_num + copy_expert_num + const_expert_num`.

        <!-- npu="A3" id74 -->
        - Atlas A3 products: When `comm_alg` is set to "fullmesh_v2", the value of K ranges from 0 < K ≤ 12.
        <!-- end id74 -->
        <!-- npu="950" id75 -->
        - Ascend 950DT products: In non-hierarchical scenarios, 0 < K <= 32 is supported when the `fullmesh_v2` template is used; other scenarios support 0 < K <= 16. When K > 16, you are advised to explicitly set `comm_alg="fullmesh_v2"`; the paired Combine uses the default value `""`, and fused AddRmsNorm is not supported.
        <!-- end id75 -->

    - `server_num`: Number of server nodes. Valid values are `2`, `4`, or `8`.

        <!-- npu="910b" id63 -->
        - Atlas A2 products: This variable is used only in shapes for this scenario.
        <!-- end id63 -->

    - `local_expert_num`: Number of experts on the current rank.
        - For shared-expert ranks, `local_expert_num` is 1.
        - For MoE expert ranks, `local_expert_num = moe_expert_num/(ep_world_size - shared_expert_rank_num)`. When `local_expert_num` is greater than 1, communication in the TP domain is not supported.

        <!-- npu="A3" id64 -->
        - Atlas A3 products: The condition `0 < local_expert_num * ep_world_size <= 2048` must be satisfied.
        <!-- end id64 -->
        <!-- npu="950" id75 -->
        - Ascend 950DT products: The condition `0 < local_expert_num * ep_world_size <= 4096` must be satisfied.
        <!-- end id75 -->

- The constraints related to quant_mode are as follows.
    <a id="quant_mode_constraints"></a>

    <!-- npu="A3,910b" id65 -->
    - Atlas A2 products, Atlas A3 products

        **Table 1** quant_mode constraints

        | quant_mode | Quantization Mode | expand_x Parameter | Scales Parameter | dynamic_scales |
        | --- | --- | --- | --- | --- |
        | 0 | Non-quantization | `torch.float16`/`torch.bfloat16` | None | No valid value is output. |
        | 2 | Dynamic Quantization | `torch.int8` | Supports None or non-empty. When non-empty, the shape is `(shared_expert_num + moe_expert_num, H)` or `(moe_expert_num, H)`, and the data type is `torch.float32`. | Shape is (A, ). Data type is `torch.float32`. |
    <!-- end id65 -->
    <!-- npu="950" id66 -->
    - Ascend 950DT products

        **Table 2** quant_mode constraints

        | quant_mode | Quantization Mode | expand_x Parameter | Scales Parameter | dynamic_scales |
        | --- | --- | --- | --- | --- |
        | 0 | Non-quantization | `torch.float16`/`torch.bfloat16`/`torch_npu.hifloat8`/`torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2` | If the `expand_x` type is `torch.float16`/`torch.bfloat16`, pass `None`.<br>If the `expand_x` type is `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`, the input must be a 2D tensor whose first dimension is `bs` and whose second dimension is less than H, and the data type must be `torch.float8_e8m0fnu`.<br>If the `expand_x` type is `torch_npu.hifloat8` and is the same as that of the input `x`, the input must be a 2D tensor whose first dimension is `bs`, and the data type must be `torch.float32`; otherwise, pass `None`. | If the `expand_x` type is `torch.float16`/`torch.bfloat16`, no valid value is output.<br>If the `expand_x` type is `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2`, a 2D tensor is output whose first dimension is A and whose second dimension and data type are the same as those of the input `scales`.<br>If the `expand_x` type is `torch_npu.hifloat8` and is the same as that of the input `x`, a 2D tensor is output whose first dimension is A and whose second dimension and data type are the same as those of the input `scales`; otherwise, no valid value is output. |
        | 1 | Static Quantization | `torch.int8` | Non-empty, data type is `torch.float32`.<br>If the input scales represent quantization coefficients, the shape is (1, );<br>If the input scales represent smooth weights shared by each expert, the shape is (H, );<br>If the input scales represent quantization coefficients incorporating smooth weights shared by experts, the shape is `(shared_expert_num + moe_expert_num, H)` when there are shared expert cards, and `(moe_expert_num, H)` when there are no shared expert cards. | Does not output valid values. |
        | 1 | Static quantization | `torch_npu.hifloat8` | Not null. The shape is (1, ), and the data type is `torch.float32`. | No valid value is output. |
        | 2 | per-token dynamic quantization | `torch.int8`/`torch.float8_e4m3fn`/`torch.float8_e5m2` | Supports None or non-empty. When non-empty, the shape is `(shared_expert_num + moe_expert_num, H)` if there are shared expert cards, and `(moe_expert_num, H)` if there are no shared expert cards, with data type `torch.float32`. | Outputs valid values. Shape is (A, ). Data type is `torch.float32`. |
        | 3 | per-group dynamic quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2` | Supports None or non-empty. When non-empty, the shape is `(shared_expert_num + moe_expert_num, H)` if there are shared expert cards, and `(moe_expert_num, H)` if there are no shared expert cards. The data type is `torch.float32`. | Output valid values. Shape is (A, Ceil(H, 128)). Data type is `torch.float32`. |
        | 4 | mxfp quantization | `torch.float8_e4m3fn`/`torch.float8_e5m2`/`torch_npu.float4_e2m1fn_x2`/`torch_npu.float4_e1m2fn_x2` | None. | Outputs valid values. Shape is (A, Ceil(H, 32)) and ceil(H/32) % 2 == 0. Data type is `torch.float8_e8m0fnu`. |
        | 5 | mxfp8 quantization clip implementation | `torch.float8_e4m3fn`/`torch.float8_e5m2` | None. | A valid value is output. The shape is (A, Ceil(H, 32)) and ceil(H/32) % 2 == 0. The data type is `torch.float8_e8m0fnu`. |
    <!-- end id66 -->

- HCCL communication domain buffer size:

    Before calling this API, verify that the configured HCCL communication domain buffer size is reasonable. The unit is MB, and the default value is `200` MB if not configured.

    <!-- npu="910b" id67 -->
    - Atlas A2 products: This scenario supports configuration through the `HCCL_BUFFSIZE` environment variable.
        - When `comm_alg` is set to `""`: `HCCL_INTRA_PCIE_ENABLE` and `HCCL_INTRA_ROCE_ENABLE` take effect only under this configuration. The `"fullmesh"` or `"hierarchy"` formula is selected based on the `HCCL_INTRA_PCIE_ENABLE` and `HCCL_INTRA_ROCE_ENABLE` configurations.
        - When `comm_alg` is set to `"fullmesh"` and the data type of `x` is `torch.int32`: The configured size must be greater than or equal to `2 * (BS * ep_world_size * min(local_expert_num, K) * (H * sizeof(torch.int32) + 32 bytes) + 2 MB)`.
        - When `comm_alg` is set to `"fullmesh"` and the data type of `x` is not `torch.int32`: The configured size must be greater than or equal to `2 * (BS * ep_world_size * min(local_expert_num, K) * H * sizeof(torch.uint16) + 2 MB)`.
        - When `comm_alg` is set to `"hierarchy"`: The configured size must be equal to `moe_expert_num * BS * (H * sizeof(dtype_x) + 4 * ((K + 7) / 8 * 8) * sizeof(torch.uint32)) + 4 MB + 100 MB`, and the condition `moe_expert_num / (ep_world_size - shared_expert_rank_num) <= 24` is not required.
    <!-- end id67 -->
    <!-- npu="A3" id68 -->
    - Atlas A3 products: This scenario supports configuration not only through the environment variable `HCCL_BUFFSIZE`, but also through [`hccl_buffer_size`](https://hiascend.com/document/redirect/canncommercial-ptmigr).
        - Within the EP communication domain, when `comm_alg` is set to "fullmesh_v1" or "": The configured size must be greater than or equal to `2 * (local_expert_num * max_bs * ep_world_size * Align512(Align32(2 * H) + 44) + (K + shared_expert_num) * max_bs * Align512(2 * H))`.
        - Within the EP communication domain, when `comm_alg` is set to "fullmesh_v2": The configured size must be greater than or equal to `2 * (local_expert_num * max_bs * ep_world_size * 480Align512(Align32(2 * H) + 44) + (K + shared_expert_num) * max_bs * Align512(2 * H))`.
        - Within the TP communication domain: The value must be greater than or equal to `(A * Align512(Align32(h * 2) + 44) + A * Align512(h * 2)) * 2`.
        - The alignment functions are defined as follows: 480Align512(x) = ((x+480-1)/480) \* 512, Align512(x) = ((x+512-1)/512) \* 512, and Align32(x) = ((x+32-1)/32) \* 32.
    <!-- end id68 -->
    <!-- npu="950" id69 -->
    - Ascend 950DT products: The value must be >= 2. Each communication domain occupies one group of memory of 2 \* HCCL\_BUFFSIZE, where the first 1 MB is the status area, and the data window must also reserve an ep\_world\_size \* 1 KB rank offset area. The following constraints must be satisfied:
        - In the ep communication domain, when `comm_alg` is set to "fullmesh\_v1": 2 \* HCCL\_BUFFSIZE \* 1 MB \>= 2 \* \(local\_expert\_num\*max\_bs\*ep\_world\_size\*Align512\(Align32\(2\*H\)+44\)+\(K+shared\_expert\_num\)\*max\_bs\*480Align512\(2\*H\)\) + ep\_world\_size \* 1 KB + 1 MB.
        - In the ep communication domain, when `comm_alg` is set to "fullmesh\_v2" or "": 2 \* HCCL\_BUFFSIZE \* 1 MB \>= 2 \* \(local\_expert\_num\*max\_bs\*ep\_world\_size\*480Align512\(Align32\(2\*H\)+44\)+\(K+shared\_expert\_num\)\*max\_bs\*480Align512\(2\*H\)\) + ep\_world\_size \* 1 KB + 1 MB.
        - When `comm_alg` is "", the default value "fullmesh\_v2" is used.
        - The alignment functions are defined as follows: 480Align512(x) = ((x+480-1)/480) \* 512, Align512(x) = ((x+512-1)/512) \* 512, and Align32(x) = ((x+32-1)/32) \* 32.
        - When `quant_mode` is 0 (non-quantized) and valid data is passed in `scales`, the length of each token in the formulas is max(Align32(2\*H)+44, Align32(Align32(2\*H)+4\*H)+16), aligned to 512 B for fullmesh_v1 or 480 B for fullmesh_v2.
    <!-- end id69 -->

<!-- npu="910b" id70 -->
- Atlas A2 products: These environment variables are no longer recommended. You are advised to set `comm_alg` to `"hierarchy"`.
<!-- end id70 -->
- Communication domain usage constraints:
    - The `npu_moe_distribute_dispatch_v2` and `npu_moe_distribute_combine_v2` operators within a single model must operate in the same EP communication domain, which must not include other operators.
    - The `npu_moe_distribute_dispatch_v2` and `npu_moe_distribute_combine_v2` operators within a single model must either operate in the same TP communication domain or both operate without a TP communication domain. When a TP communication domain is involved, this domain must not include other operators.

    <!-- npu="A3" id71 -->
    - Atlas A3 products: Nodes in a communication domain must reside within the same SuperPoD. Cross-SuperPoD deployment is not supported.
    <!-- end id71 -->

<!-- npu="910b" id72 -->
- Networking constraints:
    - Atlas A2 products: In multi-server deployments, only switch-based networking is supported. Direct server-to-server connections are not supported.
<!-- end id72 -->

- Version mapping constraints:

    In static graph mode, starting from TorchNPU version 8.0.0, the TorchNPU framework will perform strict verification between the results of Meta inference and inferShape inference for the output of the last node in the static graph. When there is only one Dispatch_v2 operator in the graph, if the CANN version is older than the TorchNPU version, a shape mismatch error may occur. You are advised to upgrade the CANN version. For detailed version compatibility, see the "Related Product Version Mapping" section in the [TorchNPU Version Notes](https://gitcode.com/Ascend/pytorch/blob/v2.14.0-26.2.0/docs/en/release_notes.md).

- In the formula, "/" indicates integer division.

## Example

- Single-operator call

    ```python
    # Each process establishes an EP communication group by rank and the TP groups required by the example, then distributes tokens to the experts selected by routing.
    import os
    import torch
    import random
    import torch_npu
    import numpy as np
    from torch.multiprocessing import Process
    import torch.distributed as dist
    from torch.distributed import ReduceOp

    # Control mode
    quant_mode = 2  # 2 indicates dynamic quantization
    is_dispatch_scales = True  # For dynamic quantization, you can choose whether to pass scales
    input_dtype = torch.bfloat16  # Output data type
    server_num = 1
    server_index = 0
    port = 50001
    master_ip = '127.0.0.1'
    dev_num = 16
    world_size = server_num * dev_num
    rank_per_dev = int(world_size / server_num)  # Number of dies per host
    shared_expert_rank_num = 0  # Number of shared experts
    moe_expert_num = 32  # Number of MoE experts
    bs = 8  # Number of tokens
    h = 7168  # Length of each token
    k = 8
    random_seed = 0
    tp_world_size = 1
    ep_world_size = int(world_size / tp_world_size)
    moe_rank_num = ep_world_size - shared_expert_rank_num
    local_moe_expert_num = moe_expert_num // moe_rank_num
    globalBS = bs * ep_world_size
    is_shared = (shared_expert_rank_num > 0)
    is_quant = (quant_mode > 0)
    # By default, only regular experts are used. Please check device compatibility before enabling extended experts.
    zero_expert_num = 0
    copy_expert_num = 0
    const_expert_num = 0

    def gen_const_expert_alpha_1():
        const_expert_alpha_1 = torch.empty(size=[const_expert_num, h], dtype=input_dtype).uniform_(-1, 1)
        return const_expert_alpha_1

    def gen_const_expert_alpha_2():
        const_expert_alpha_2 = torch.empty(size=[const_expert_num, h], dtype=input_dtype).uniform_(-1, 1)
        return const_expert_alpha_2

    def gen_const_expert_v():
        const_expert_v = torch.empty(size=[const_expert_num, h], dtype=input_dtype).uniform_(-1, 1)
        return const_expert_v

    def get_new_group(rank):
        for i in range(tp_world_size):
            # Result when tp_world_size = 2 and ep_world_size = 8: [[0, 2, 4, 6, 8, 10, 12, 14], [1, 3, 5, 7, 9, 11, 13, 15]]
            ep_ranks = [x * tp_world_size + i for x in range(ep_world_size)]
            ep_group = dist.new_group(backend="hccl", ranks=ep_ranks)
            if rank in ep_ranks:
                ep_group_t = ep_group
                print(f"rank:{rank} ep_ranks:{ep_ranks}")
        for i in range(ep_world_size):
            # Result when tp_world_size = 2 and ep_world_size = 8: [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11], [12, 13], [14, 15]]
            tp_ranks = [x + tp_world_size * i for x in range(tp_world_size)]
            tp_group = dist.new_group(backend="hccl", ranks=tp_ranks)
            if rank in tp_ranks:
                tp_group_t = tp_group
                print(f"rank:{rank} tp_ranks:{tp_ranks}")
        return ep_group_t, tp_group_t

    def get_hcomm_info(rank, comm_group):
        if torch.__version__ > '2.0.1':
            hcomm_info = comm_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        else:
            hcomm_info = comm_group.get_hccl_comm_name(rank)
        return hcomm_info

    def warm_up_dispatch(rank, group_ep, group_tp):
        x_warm_up = torch.empty(size=[1, h], dtype=input_dtype).uniform_(-1024, 1024).to(input_dtype).npu()
        expert_ids_warm_up = torch.arange(0, k, dtype=torch.int32).unsqueeze(0).npu()
        dispatch_kwargs_before = get_dispatch_kwargs_warmup(
            x_warm_up=x_warm_up,
            expert_ids_warm_up=expert_ids_warm_up,
            group_ep=group_ep,
            group_tp=group_tp,
            ep_rank_id=rank // tp_world_size,
            tp_rank_id=rank % tp_world_size,
        )
        (
            expand_x, dynamic_scales, assist_info_for_combine,
            expert_token_nums, ep_recv_counts, tp_recv_counts, _
        ) = torch_npu.npu_moe_distribute_dispatch_v2(**dispatch_kwargs_before)
        return expand_x, dynamic_scales, assist_info_for_combine, expert_token_nums, ep_recv_counts, tp_recv_counts

    def get_dispatch_kwargs_warmup(
        x_warm_up, expert_ids_warm_up, group_ep, group_tp, ep_rank_id, tp_rank_id,
    ):
        x_warm_up = x_warm_up.to(input_dtype).npu()
        expert_ids_warm_up = expert_ids_warm_up.to(torch.int32).npu()
        return {
            'x': x_warm_up,
            'expert_ids': expert_ids_warm_up,
            'x_active_mask': None,
            'group_ep': group_ep,
            'group_tp': group_tp,
            'ep_rank_id': ep_rank_id,
            'tp_rank_id': tp_rank_id,
            'ep_world_size': ep_world_size,
            'tp_world_size': tp_world_size,
            'expert_shard_type': 0,
            'shared_expert_num': 0,
            'shared_expert_rank_num': shared_expert_rank_num,
            'moe_expert_num': moe_expert_num,
            'scales': None,
            'quant_mode': 2,
            'global_bs': 16,
        }

    def run_npu_process(rank):
        torch_npu.npu.set_device(rank)
        rank = rank + 16 * server_index
        dist.init_process_group(backend='hccl', rank=rank, world_size=world_size, init_method=f'tcp://{master_ip}:{port}')
        ep_group, tp_group = get_new_group(rank)
        ep_hcomm_info = get_hcomm_info(rank, ep_group)
        tp_hcomm_info = get_hcomm_info(rank, tp_group)

        # Create input tensors
        x = torch.randn(bs, h, dtype=input_dtype).npu()
        expert_ids = torch.tensor([[5, 7, 17, 4, 2, 6, 11, 16],
                                [10, 12, 13, 15, 19, 4, 18, 1],
                                [19, 31, 1, 17, 9, 5, 0, 30],
                                [19, 11, 17, 0, 10, 5, 7, 9],
                                [10, 16, 11, 17, 31, 8, 9, 3],
                                [12, 19, 5, 7, 1, 3, 18, 16],
                                [11, 9, 13, 16, 12, 31, 17, 14],
                                [16, 4, 9, 5, 0, 10, 11, 17]], dtype=torch.int32).npu()
        expert_scales = torch.randn(bs, k, dtype=torch.float32).npu()

        scales_shape = (1 + moe_expert_num, h) if shared_expert_rank_num else (moe_expert_num, h)
        if is_dispatch_scales:
            scales = torch.randn(scales_shape, dtype=torch.float32).npu()
        else:
            scales = None

        const_expert_alpha_1 = gen_const_expert_alpha_1().npu() if const_expert_num else None
        const_expert_alpha_2 = gen_const_expert_alpha_2().npu() if const_expert_num else None
        const_expert_v = gen_const_expert_v().npu() if const_expert_num else None

        out = warm_up_dispatch(rank, ep_hcomm_info, tp_hcomm_info)

        expand_x, dynamic_scales, assist_info_for_combine, expert_token_nums, ep_recv_counts, tp_recv_counts, expand_scales = torch_npu.npu_moe_distribute_dispatch_v2(
            x=x,
            expert_ids=expert_ids,
            group_ep=ep_hcomm_info,
            group_tp=tp_hcomm_info,
            ep_world_size=ep_world_size,
            tp_world_size=tp_world_size,
            ep_rank_id=rank // tp_world_size,
            tp_rank_id=rank % tp_world_size,
            expert_shard_type=0,
            shared_expert_rank_num=shared_expert_rank_num,
            moe_expert_num=moe_expert_num,
            scales=scales,
            quant_mode=quant_mode,
            global_bs=globalBS,
            zero_expert_num=zero_expert_num,
            copy_expert_num=copy_expert_num,
            const_expert_num=const_expert_num)

        if is_quant:
            expand_x = expand_x.to(input_dtype)

        x = torch_npu.npu_moe_distribute_combine_v2(expand_x=expand_x,
                                                expert_ids=expert_ids,
                                                assist_info_for_combine=assist_info_for_combine,
                                                ep_send_counts=ep_recv_counts,
                                                tp_send_counts=tp_recv_counts,
                                                expert_scales=expert_scales,
                                                group_ep=ep_hcomm_info,
                                                group_tp=tp_hcomm_info,
                                                ep_world_size=ep_world_size,
                                                tp_world_size=tp_world_size,
                                                ep_rank_id=rank // tp_world_size,
                                                tp_rank_id=rank % tp_world_size,
                                                expert_shard_type=0,
                                                shared_expert_rank_num=shared_expert_rank_num,
                                                moe_expert_num=moe_expert_num,
                                                global_bs=globalBS,
                                                ori_x=x if copy_expert_num or const_expert_num else None,
                                                const_expert_alpha_1=const_expert_alpha_1,
                                                const_expert_alpha_2=const_expert_alpha_2,
                                                const_expert_v=const_expert_v,
                                                zero_expert_num=zero_expert_num,
                                                copy_expert_num=copy_expert_num,
                                                const_expert_num=const_expert_num)
        print(f'rank {rank} epid {rank // tp_world_size} tpid {rank % tp_world_size} npu finished! \n')

    if __name__ == "__main__":
        print(f"bs={bs}")
        print(f"global_bs={globalBS}")
        print(f"shared_expert_rank_num={shared_expert_rank_num}")
        print(f"moe_expert_num={moe_expert_num}")
        print(f"k={k}")
        print(f"quant_mode={quant_mode}", flush=True)
        print(f"local_moe_expert_num={local_moe_expert_num}", flush=True)
        print(f"tp_world_size={tp_world_size}", flush=True)
        print(f"ep_world_size={ep_world_size}", flush=True)

        if tp_world_size != 1 and local_moe_expert_num > 1:
            print("unSupported tp = 2 and local moe > 1")
            exit(0)
        if shared_expert_rank_num > ep_world_size:
            print("shared_expert_rank_num cannot be greater than ep_world_size")
            exit(0)
        if shared_expert_rank_num > 0 and ep_world_size % shared_expert_rank_num != 0:
            print("ep_world_size must be an integer multiple of shared_expert_rank_num")
            exit(0)
        if moe_expert_num % moe_rank_num != 0:
            print("moe_expert_num must be an integer multiple of moe_rank_num")
            exit(0)
        p_list = []
        for rank in range(rank_per_dev):
            p = Process(target=run_npu_process, args=(rank,))
            p_list.append(p)

        for p in p_list:
            p.start()
        for p in p_list:
            p.join()
        failed = [(rank, p.exitcode) for rank, p in enumerate(p_list) if p.exitcode != 0]
        if failed:
            raise RuntimeError(f"NPU workers failed (rank, exit code): {failed}")
        print("run npu success.")
    ```

- Graph mode call

    ```python
    # Only static graphs are supported
    import os
    import torch
    import random
    import torch_npu
    import torchair
    import numpy as np
    from torch.multiprocessing import Process
    import torch.distributed as dist
    from torch.distributed import ReduceOp
    import time

    # Control mode
    quant_mode = 2  # 2 indicates dynamic quantization
    is_dispatch_scales = True  # For dynamic quantization, you can choose whether to pass scales
    input_dtype = torch.bfloat16  # Output data type
    server_num = 1
    server_index = 0
    port = 50001
    master_ip = '127.0.0.1'
    dev_num = 16
    world_size = server_num * dev_num
    rank_per_dev = int(world_size / server_num)  # Number of dies per host
    shared_expert_rank_num = 0  # Number of shared experts
    moe_expert_num = 32  # Number of MoE experts
    bs = 8  # Number of tokens
    h = 7168  # Length of each token
    k = 8
    random_seed = 0
    tp_world_size = 1
    ep_world_size = int(world_size / tp_world_size)
    moe_rank_num = ep_world_size - shared_expert_rank_num
    local_moe_expert_num = moe_expert_num // moe_rank_num
    globalBS = bs * ep_world_size
    is_shared = (shared_expert_rank_num > 0)
    is_quant = (quant_mode > 0)

    # By default, only regular experts are used. Please check device compatibility before enabling extended experts.
    zero_expert_num = 0
    copy_expert_num = 0
    const_expert_num = 0

    class MOE_DISTRIBUTE_GRAPH_Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x, expert_ids, group_ep, group_tp, ep_world_size, tp_world_size,
                    ep_rank_id, tp_rank_id, expert_shard_type, shared_expert_rank_num, moe_expert_num,
                    scales, quant_mode, global_bs, expert_scales, elastic_info, const_expert_alpha_1, const_expert_alpha_2, const_expert_v, zero_expert_num, copy_expert_num, const_expert_num):
            output_dispatch_npu = torch_npu.npu_moe_distribute_dispatch_v2(
                x=x,
                expert_ids=expert_ids,
                group_ep=group_ep,
                group_tp=group_tp,
                ep_world_size=ep_world_size,
                tp_world_size=tp_world_size,
                ep_rank_id=ep_rank_id,
                tp_rank_id=tp_rank_id,
                expert_shard_type=expert_shard_type,
                shared_expert_rank_num=shared_expert_rank_num,
                moe_expert_num=moe_expert_num,
                scales=scales,
                quant_mode=quant_mode,
                global_bs=global_bs,
                elastic_info=elastic_info,
                zero_expert_num=zero_expert_num,
                copy_expert_num=copy_expert_num,
                const_expert_num=const_expert_num
            )
            expand_x_npu, _, assist_info_for_combine_npu, _, ep_recv_counts_npu, tp_recv_counts_npu, expand_scales = output_dispatch_npu
            if expand_x_npu.dtype == torch.int8:
                expand_x_npu = expand_x_npu.to(input_dtype)

            output_combine_npu = torch_npu.npu_moe_distribute_combine_v2(
                expand_x=expand_x_npu,
                expert_ids=expert_ids,
                assist_info_for_combine=assist_info_for_combine_npu,
                ep_send_counts=ep_recv_counts_npu,
                tp_send_counts=tp_recv_counts_npu,
                expert_scales=expert_scales,
                group_ep=group_ep,
                group_tp=group_tp,
                ep_world_size=ep_world_size,
                tp_world_size=tp_world_size,
                ep_rank_id=ep_rank_id,
                tp_rank_id=tp_rank_id,
                expert_shard_type=expert_shard_type,
                shared_expert_rank_num=shared_expert_rank_num,
                moe_expert_num=moe_expert_num,
                global_bs=global_bs,
                elastic_info=elastic_info,
                ori_x=x if copy_expert_num or const_expert_num else None,
                const_expert_alpha_1=const_expert_alpha_1,
                const_expert_alpha_2=const_expert_alpha_2,
                const_expert_v=const_expert_v,
                zero_expert_num=zero_expert_num,
                copy_expert_num=copy_expert_num,
                const_expert_num=const_expert_num
            )
            x = output_combine_npu
            x_combine_res = output_combine_npu
            return [x_combine_res, output_combine_npu]

    def gen_const_expert_alpha_1():
        const_expert_alpha_1 = torch.empty(size=[const_expert_num, h], dtype=input_dtype).uniform_(-1, 1)
        return const_expert_alpha_1

    def gen_const_expert_alpha_2():
        const_expert_alpha_2 = torch.empty(size=[const_expert_num, h], dtype=input_dtype).uniform_(-1, 1)
        return const_expert_alpha_2

    def gen_const_expert_v():
        const_expert_v = torch.empty(size=[const_expert_num, h], dtype=input_dtype).uniform_(-1, 1)
        return const_expert_v

    def get_new_group(rank):
        for i in range(tp_world_size):
            ep_ranks = [x * tp_world_size + i for x in range(ep_world_size)]
            ep_group = dist.new_group(backend="hccl", ranks=ep_ranks)
            if rank in ep_ranks:
                ep_group_t = ep_group
                print(f"rank:{rank} ep_ranks:{ep_ranks}")
        for i in range(ep_world_size):
            tp_ranks = [x + tp_world_size * i for x in range(tp_world_size)]
            tp_group = dist.new_group(backend="hccl", ranks=tp_ranks)
            if rank in tp_ranks:
                tp_group_t = tp_group
                print(f"rank:{rank} tp_ranks:{tp_ranks}")
        return ep_group_t, tp_group_t

    def get_hcomm_info(rank, comm_group):
        if torch.__version__ > '2.0.1':
            hcomm_info = comm_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        else:
            hcomm_info = comm_group.get_hccl_comm_name(rank)
        return hcomm_info

    def warm_up_dispatch(rank, group_ep, group_tp):
        x_warm_up = torch.empty(size=[1, h], dtype=input_dtype).uniform_(-1024, 1024).to(input_dtype).npu()
        expert_ids_warm_up = torch.arange(0, k, dtype=torch.int32).unsqueeze(0).npu()

        dispatch_kwargs_before = get_dispatch_kwargs_warmup(
            x_warm_up=x_warm_up,
            expert_ids_warm_up=expert_ids_warm_up,
            group_ep=group_ep,
            group_tp=group_tp,
            ep_rank_id=rank // tp_world_size,
            tp_rank_id=rank % tp_world_size,
        )

        (
            expand_x, dynamic_scales, assist_info_for_combine,
            expert_token_nums, ep_recv_counts, tp_recv_counts, _
        ) = torch_npu.npu_moe_distribute_dispatch_v2(**dispatch_kwargs_before)
        return expand_x, dynamic_scales, assist_info_for_combine, expert_token_nums, ep_recv_counts, tp_recv_counts

    def get_dispatch_kwargs_warmup(
        x_warm_up, expert_ids_warm_up, group_ep, group_tp, ep_rank_id, tp_rank_id,
    ):
        x_warm_up = x_warm_up.to(input_dtype).npu()
        expert_ids_warm_up = expert_ids_warm_up.to(torch.int32).npu()

        return {
            'x': x_warm_up,
            'expert_ids': expert_ids_warm_up,
            'x_active_mask': None,
            'group_ep': group_ep,
            'group_tp': group_tp,
            'ep_rank_id': ep_rank_id,
            'tp_rank_id': tp_rank_id,
            'ep_world_size': ep_world_size,
            'tp_world_size': tp_world_size,
            'expert_shard_type': 0,
            'shared_expert_num': 0,
            'shared_expert_rank_num': shared_expert_rank_num,
            'moe_expert_num': moe_expert_num,
            'scales': None,
            'quant_mode': 2,
            'global_bs': 16,
        }

    def run_npu_process(rank):
        torch_npu.npu.set_device(rank)
        rank = rank + 16 * server_index
        dist.init_process_group(
            backend='hccl',
            rank=rank,
            world_size=world_size,
            init_method=f'tcp://{master_ip}:{port}'
        )
        ep_group, tp_group = get_new_group(rank)
        ep_hcomm_info = get_hcomm_info(rank, ep_group)
        tp_hcomm_info = get_hcomm_info(rank, tp_group)

        # Create input tensors
        x = torch.randn(bs, h, dtype=input_dtype).npu()
        expert_ids = torch.tensor([
            [0, 8, 4, 1, 6, 12, 14, 17],
            [14, 10, 7, 3, 0, 12, 11, 17],
            [12, 0, 5, 11, 19, 4, 6, 18],
            [17, 3, 4, 10, 18, 0, 1, 2],
            [13, 16, 9, 10, 15, 6, 7, 14],
            [17, 15, 14, 8, 16, 18, 3, 12],
            [4, 12, 2, 17, 15, 3, 9, 10],
            [16, 7, 12, 9, 18, 3, 19, 17]
        ], dtype=torch.int32).npu()

        expert_scales = torch.randn(bs, k, dtype=torch.float32).npu()
        scales_shape = (1 + moe_expert_num, h) if shared_expert_rank_num else (moe_expert_num, h)
        if is_dispatch_scales:
            scales = torch.randn(scales_shape, dtype=torch.float32).npu()
        else:
            scales = None

        elastic_info = None
        const_expert_alpha_1 = gen_const_expert_alpha_1().npu() if const_expert_num else None
        const_expert_alpha_2 = gen_const_expert_alpha_2().npu() if const_expert_num else None
        const_expert_v = gen_const_expert_v().npu() if const_expert_num else None
        out = warm_up_dispatch(rank, ep_hcomm_info, tp_hcomm_info)

        model = MOE_DISTRIBUTE_GRAPH_Model()
        model = model.npu()
        npu_backend = torchair.get_npu_backend()
        model = torch.compile(model, backend=npu_backend, dynamic=False)
        output = model.forward(
            x, expert_ids, ep_hcomm_info, tp_hcomm_info, ep_world_size, tp_world_size,
            rank // tp_world_size, rank % tp_world_size, 0, shared_expert_rank_num, moe_expert_num, scales,
            quant_mode, globalBS, expert_scales, elastic_info, const_expert_alpha_1, const_expert_alpha_2, const_expert_v,
            zero_expert_num, copy_expert_num, const_expert_num
        )
        torch.npu.synchronize()
        print(f'rank {rank} epid {rank // tp_world_size} tpid {rank % tp_world_size} npu finished! \n')

        time.sleep(10)

    if __name__ == "__main__":
        print(f"bs={bs}")
        print(f"global_bs={globalBS}")
        print(f"shared_expert_rank_num={shared_expert_rank_num}")
        print(f"moe_expert_num={moe_expert_num}")
        print(f"k={k}")
        print(f"quant_mode={quant_mode}", flush=True)
        print(f"local_moe_expert_num={local_moe_expert_num}", flush=True)
        print(f"tp_world_size={tp_world_size}", flush=True)
        print(f"ep_world_size={ep_world_size}", flush=True)

        if tp_world_size != 1 and local_moe_expert_num > 1:
            print("unSupported tp = 2 and local moe > 1")
            exit(0)

        if shared_expert_rank_num > ep_world_size:
            print("shared_expert_rank_num cannot be greater than ep_world_size")
            exit(0)

        if shared_expert_rank_num > 0 and ep_world_size % shared_expert_rank_num != 0:
            print("ep_world_size must be an integer multiple of shared_expert_rank_num")
            exit(0)

        if moe_expert_num % moe_rank_num != 0:
            print("moe_expert_num must be an integer multiple of moe_rank_num")
            exit(0)

        p_list = []
        for rank in range(rank_per_dev):
            p = Process(target=run_npu_process, args=(rank,))
            p_list.append(p)

        for p in p_list:
            p.start()
        for p in p_list:
            p.join()
        failed = [(rank, p.exitcode) for rank, p in enumerate(p_list) if p.exitcode != 0]
        if failed:
            raise RuntimeError(f"NPU workers failed (rank, exit code): {failed}")
        print("run npu success.")
    ```
