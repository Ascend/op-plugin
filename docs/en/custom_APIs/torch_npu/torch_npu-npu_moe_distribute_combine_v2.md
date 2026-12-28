# torch_npu.npu_moe_distribute_combine_v2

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

- **Function**: This API must be used together with [torch_npu.npu_moe_distribute_dispatch_v2](torch_npu-npu_moe_distribute_dispatch_v2.md). It returns data along the reverse path of the data collected by the `npu_moe_distribute_dispatch_v2` operator.
    - Data aggregation is supported: reduce_scatterv communication is performed first, then alltoallv communication, and finally the received data is aggregated (multiplied by weights and added).
    - Special expert scenarios (zero expert, copy expert, and const expert) are supported. Together with `assist_info_for_combine` of dispatch_v2, more efficient all-rank synchronization is achieved.

- **Formulas**:
    - Data aggregation:

        $$
        rs\_out = ReduceScatterV(expand\_x)
        $$

        $$
        ata\_out = AlltoAllv(rs\_out)
        $$

        $$
        x = Sum(expert\_scales * ata\_out) + shared\_expert\_x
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

## Prototype

```python
torch_npu.npu_moe_distribute_combine_v2(expand_x, expert_ids, assist_info_for_combine, ep_send_counts, expert_scales, group_ep, ep_world_size, ep_rank_id, moe_expert_num, *, tp_send_counts=None, x_active_mask=None, expand_scales=None, shared_expert_x=None, elastic_info=None, ori_x=None, const_expert_alpha_1=None, const_expert_alpha_2=None, const_expert_v=None, performance_info=None, group_tp="", tp_world_size=0, tp_rank_id=0, expert_shard_type=0, shared_expert_num=1, shared_expert_rank_num=0, global_bs=0, comm_quant_mode=0, comm_alg="", zero_expert_num=0, copy_expert_num=0, const_expert_num=0, enable_pre_reduce=True) -> Tensor
```

## Parameters

- **`expand_x`** (`Tensor`): **Required**. Expanded token features generated based on `expert_ids`. This parameter must be 2D with shape `(max(tp_world_size, 1) * A, H)`. The data type can be `torch.bfloat16` or `torch.float16`. The data layout is ND. Non-contiguous tensors are supported.
    <!-- npu="910b" id69 -->
    - The shared expert scenario is not supported on Atlas A2 products.
    <!-- end id69 -->

- **`expert_ids`** (`Tensor`): **Required**. Top-K expert indices for each token. This parameter must be a 2D tensor with shape `(BS, K)`. The data type can be `torch.int32`. The data layout is ND. Non-contiguous tensors are supported. This parameter corresponds to the `expert_ids` input of [torch_npu.npu_moe_distribute_dispatch_v2](torch_npu-npu_moe_distribute_dispatch_v2.md). The valid index range is $[0, moe\_expert\_num + zero\_expert\_num + copy\_expert\_num + const\_expert\_num)$. The K indices in the same row must be unique.
- **`assist_info_for_combine`** (`Tensor`): **Required**. Number of tokens dispatched to each expert. This parameter must be 1D with shape `(A * 128,)`. The data type can be `torch.int32`. The data layout can be ND. Non-contiguous tensors are supported. This parameter corresponds to the `assist_info_for_combine` output of [torch_npu.npu_moe_distribute_dispatch_v2](torch_npu-npu_moe_distribute_dispatch_v2.md).

    <!-- npu="950" id79 -->
    - Ascend 950DT products: In the `comm_alg="hierarchy"` scenario, this tensor also contains cross-server token counts and routing assistance information. You must use the complete tensor returned by Dispatch and must not extract only the triplet portion or reconstruct it yourself.
    <!-- end id79 -->

- **`ep_send_counts`** (`Tensor`): **Required**. Token count sent from each expert on the current rank to each rank within the Expert Parallelism (EP) communication domain, where token counts are represented as prefix sums. This parameter must be 1D. The data type can be `torch.int32`. The data layout is ND. Non-contiguous tensors are supported. This parameter corresponds to the `ep_recv_counts` output of [torch_npu.npu_moe_distribute_dispatch_v2](torch_npu-npu_moe_distribute_dispatch_v2.md).

    <!-- npu="910b" id4 -->
    - Atlas A2 products: The shape must be `(moe_expert_num + 2 * global_bs * K * server_num,)`. The first `moe_expert_num` elements indicate the token counts received by each expert on the current rank from other ranks within the EP communication domain, represented as prefix sums. The remaining `2 * global_bs * K * server_num` elements are used to store the token counts that can be reduced in advance during the combine operation and the communication buffer offsets before executing inter-server and intra-server communication. When the value of `global_bs` is `0`, the value is calculated as `bs * ep_world_size`.
    <!-- end id4 -->
    <!-- npu="950,A3" id5 -->
    - Atlas A3 products, Ascend 950DT products: The shape must be (ep_world_size*max(tp_world_size, 1)*local_expert_num,).
    <!-- end id5 -->

- **`expert_scales`** (`Tensor`): **Required**. Weights of the top-K experts for each token.

    <!-- npu="A3,910b" id6 -->
    - Atlas A2 products, Atlas A3 products: This parameter must be 2D with shape `(BS, K)`, where no weight coefficient needs to be multiplied for shared experts and the values are added directly. The data type can be `torch.float`. The data layout must be ND. Non-contiguous tensors are supported.
    <!-- end id6 -->
    <!-- npu="950" id7 -->
    - Ascend 950DT products: An empty tensor or a 2D tensor can be passed. When a non-empty tensor is passed, the shape is `(BS, K)`, where no weight coefficient needs to be multiplied for shared experts and the values are added directly. The data type can be `torch.float`. The data layout must be ND. Non-contiguous tensors are supported.
    <!-- end id7 -->

- **`group_ep`** (`str`): **Required**. EP communication domain name used for expert parallelism. The string length value range is [1, 128). The value of this parameter must differ from `group_tp`.

    <!-- npu="A3" id8 -->
    - Atlas A3 products: The value must differ from `group_tp`.
    <!-- end id8 -->

- **`ep_world_size`** (`int`): **Required**. Size of the EP communication domain.

    <!-- npu="910b" id9 -->
    - Atlas A2 products: The range of values for `ep_world_size` is shown as follows:
        - When `comm_alg` is set to `"fullmesh"`, the value range of `ep_world_size` is `16`, `32`, `64`, `128`, or `256`.
        - When `comm_alg` is set to `"hierarchy"`: `16`, `32`, or `64`.
    <!-- end id9 -->
    <!-- npu="A3" id10 -->
    - Atlas A3 products: The value range is [2, 768]. When `comm_alg` is set to `"hierarchy"`, the value range is [16, 256] and the value must be a multiple of 16.
    <!-- end id10 -->
    <!-- npu="950" id11 -->
    - Ascend 950DT products: The value range is [2, 1024].
    <!-- end id11 -->

- **`ep_rank_id`** (`int`): **Required**. Rank ID of the current rank within the EP communication domain. The value range is [0, `ep_world_size`). The `ep_rank_id` values of all ranks within the same EP communication domain must be unique.
- **`moe_expert_num`** (`int`): **Required**. Number of MoE experts. The condition `moe_expert_num % (ep_world_size - shared_expert_rank_num) == 0` must be satisfied.

    <!-- npu="910b,A3" id72 -->
    - Atlas A2 products and Atlas A3 products: The value range is [1, 1024].
    <!-- end id72 -->
    <!-- npu="A3" id12 -->
    - Atlas A3 products: When `comm_alg` is set to `"hierarchy"`, the value range is (0, 512].
    <!-- end id12 -->
    <!-- npu="950" id70 -->
    - Ascend 950DT products: The value range is [1, 2048].
    <!-- end id70 -->

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`tp_send_counts`** (`Tensor`): **Optional**. Amount of data sent from each expert on the current rank to each rank within the Tensor Parallelism (TP) communication domain. This parameter corresponds to the `tp_recv_counts` output of [torch_npu.npu_moe_distribute_dispatch_v2](torch_npu-npu_moe_distribute_dispatch_v2.md).

    <!-- npu="950,910b" id13 -->
    - Atlas A2 products, Ascend 950DT products: The TP communication domain is not supported. Use the default input.
    <!-- end id13 -->
    <!-- npu="A3" id14 -->
    - Atlas A3 products: The TP communication domain is supported. This parameter must be 1D with shape `(tp_world_size,)`. The data type can be `torch.int32`. The data layout must be ND. Non-contiguous tensors are supported.
    <!-- end id14 -->

- **`x_active_mask`** (`Tensor`): **Optional**. Controls whether tokens participate in communication.

    <!-- npu="910b" id15 -->
    - Atlas A2 products:
        - When `comm_alg` is set to "fullmesh", this parameter must be 1D with shape `(BS,)`. The data type can be `torch.bool`. The data layout must be ND. Non-contiguous tensors are supported. The value `true` indicates that the corresponding token participates in communication, and all `true` values must precede any `false` values. For example, `{true, false, true}` is an invalid input. By default, all tokens participate in communication. When the `BS` values differ across ranks, all tokens must be valid.
        - When `comm_alg` is set to "hierarchy", it is not supported in this version. Use the default value.
    <!-- end id15 -->
    <!-- npu="950,A3" id16 -->
    - Atlas A3 products, Ascend 950DT products: This parameter must be 1D or 2D. When the input is 1D, the shape is `(BS,)`. When the input is 2D, the shape is `(BS, K)`. The data type can be `torch.bool`. The data layout is $ND$. Non-contiguous tensors are supported. When the input is 1D, the value `true` indicates that the corresponding token participates in communication, and all `true` values must precede any `false` values. For example, `{true, false, true}` is an invalid input. When the input is 2D, the value `true` indicates that the `expert_ids` entry corresponding to the current token participates in communication. If all K `torch.bool` values for a token are `false`, the token does not participate in communication. By default, all tokens participate in communication. When the `BS` values differ across ranks, all tokens must be valid.
    <!-- end id16 -->

- **`expand_scales`** (`Tensor`): **Optional**. This parameter corresponds to the `expand_scales` output of [torch_npu.npu_moe_distribute_dispatch_v2](torch_npu-npu_moe_distribute_dispatch_v2.md).

    <!-- npu="910b" id17 -->
    - Atlas A2 products: Required. This parameter must be 1D with shape `(A,)`. The data type can be `torch.float`. The data layout is ND. Non-contiguous tensors are supported.
    <!-- end id17 -->
    <!-- npu="A3" id18 -->
    - Atlas A3 products: This parameter is not supported currently. Use the default value.
    <!-- end id18 -->
    <!-- npu="950" id78 -->
    - Ascend 950DT products: In the `comm_alg="hierarchy"` scenario with `enable_pre_reduce=True` and expert weights, you must pass the `expand_scales` output from Dispatch. It must be a 1D `torch.float32` tensor with data layout $ND$ and length at least A. When `enable_pre_reduce=False`, this parameter is not required and you can use the default value `None`. In the default UB Memory communication scenario, this Combine input still uses `None`. If Dispatch is passed valid `expert_scales`, its `expand_scales` output must still be allocated, regardless of whether Combine uses this input.
    <!-- end id78 -->

- **`shared_expert_x`** (`Tensor`): **Optional**. The data type must be identical to that of `expand_x`. Use this parameter only when the number of shared-expert ranks `shared_expert_rank_num` is `0`. It indicates the shared-expert tokens whose values must be added after the combine operation.

    <!-- npu="910b" id19 -->
    - Atlas A2 products: This parameter is not supported currently. Use the default value.
    <!-- end id19 -->
    <!-- npu="950,A3" id20 -->
    - Atlas A3 products, Ascend 950DT products: This parameter must be a 2D or 3D tensor. When the tensor is 2D, the shape is `(BS, H)`. When the tensor is 3D, the product of the first two dimensions must equal BS, and the third dimension must equal H.
    <!-- end id20 -->

- **`elastic_info`** (`Tensor`): **Optional**. Reserved parameter, currently not used. Retain the default value `None`.
- **`ori_x`** (`Tensor`): **Optional**. Token data before FFN processing. This parameter is required when `copy_expert_num` or `const_expert_num` is not `0`.

    <!-- npu="910b" id21 -->
    - Atlas A2 products: Reserved parameter, currently not supported. Set it to `None`.
    <!-- end id21 -->
    <!-- npu="950,A3" id22 -->
    - Atlas A3 products, Ascend 950DT products: You can choose to pass a valid tensor or `None`. When `copy_expert_num` is not 0 or `const_expert_num` is not 0, a valid input must be passed. When valid data is passed, it must be a 2D tensor with the shape `(BS, H)`, and its data type must be consistent with that of `expand_x`. The data layout is $ND$. Non-contiguous tensors are supported.
    <!-- end id22 -->

- **`const_expert_alpha_1`** (`Tensor`): **Optional**. Calculation coefficient required when `const_expert_num` is not `0`.

    <!-- npu="910b" id23 -->
    - Atlas A2 products: Reserved parameter, currently not supported. Set it to `None`.
    <!-- end id23 -->
    <!-- npu="950,A3" id24 -->
    - Atlas A3 products, Ascend 950DT products: You can choose to pass a valid tensor or `None`. When `const_expert_num` is not 0, a valid input must be passed. When valid data is passed, it must be a 2D tensor with the shape `(const_expert_num, H)`, and its data type must be consistent with that of `expand_x`. The data layout is $ND$. Non-contiguous tensors are supported.
    <!-- end id24 -->

- **`const_expert_alpha_2`** (`Tensor`): **Optional**. Calculation coefficient required when `const_expert_num` is not `0`.

    <!-- npu="910b" id25 -->
    - Atlas A2 products: Reserved parameter, currently not supported. Set it to `None`.
    <!-- end id25 -->
    <!-- npu="950,A3" id26 -->
    - Atlas A3 products, Ascend 950DT products: You can choose to pass a valid tensor or `None`. When `const_expert_num` is not 0, a valid input must be passed. When valid data is passed, it must be a 2D tensor with the shape `(const_expert_num, H)`, and its data type must be consistent with that of `expand_x`. The data layout is $ND$. Non-contiguous tensors are supported.
    <!-- end id26 -->

- **`const_expert_v`** (`Tensor`): **Optional**. Calculation coefficient required when `const_expert_num` is not `0`.

    <!-- npu="910b" id27 -->
    - Atlas A2 products: Reserved parameter, currently not supported. Set it to `None`.
    <!-- end id27 -->
    <!-- npu="950,A3" id28 -->
    - Atlas A3 products, Ascend 950DT products: You can choose to pass a valid tensor or `None`. When `const_expert_num` is not 0, a valid input must be passed. When valid data is passed, it must be a 2D tensor with the shape `(const_expert_num, H)`, and its data type must be consistent with that of `expand_x`. The data layout is $ND$. Non-contiguous tensors are supported.
    <!-- end id28 -->

- **`performance_info`** (`Tensor`): **Optional**. Communication wait time of the current rank for data from other ranks, in microseconds (us). The communication time incurred by each operator call is accumulated into this tensor. The operator does not clear the tensor automatically. Therefore, before enabling this tensor to record communication time, you must clear it manually. Passing `None` disables communication-time recording. When a valid tensor is provided, this parameter must be 1D with shape `(ep_world_size,)`. The data type can be `torch.int64`. The data layout must be ND. Non-contiguous tensors are supported.
- **group_tp** (`str`): **Optional**. The name of the TP communication domain, which is the communication domain for tensor parallelism. The parameter only needs to be provided if there is TP domain communication. If there is no TP domain communication, just use the default value "".

    <!-- npu="910b" id29 -->
    - Atlas A2 products: In eager mode, use the default value. In graph mode, the value must be identical to that of `group_ep`.
    <!-- end id29 -->
    <!-- npu="A3" id30 -->
    - Atlas A3 products: The string length value range is [0, 128). The value of this parameter must differ from `group_ep`. An empty value is supported only when there is no TP domain.
    <!-- end id30 -->
    <!-- npu="950" id31 -->
    - Ascend 950DT products: TP domain communication is not supported. Use the default input.
    <!-- end id31 -->

- **`tp_world_size`** (`int`): **Optional**. Size of the TP communication domain. This parameter is required only when TP domain communication is involved.

    <!-- npu="910b" id32 -->
    - Atlas A2 products: TP domain communication is not supported. Use the default value `0`.
    <!-- end id32 -->
    <!-- npu="A3" id33 -->
    - Atlas A3 products: When TP domain communication is involved, the value range is [0, 2]. The values `0` and `1` indicate that there is no TP domain communication, and the value `2` indicates that there is TP domain communication.
    <!-- end id33 -->
    <!-- npu="950" id34 -->
    - Ascend 950DT products: TP domain communication is not supported. Use the default value `0`.
    <!-- end id34 -->

- **`tp_rank_id`** (`int`): **Optional**. Rank ID of the current rank within the TP communication domain. This parameter is required only when TP domain communication is involved.

    <!-- npu="910b" id35 -->
    - Atlas A2 products: TP domain communication is not supported. Use the default value `0`.
    <!-- end id35 -->
    <!-- npu="A3" id36 -->
    - Atlas A3 products: When TP domain communication is involved, the value range is [0, 1]. The `tp_rank_id` values of all ranks within the same TP communication domain must be unique. If there is no TP domain communication, pass `0`.
    <!-- end id36 -->
    <!-- npu="950" id37 -->
    - Ascend 950DT products: TP domain communication is not supported. Use the default value `0`.
    <!-- end id37 -->

- **`expert_shard_type`** (`int`): **Optional**. Layout type of shared-expert ranks.

    <!-- npu="910b" id38 -->
    - Atlas A2 products: This parameter is not supported currently. Use the default value.
    <!-- end id38 -->
    <!-- npu="950,A3" id39 -->
    - Atlas A3 products and Ascend 950DT products: Currently, only `0` is supported, indicating that shared-expert ranks are placed before MoE expert ranks.
    <!-- end id39 -->

- **`shared_expert_num`** (`int`): **Optional**. Number of shared experts, where a shared expert can be replicated and deployed across multiple ranks.

    <!-- npu="910b" id40 -->
    - Atlas A2 products: This parameter is not supported currently. Use the default value 1.
    <!-- end id40 -->
    <!-- npu="950,A3" id41 -->
    - Atlas A3 products and Ascend 950DT products: Valid values are \[0, 4\], where `0` indicates no shared expert and the default value is `1`.
    <!-- end id41 -->

- **`shared_expert_rank_num`** (`int`): **Optional**. Number of shared-expert ranks.

    <!-- npu="910b" id42 -->
    - Atlas A2 products: Expert sharing is not supported. Retain the default value.
    <!-- end id42 -->
    <!-- npu="950,A3" id43 -->
    - Atlas A3 products, Ascend 950DT products: The value range is [0, ep_world_size). A value of 0 indicates that there is no shared expert; a non-zero value requires `shared_expert_rank_num % shared_expert_num = 0`.
    <!-- end id43 -->

- **`global_bs`** (`int`): **Optional**. Global batch size within the EP domain. When the BS values of each rank are different, `max_bs*ep_world_size` can be passed, where `max_bs` indicates the maximum BS of a single rank. When the BS values of each rank are the same, the value can be 0 or `BS*ep_world_size`.
- **`comm_quant_mode`** (`int`): **Optional**. Communication quantization type.

    <!-- npu="910b" id44 -->
    - Atlas A2 products: The value can be `0` or `2`. `0` disables quantization during communication, and `2` enables `torch.int8` quantization during communication. The value `2` is supported only when `comm_alg` is set to `"hierarchy"`, or when `HCCL_INTRA_PCIE_ENABLE=1`, `HCCL_INTRA_ROCE_ENABLE=0`, and the driver version is not earlier than 25.0.RC1.1.
    <!-- end id44 -->
    <!-- npu="A3" id45 -->
    - Atlas A3 products: The value can be `0` or `2`. `0` disables quantization during communication, and `2` enables `torch.int8` quantization during communication. `torch.int8` quantization can be enabled only when `tp_world_size` is not `2`.
    <!-- end id45 -->
    <!-- npu="950" id46 -->
    - Ascend 950DT products: The value range is 0, 2, 3, or 4. 0 indicates no quantization; 2 indicates `torch.int8` quantization; 3 indicates mxfp quantization with output type `torch.float8_e5m2`; 4 indicates mxfp quantization with output type `torch.float8_e4m3fn`.
    <!-- end id46 -->

- **`comm_alg`** (`str`): **Optional**. Communication-optimized memory-layout algorithm.

    <!-- npu="910b" id47 -->
    - Atlas A2 products: The current version supports `""`, `"fullmesh"`, and `"hierarchy"`. You are advised to use `"hierarchy"` with driver version 25.0.RC1.1 or later.
        - When setting HCCL_INTRA_PCIE_ENABLE=1 and HCCL_INTRA_ROCE_ENABLE=0, call the "hierarchy" algorithm. Otherwise, call the "fullmesh" algorithm. This method is not recommended.
        - `"fullmesh"`: Token data is sent directly back to the target rank through RDMA.
        - `"hierarchy"`: Token data is transmitted in two stages: intra-server and inter-server. The same token data is first aggregated and summed within a server, and then transmitted across servers to reduce the data volume of inter-server communication.
    <!-- end id47 -->
    <!-- npu="A3" id48 -->
    - Atlas A3 products: This parameter is not supported currently. Use the default value.
    <!-- end id48 -->
    <!-- npu="950" id75 -->
    - Ascend 950DT products: The default value is `""`, which uses UB Memory communication. Starting from CANN 9.3.0, this parameter can be set to `"hierarchy"`. It does not support `"fullmesh_v1"` or `"fullmesh_v2"`: fullmesh templates are configured only on the paired Dispatch side. When the paired Dispatch is configured with `comm_alg` as `"fullmesh_v1"` or `"fullmesh_v2"`, this API still uses the default empty `comm_alg`.
    <!-- end id75 -->

- **`zero_expert_num`** (`int`): **Optional**. Number of zero experts.

    <!-- npu="910b" id49 -->
    - Atlas A2 products: Not supported in the current version. Pass `0`.
    <!-- end id49 -->
    <!-- npu="950,A3" id50 -->
    - Atlas A3 products, Ascend 950DT products: The value range is [0, MAX_INT32), where MAX_INT32 = 2^31 - 1. Valid zero-expert IDs are in the range [moe_expert_num, moe_expert_num+zero_expert_num).
    <!-- end id50 -->

- **`copy_expert_num`** (`int`): **Optional**. Number of copy experts.

    <!-- npu="910b" id51 -->
    - Atlas A2 products: Not supported in the current version. Pass `0`.
    <!-- end id51 -->
    <!-- npu="950,A3" id52 -->
    - Atlas A3 products, Ascend 950DT products: The value range is [0, MAX_INT32), where MAX_INT32 = 2^31 - 1. Valid copy-expert IDs are in the range [moe_expert_num+zero_expert_num, moe_expert_num+zero_expert_num+copy_expert_num).
    <!-- end id52 -->

- **`const_expert_num`** (`int`): **Optional**. Number of constant experts.

    <!-- npu="910b" id53 -->
    - Atlas A2 products: Not supported in the current version. Pass `0`.
    <!-- end id53 -->
    <!-- npu="950,A3" id54 -->
    - Atlas A3 products, Ascend 950DT products: The value range is [0, MAX_INT32), where MAX_INT32 = 2^31 - 1. Valid constant-expert IDs are in the range [moe_expert_num+zero_expert_num+copy_expert_num, moe_expert_num+zero_expert_num+copy_expert_num+const_expert_num).
    <!-- end id54 -->

- **`enable_pre_reduce`** (`bool`): **Optional**. Defaults to `True`, indicating whether to perform pre-reduction before cross-server communication.

    <!-- npu="950" id76 -->
    - Ascend 950DT products: In the RoCE hierarchical communication scenario with `comm_alg="hierarchy"`, `True` indicates that the expert results for the same token are weighted and reduced within the server first, and then the local result is sent across servers. `False` indicates that pre-reduction is not performed; expert results are sent across servers first, and weighted reduction is completed at the token source.
    <!-- end id76 -->
    - In other scenarios, use the default value `True`. This parameter must remain consistent across all cards in the same EP communication domain.
    - When set to `False`, CANN must provide the `aclnnMoeDistributeCombineV6` API; otherwise, the call reports an error. Use an operator package from CANN 9.3.0 or later that provides this API and supports the corresponding scenario. When the default value `True` is used, the fallback logic to the earlier Combine API is retained, and the other parameters must still meet the constraints of the corresponding CANN version.

## Return Values

`Tensor`

Processed tokens. This parameter must be 2D with shape `(BS, H)`. The data type can be `torch.bfloat16` or `torch.float16`. The data type must be identical to that of the input `expand_x`. The data layout can be ND. Non-contiguous tensors are not supported.

## Constraints

- This API can be used in inference scenarios.
- Communication mode constraints:

    <!-- npu="950" id55 -->
    - Ascend 950DT products: Uses UB Memory communication by default. Starting from CANN 9.3.0, when `comm_alg="hierarchy"`, it uses intra-server UB Memory and inter-server RoCE communication, and the corresponding network and topology configurations must be completed in advance.
        - In the RoCE hierarchical communication scenario, `shared_expert_x`, `elastic_info`, and `performance_info` must be passed as `None`, and shared-expert cards are not supported. Pass `expand_scales` according to the pre-reduction mode requirements above.
    <!-- end id55 -->

- This API supports graph mode. `npu_moe_distribute_dispatch_v2` and `npu_moe_distribute_combine_v2` must be used together.
- Element values inside the `assist_info_for_combine`, `ep_recv_counts`, `tp_recv_counts`, and `expand_scales` tensors output by `npu_moe_distribute_dispatch_v2` can vary across different product models, communication algorithms, or software versions. When using this API, pass these tensors directly to the corresponding parameters of `npu_moe_distribute_combine_v2`. Other service logic of the model must not depend on them.
- The values of the `group_ep`, `ep_world_size`, `moe_expert_num`, `group_tp`, `tp_world_size`, `expert_shard_type`, `shared_expert_num`, `shared_expert_rank_num`, `global_bs`, and `comm_alg` parameters must remain identical across all ranks during the API call. In addition, the values of `group_ep`, `ep_world_size`, `group_tp`, `tp_world_size`, `expert_shard_type`, `global_bs`, and `comm_alg` must also remain identical across different layers in the network and must match the corresponding parameters in [torch_npu.npu_moe_distribute_dispatch_v2](torch_npu-npu_moe_distribute_dispatch_v2.md). When the paired Dispatch API configures `comm_alg` as `"fullmesh_v1"` or `"fullmesh_v2"` (supported only by Dispatch), this API still uses the default empty `comm_alg`; this difference is part of the paired use convention.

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
        - Atlas A2 products: The range of values for `H` is as shown below:
            - When `comm_alg` is set to `"fullmesh"`, the value range of `H` is (0, 7168], and `H` must be a multiple of 32.
            - When `comm_alg` is set to `"hierarchy"` and the driver version is not earlier than 25.0.RC1.1, the value range of `H` is (0, 10 * 1024], and `H` must be a multiple of 32.
        <!-- end id57 -->
        <!-- npu="950,A3" id58 -->
        - Atlas A3 products, Ascend 950DT products: The value range is [1024, 8192].
        <!-- end id58 -->

    - `BS`: Number of tokens to be sent.

        <!-- npu="910b" id59 -->
        - Atlas A2 products: The value range is 0 < BS <= 256.
        <!-- end id59 -->
        <!-- npu="950,A3" id60 -->
        - Atlas A3 products, Ascend 950DT products: The value range is 0 < BS <= 512.
        <!-- end id60 -->

    - `K`: Number of top-K experts selected. The value range is 0 < `K` <= 16, and the condition 0 < `K` <= `moe_expert_num + zero_expert_num + copy_expert_num + const_expert_num` must be satisfied.

        <!-- npu="950" id73 -->
        - Ascend 950DT products: 0 < K <= 32 is supported in non-hierarchical scenarios without fusing AddRmsNorm; other scenarios support 0 < K <= 16. When K > 16, the paired Dispatch must use the `fullmesh_v2` template, and you are advised to explicitly set `comm_alg="fullmesh_v2"`.
        <!-- end id73 -->
    - `server_num`: Number of server nodes. Valid values are `2`, `4`, or `8`.

        <!-- npu="910b" id61 -->
        - Atlas A2 products: This variable is used only in shapes for this scenario.
        <!-- end id61 -->

    - `local_expert_num`: Number of experts on the current rank.
        - For shared-expert ranks, `local_expert_num = 1`.
        - For MoE expert ranks, `local_expert_num = moe_expert_num/(ep_world_size - shared_expert_rank_num)`. When `local_expert_num > 1`, communication in the TP domain is not supported.

        <!-- npu="A3" id62 -->
        - Atlas A3 products: The condition `0 < local_expert_num * ep_world_size <= 2048` must be satisfied.
        <!-- end id62 -->
        <!-- npu="950" id71 -->
        - Ascend 950DT products: The condition `0 < local_expert_num * ep_world_size <= 4096` must be satisfied.
        <!-- end id71 -->

- HCCL communication domain buffer size:

    Before calling this API, verify that the configured HCCL communication domain buffer size is reasonable. The unit is MB, and the default value is `200` MB if not configured.

    <!-- npu="910b" id63 -->
    - Atlas A2 products: This scenario supports configuration through the `HCCL_BUFFSIZE` environment variable.
        - When `comm_alg` is configured as "": Only under this configuration will HCCL_INTRA_PCIE_ENABLE and HCCL_INTRA_ROCE_ENABLE take effect, and the selection of the "fullmesh" or "hierarchy" scheme will follow the configuration of HCCL_INTRA_PCIE_ENABLE and HCCL_INTRA_ROCE_ENABLE.
        - When `comm_alg` is set to `"fullmesh"`: The configured size must be greater than or equal to `2 * (BS * ep_world_size * min(local_expert_num, K) * H * sizeof(torch.uint16) + 2 MB)`.
        - When `comm_alg` is set to `"hierarchy"`: The configured size must be equal to `moe_expert_num * BS * (H * sizeof(dtype_x) + 4 * ((K + 7) / 8 * 8) * sizeof(torch.uint32)) + 4 MB + 100 MB`, and the condition `moe_expert_num / (ep_world_size - shared_expert_rank_num) <= 24` is not required.
    <!-- end id63 -->
    <!-- npu="A3" id64 -->
    - Atlas A3 products: This scenario supports not only configuration through the environment variable HCCL_BUFFSIZE, but also through hccl_buffer_size (refer to the "Performance Tuning > Performance Tuning Methods > Communication Optimization > Optimization Methods > hccl_buffer_size" section in [PyTorch Training Model Migration and Optimization](https://hiascend.com/document/redirect/canncommercial-ptmigr)).
        - Within the EP communication domain: The configured size must be greater than or equal to 2, and it must satisfy the condition `>= 2 * (local_expert_num * max_bs * ep_world_size * Align512(Align32(2 * h) + 64) + (K + shared_expert_num) * max_bs * Align512(2 * h))`.
        - Within the TP communication domain: The value must be greater than or equal to `(A * Align512(Align32(h * 2) + 44) + A * Align512(h * 2)) * 2`.
        - The alignment functions are defined as follows: 480Align512(x) = ((x+480-1)/480) \* 512, Align512(x) = ((x+512-1)/512) \* 512, and Align32(x) = ((x+32-1)/32) \* 32.
    <!-- end id64 -->
    <!-- npu="950" id65 -->
    - Ascend 950DT products: The value must be >= 2. Each communication domain occupies one group of memory of 2 \* HCCL\_BUFFSIZE, where the first 1 MB is the status area, and the data window must also reserve an ep\_world\_size \* 1 KB rank offset area. The following constraints must be satisfied:
        - When the paired Dispatch API sets `comm_alg` to "fullmesh\_v1" (this API uses the default empty `comm_alg`): 2 \* HCCL\_BUFFSIZE \* 1 MB \>= 2 \* \(local\_expert\_num\*max\_bs\*ep\_world\_size\*Align512\(Align32\(2\*H\)+44\)+\(K+shared\_expert\_num\)\*max\_bs\*480Align512\(2\*H\)\) + ep\_world\_size \* 1 KB + 1 MB.
        - When the paired Dispatch API sets `comm_alg` to "fullmesh\_v2" or "" (this API uses the default empty `comm_alg`): 2 \* HCCL\_BUFFSIZE \* 1 MB \>= 2 \* \(local\_expert\_num\*max\_bs\*ep\_world\_size\*480Align512\(Align32\(2\*H\)+44\)+\(K+shared\_expert\_num\)\*max\_bs\*480Align512\(2\*H\)\) + ep\_world\_size \* 1 KB + 1 MB.
        - When the Dispatch API's `comm_alg` is "", the fullmesh\_v2 template is used by default.
        - Where 480Align512(x) = ((x+480-1)/480)\*512, Align512(x) = ((x+512-1)/512)\*512, and Align32(x) = ((x+32-1)/32)\*32.
        - When the paired Dispatch API has `quant_mode` set to 0 (non-quantized) and valid data is passed in `scales`, the length of each token in the formulas is max(Align32(2\*H)+44, Align32(Align32(2\*H)+4\*H)+16), aligned to 512 B for fullmesh\_v1 or 480 B for fullmesh\_v2.
    <!-- end id65 -->

<!-- npu="910b" id66 -->
- Atlas A2 products: These environment variables are no longer recommended. You are advised to set `comm_alg` to `"hierarchy"`.
<!-- end id66 -->
- Communication domain usage constraints:
    - The `npu_moe_distribute_dispatch_v2` and `npu_moe_distribute_combine_v2` operators within a single model must operate in the same EP communication domain, which must not include other operators.
    - The `npu_moe_distribute_dispatch_v2` and `npu_moe_distribute_combine_v2` operators within a single model must either operate in the same TP communication domain or both operate without a TP communication domain. When a TP communication domain is involved, this domain must not include other operators.

    <!-- npu="A3" id67 -->
    - Atlas A3 products: Nodes in a communication domain must reside within the same SuperPoD. Cross-SuperPoD deployment is not supported.
    <!-- end id67 -->

<!-- npu="910b" id68 -->
- Networking constraints:

    - Atlas A2 products: In multi-server deployments, only switch-based networking is supported. Direct server-to-server connections are not supported.
<!-- end id68 -->

- In the formula, "/" indicates integer division.

## Example

- Single-operator call

  The Dispatch in the example uses `quant_mode=2` for dynamic quantization. When `is_dispatch_scales=True`, optional `scales` can be passed in. `input_dtype` is set to `torch.bfloat16` for preparing the input tensor and converting the dequantized result back to this type.

    ```python
    # First dispatch the tokens to each expert, then use the returned routing information and counts to perform the combine.
    import os
    import torch
    import random
    import torch_npu
    import numpy as np
    from torch.multiprocessing import Process
    import torch.distributed as dist
    from torch.distributed import ReduceOp

    # Control mode
    quant_mode = 2
    is_dispatch_scales = True
    input_dtype = torch.bfloat16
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
    zero_expert_num = 1
    copy_expert_num = 1
    const_expert_num = 1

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
            expand_x, dynamic_scales, expand_idx,
            expert_token_nums, ep_recv_counts, tp_recv_counts, _
        ) = torch_npu.npu_moe_distribute_dispatch_v2(**dispatch_kwargs_before)
        return expand_x, dynamic_scales, expand_idx, expert_token_nums, ep_recv_counts, tp_recv_counts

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
        rank = rank + dev_num * server_index
        dist.init_process_group(backend='hccl', rank=rank, world_size=world_size, init_method=f'tcp://{master_ip}:{port}')
        ep_group, tp_group = get_new_group(rank)
        ep_hcomm_info = get_hcomm_info(rank, ep_group)
        tp_hcomm_info = get_hcomm_info(rank, tp_group)
        # Create input tensors
        x = torch.randn(bs, h, dtype=input_dtype).npu()
        expert_ids = torch.tensor([[5, 7, 17, 4, 2, 6, 11, 16],
                                [10, 12, 13, 15, 19, 4, 18, 1],
                                [19, 33, 1, 17, 9, 5, 0, 32],
                                [19, 11, 17, 0, 10, 5, 7, 9],
                                [10, 16, 11, 17, 33, 8, 9, 3],
                                [12, 19, 5, 7, 1, 3, 18, 16],
                                [11, 9, 13, 16, 12, 33, 17, 14],
                                [16, 4, 9, 5, 0, 10, 11, 17]], dtype=torch.int32).npu()
        expert_scales = torch.randn(bs, k, dtype=torch.float32).npu()
        scales_shape = (1 + moe_expert_num, h) if shared_expert_rank_num else (moe_expert_num, h)
        if is_dispatch_scales:
            scales = torch.randn(scales_shape, dtype=torch.float32).npu()
        else:
            scales = None
        const_expert_alpha_1 = gen_const_expert_alpha_1().npu()
        const_expert_alpha_2 = gen_const_expert_alpha_2().npu()
        const_expert_v = gen_const_expert_v().npu()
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
                                                ori_x=x,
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

        print("run npu success.")
    ```

- Graph mode call

    ```python
    # First dispatch the tokens to each expert, then use the returned routing information and counts to perform the combine.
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
    quant_mode = 2
    is_dispatch_scales = True
    input_dtype = torch.bfloat16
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
    zero_expert_num = 1
    copy_expert_num = 1
    const_expert_num = 1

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
                ori_x=x,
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
            expand_x, dynamic_scales, expand_idx,
            expert_token_nums, ep_recv_counts, tp_recv_counts, _
        ) = torch_npu.npu_moe_distribute_dispatch_v2(**dispatch_kwargs_before)
        return expand_x, dynamic_scales, expand_idx, expert_token_nums, ep_recv_counts, tp_recv_counts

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
        rank = rank + dev_num * server_index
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
        const_expert_alpha_1 = gen_const_expert_alpha_1().npu()
        const_expert_alpha_2 = gen_const_expert_alpha_2().npu()
        const_expert_v = gen_const_expert_v().npu()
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

        print("run npu success.")
    ```
