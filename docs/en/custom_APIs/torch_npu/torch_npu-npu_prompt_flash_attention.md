# torch_npu.npu_prompt_flash_attention

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id19 -->
- <term>Atlas inference products</term>: Supported
<!-- end id19 -->

## Function

- Description: Full Flash Attention (FA) implementation.

- Formulas:

$$
atten\_out = softmax\left(scale \cdot (Q \cdot K) + atten\_mask\right) \cdot V
$$

## Prototype

```python
torch_npu.npu_prompt_flash_attention(query, key, value, *, pse_shift=None, padding_mask=None, atten_mask=None, actual_seq_lengths=None, deq_scale1=None, quant_scale1=None, deq_scale2=None, quant_scale2=None, quant_offset2=None, num_heads=1, scale_value=1.0, pre_tokens=2147483647, next_tokens=0, input_layout="BSH",num_key_value_heads=0, actual_seq_lengths_kv=None, sparse_mode=0) -> Tensor
```

## Parameters

- **`query`** (`Tensor`): Required. Input $Q$ in the formulas. The data type must satisfy type deduction rules to remain identical to the data types of `key` and `value`. Non-contiguous tensors are not supported. The data layout can be ND.
    <!-- npu="310p" id20 -->
    - Atlas inference products: The data type can be `torch.float16`.
    <!-- end id20 -->

    <!-- npu="910b" id3 -->
    - Atlas A2 products: The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`.
    <!-- end id3 -->
    <!-- npu="A3" id4 -->
    - Atlas A3 products: The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`.
    <!-- end id4 -->

- **`key`** (`Tensor`): Required. Input $K$ in the formulas. The data type must satisfy type deduction rules to remain identical to the data types of `query` and `value`. Non-contiguous tensors are not supported. The data layout can be ND.
    <!-- npu="310p" id21 -->
    - Atlas inference products: The data type can be `torch.float16`.
    <!-- end id21 -->

    <!-- npu="910b" id5 -->
    - Atlas A2 products: The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`.
    <!-- end id5 -->
    <!-- npu="A3" id6 -->
    - Atlas A3 products: The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`.
    <!-- end id6 -->

- **`value`** (`Tensor`): Required. Input $V$ in the formulas. The data type must satisfy type deduction rules to remain identical to the data types of `query` and `key`. Non-contiguous tensors are not supported. The data layout can be ND.
    <!-- npu="310p" id22 -->
    - Atlas inference products: The data type can be `torch.float16`.
    <!-- end id22 -->

    <!-- npu="910b" id7 -->
    - Atlas A2 products: The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`.
    <!-- end id7 -->
    <!-- npu="A3" id8 -->
    - Atlas A3 products: The data type can be `torch.float16`, `torch.bfloat16`, or `torch.int8`.
    <!-- end id8 -->

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.

- **`pse_shift`** (`Tensor`): Optional. Non-contiguous tensors are not supported. The data layout can be ND. The input shape must be `(B, N, Q_S, KV_S)` or `(1, N, Q_S, KV_S)`, where `Q_S` represents `S` in the shape of `query`, and `KV_S` represents `S` in the shapes of `key` and `value`. If `KV_S` of `pse_shift` is not 32-byte aligned, padding to 32 bytes is recommended to improve performance. There are no specific requirements for the padding values of the padded portion. This parameter can be set to `None` if this feature is not used. For details about the overall constraints, see [Constraints](#section12345537164214).
    <!-- npu="310p" id23 -->
    - Atlas inference products: this parameter is not supported currently.
    <!-- end id23 -->

    <!-- npu="910b" id9 -->
    - Atlas A2 products: The data type can be `torch.float16` or `torch.bfloat16`. When `pse_shift` is `torch.float16`, `query` must be `torch.float16` or `torch.int8`. When `pse_shift` is `torch.bfloat16`, `query` must be `torch.bfloat16`. When `query`, `key`, and `value` are `torch.float16` and `pse_shift` exists, the high-precision mode is used by default.
    <!-- end id9 -->
    <!-- npu="A3" id10 -->
    - Atlas A3 products: The data type can be `torch.float16` or `torch.bfloat16`. When `pse_shift` is `torch.float16`, `query` must be `torch.float16` or `torch.int8`. When `pse_shift` is `torch.bfloat16`, `query` must be `torch.bfloat16`. When `query`, `key`, and `value` are `torch.float16` and `pse_shift` exists, the high-precision mode is used by default.
    <!-- end id10 -->

- **`padding_mask`**: Reserved parameter, currently not used. Retain the default value.
- **`atten_mask`** (`Tensor`): Optional. Inverse triangular mask matrix where the lower triangle is all zeros and the upper triangle is negative infinity, $atten\_mask$ in the formula. The data type can be `torch.bool`, `torch.int8`, or `torch.uint8`. The data layout can be ND. Non-contiguous tensors are not supported. This parameter can be set to `None` if this feature is not used. Recommended shapes are `(Q_S, KV_S)`, `(B, Q_S, KV_S)`, `(1, Q_S, KV_S)`, `(B, 1, Q_S, KV_S)`, or `(1, 1, Q_S, KV_S)`, where `Q_S` represents `S` in the shape of `query`, and `KV_S` represents `S` in the shapes of `key` and `value`. In scenarios where `KV_S` of `atten_mask` is not 32-byte aligned, padding to 32 bytes is recommended to improve performance. Redundant elements must be padded with `1`. For details about the overall constraints, see [Constraints](#section12345537164214).
- **`actual_seq_lengths`** (`List[int]`): Optional. Valid sequence length of `query` in different batches. The data type can be `torch.int64`. If `actual_seq_lengths` is not provided or is passed as `None`, the sequence length of `query` will be used. Restriction: The valid sequence length of each batch in this parameter should not exceed the sequence length of the corresponding batch in `query`. If the passed length of `seqlen` is 1, the same `seqlen` will be used for each batch. If the length is greater than or equal to the number of batches, the first batches' number of `seqlen` will be taken. Other lengths are not supported.
    <!-- npu="310p" id24 -->
    - Atlas inference products: this parameter is not supported currently.
    <!-- end id24 -->

    <!-- npu="910b" id11 -->
    - Atlas A2 products: the TND layout is supported. When the `input_layout` of `query` is TND, this input parameter must be passed, and the number of its elements is used as the Batch value. The value of each element in this input parameter indicates the sum of the seqlens of the current batch and all preceding batches. Therefore, the value of the latter element must be greater than or equal to that of the former element, and negative values must not occur.
    <!-- end id11 -->
    <!-- npu="A3" id12 -->
    - Atlas A3 products: the TND layout is supported. When the `input_layout` of `query` is TND, this input parameter must be passed, and the number of its elements is used as the Batch value. The value of each element in this input parameter indicates the sum of the seqlens of the current batch and all preceding batches. Therefore, the value of the latter element must be greater than or equal to that of the former element, and negative values must not occur.
    <!-- end id12 -->

- **`deq_scale1`** (`Tensor`): Optional. Dequantization factor after BMM1. `pertensor` mode is supported. The data type can be `torch.uint64` or `torch.float32`. The data layout can be ND. This parameter can be set to `None` if this feature is not used. Atlas inference accelerator cards: This parameter is not supported currently.
    <!-- npu="310p" id25 -->
    - Atlas inference products: this parameter is not supported currently.
    <!-- end id25 -->
- **`quant_scale1`** (`Tensor`): Optional. Quantization factor before BMM2. `pertensor` mode is supported. The data type can be `torch.float32`. The data layout can be ND. This parameter can be set to `None` if this feature is not used. Atlas inference accelerator cards: This parameter is not supported currently.
    <!-- npu="310p" id26 -->
    - Atlas inference products: this parameter is not supported currently.
    <!-- end id26 -->
- **`deq_scale2`** (`Tensor`): Optional. Dequantization factor after BMM2. `pertensor` mode is supported. The data type can be `torch.uint64` or `torch.float32`. The data layout can be ND. This parameter can be set to `None` if this feature is not used. Atlas inference accelerator cards: This parameter is not supported currently.
    - Atlas inference products: this parameter is not supported currently.
- **`quant_scale2`** (`Tensor`): Optional. Output quantization factor. The data layout can be ND. `pertensor` and `perchannel` modes are supported. This parameter can be set to `None` if this feature is not used.
    <!-- npu="310p" id27 -->
    - Atlas inference products: this parameter is not supported currently.
    <!-- end id27 -->

    <!-- npu="910b" id13 -->
    - Atlas A2 products: The data type can be `torch.float32` or `torch.bfloat16`. When the input is `torch.bfloat16`, both `torch.float32` and `torch.bfloat16` are supported. Otherwise, only `torch.float32` is supported. In the perchannel format, when the output layout is $BSH$, the product of all dimensions of `quant_scale2` must be equal to $H$; for other layouts, the product must be equal to $N*D$. When the output layout is $BSH$, the shape of `quant_scale2` is recommended to be $(1, 1, H)$ or $(H,)$. When the output is $BNSD$, $(1, N, 1, D)$ or $(N, D)$ is recommended. When the output is $BSND$, $(1, 1, N, D)$ or $(N, D)$ is recommended.
    <!-- end id13 -->
    <!-- npu="A3" id14 -->
    - Atlas A3 products: The data type can be `torch.float32` or `torch.bfloat16`. When the input is `torch.bfloat16`, both `torch.float32` and `torch.bfloat16` are supported. Otherwise, only `torch.float32` is supported. In the perchannel format, when the output layout is $BSH$, the product of all dimensions of `quant_scale2` must be equal to $H$; for other layouts, the product must be equal to $N*D$. When the output layout is $BSH$, the shape of `quant_scale2` is recommended to be $(1, 1, H)$ or $(H,)$. When the output is $BNSD$, $(1, N, 1, D)$ or $(N, D)$ is recommended. When the output is $BSND$, $(1, 1, N, D)$ or $(N, D)$ is recommended.
    <!-- end id14 -->

- **`quant_offset2`** (`Tensor`): Optional. Output quantization offset. `pertensor` and `perchannel` modes are supported. The data layout can be ND. If `quant_offset2` is provided, its data type and shape must be identical to those of `quant_scale2`. This parameter can be set to `None` if this feature is not used.
    <!-- npu="310p" id28 -->
    - Atlas inference products: this parameter is not supported currently.
    <!-- end id28 -->

    <!-- npu="910b" id15 -->
    - Atlas A2 products: The data type can be `torch.float32` or `torch.bfloat16`.
    <!-- end id15 -->
    <!-- npu="A3" id16 -->
    - Atlas A3 products: The data type can be `torch.float32` or `torch.bfloat16`.
    <!-- end id16 -->

- **`num_heads`** (`int`): Optional. Number of heads in `query`, passed as a Python `int`. The default value is `1`, with a range of 1 to 256 (the N axis must be less than or equal to 256).
- **`scale_value`** (`float`): Optional. Scaling factor serving as the scalar value of Muls in the computation flow, $scale$ in the formula. The value is typically the reciprocal of the square root of $d$. The data type can be `float`. Its data type and the data type of `query` must meet the type deduction rules. The default value is `1.0`.
- **`pre_tokens`** (`int`): Optional. Number of preceding tokens to associate in attention computation for sparse computation. The data type can be `int64`. The default value is `2147483647`. Only the default value `2147483647` is supported for Atlas inference accelerator cards.
    <!-- npu="310p" id29 -->
    - Atlas inference products: Only supports the default value 2147483647.
    <!-- end id29 -->
- **`next_tokens`** (`int`): Optional. Number of subsequent tokens to associate in attention computation for sparse computation. The data type can be `int64`. The default value is `0`. Only `0` and `2147483647` are supported for Atlas inference accelerator cards.
    <!-- npu="310p" id30 -->
    - Atlas inference products: only 0 and 2147483647 are supported.
    <!-- end id30 -->
- **`input_layout`** (`str`): An optional parameter used to identify the data layout format for `query`, `key`, and `value`. Currently supports $BSH$, $BSND$, $BNSD$, $BNSD\_BSND$ (when input is $BNSD$, the output format is $BSND$). The default value is `'BSH'`. Atlas A2 and Atlas A3 products also support `TND`, in which case you must pass `actual_seq_lengths` and `actual_seq_lengths_kv` to specify the sequence length.
- **`num_key_value_heads`** (`int`): Optional. Number of heads in `key` and `value`, used to support GQA (Grouped-Query Attention) scenarios. GQA is a compromise between MHA (Multi-Head Attention) and MQA (Multi-Query Attention): multiple query heads share the same set of key/value heads, significantly reducing KV cache memory usage and memory overhead while keeping model performance close to MHA, passed via Python `int`. The default value is `0`, meaning the number of heads in `key`/`value` and `query` is equal. Limitation: `num_key_value_heads` must evenly divide `num_heads`. The ratio of `num_heads` to `num_key_value_heads` must not exceed 64, and in scenarios like $BSND$, $BNSD$, $BNSD\_BSND$, the value must match the $N$ axis shape value of `key`/`value` in shape. Otherwise, an error will be reported.
    <!-- npu="310p" id32 -->
    - Atlas inference products: only the default value `0` is supported.
    <!-- end id32 -->
- **`actual_seq_lengths_kv`** (`List[int]`): Optional. Valid `seqlenKV` of `key`/`value` in different batches. The data type can be `torch.int64`. Constraint: For each batch in this input, the valid seqlenKV should not exceed the seqlenKV of the corresponding batch in `key`/`value`. If the passed length of seqlenKV is 1, the same seqlenKV is used for each batch. If the length is greater than or equal to the number of batches, the first number of seqlenKV equal to the batch count is taken. Other lengths are not supported.
    <!-- npu="310p" id31 -->
    - Atlas inference products: this parameter is not supported currently.
    <!-- end id31 -->

    <!-- npu="910b" id17 -->
    - Atlas A2 products: the TND layout is supported. When the input_layout of key/value is TND, this input parameter must be passed, and the number of its elements is used as the Batch value. The value of each element in this input parameter indicates the sum of the seqlens of the current batch and all preceding batches. Therefore, the value of the latter element must be greater than or equal to that of the former element, and no negative values are allowed.
    <!-- end id17 -->
    <!-- npu="A3" id18 -->
    - Atlas A3 products: the TND layout is supported. When the input_layout of key/value is TND, this input parameter must be passed, and the number of its elements is used as the Batch value. The value of each element in this input parameter indicates the sum of the seqlens of the current batch and all preceding batches. Therefore, the value of the latter element must be greater than or equal to that of the former element, and no negative values are allowed.
    <!-- end id18 -->

- **`sparse_mode`** (`int`): Optional. Sparsification mode. The data type can be `int64`. The default value is `0`. For details about overall constraints, see [Constraints](#section12345537164214). Only the default value `0` is supported for Atlas inference accelerator cards.

    <!-- npu="310p" id33 -->
    - Atlas inference products: only the default value `0` is supported.
    <!-- end id33 -->
    - When `sparse_mode` is 0, it indicates the `defaultMask` mode. If `atten_mask` is not passed, no mask operation is performed, and `pre_tokens` and `next_tokens` are ignored (set to `INT_MAX` internally). If it is passed, the complete `atten_mask` matrix $(S1 * S2)$ must be passed, indicating that the part between `pre_tokens` and `next_tokens` must be computed. The case where an entire row of the part of the input mask matrix participating in the computation is 1 is not supported.
    - When `sparse_mode` is 1, it indicates `allMask`. The case where an entire row of the part of the input mask matrix participating in the computation is 1 is not supported.
    - When `sparse_mode` is 2, it indicates the `leftUpCausal` mask mode, and the optimized `atten_mask` matrix (2048*2048) must be passed.
    - When `sparse_mode` is 3, it indicates the `rightDownCausal` mask mode, which corresponds to the lower-triangular scenario divided by the left vertex, and the optimized `atten_mask` matrix (2048*2048) must be passed.
    - When `sparse_mode` is 4, it indicates the `band` mask mode, and the optimized `atten_mask` matrix (2048*2048) must be passed.
    - When `sparse_mode` is 5, 6, 7, or 8, it indicates `prefix`, `global`, `dilated`, or `block_local` respectively. None of them are supported currently.

## Return Values

`Tensor`

$atten\_out$ in the formulas, representing the final computation result. When `input_layout` is $BNSD\_BSND$, the shape of the input `query` is $BNSD$ and the output shape is $BSND$. In other cases, the shape is the same as the shape of `query`.

## Constraints<a name="section12345537164214"></a>

- This API can be used in inference scenarios.
- This API supports graph mode.
- When this API is used together with PyTorch, ensure that the CANN package versions match the PyTorch package versions.
- Handling of empty input parameters: The operator needs to check internally whether the parameter `query` is empty. If it is empty, it should return directly. If `query` is a non-empty tensor while `key` and `value` are empty tensors (that is, $S2$ is 0), the output with the corresponding shape should be filled with all zeros (fill `atten_out`). When `atten_out` is an empty tensor, the framework will handle it.
- Usage constraints for `query`, `key`, and `value` inputs

    <a name="en-us_topic_0000001798619409_table382212695610"></a>
    <table><thead align="left"><tr id="en-us_topic_0000001798619409_row1882282685619"><th class="cellrowborder" valign="top" width="30.570000000000004%" id="mcps1.1.3.1.1"><p id="en-us_topic_0000001798619409_p182262616569"><a name="en-us_topic_0000001798619409_p182262616569"></a><a name="en-us_topic_0000001798619409_p182262616569"></a>Product Model</p>
    </th>
    <th class="cellrowborder" valign="top" width="69.43%" id="mcps1.1.3.1.2"><p id="en-us_topic_0000001798619409_p1682262645612"><a name="en-us_topic_0000001798619409_p1682262645612"></a><a name="en-us_topic_0000001798619409_p1682262645612"></a>Axis Constraints</p>
    </th>
    </tr>
    </thead>
    <tbody><tr id="en-us_topic_0000001798619409_row88221926155613"><td class="cellrowborder" valign="top" width="30.570000000000004%" headers="mcps1.1.3.1.1 "><p id="en-us_topic_0000001798619409_p282310268569"><a name="en-us_topic_0000001798619409_p282310268569"></a><a name="en-us_topic_0000001798619409_p282310268569"></a><span id="en-us_topic_0000001798619409_ph999933035615"><a name="en-us_topic_0000001798619409_ph999933035615"></a><a name="en-us_topic_0000001798619409_ph999933035615"></a><a name="en-us_topic_0000001798619409_en-us_topic_0000001312391781_term15651172142210_16"></a><a name="en-us_topic_0000001798619409_en-us_topic_0000001312391781_term15651172142210_16"></a>Atlas inference products</span></p>
    </td>
    <td class="cellrowborder" valign="top" width="69.43%" headers="mcps1.1.3.1.2 "><a name="en-us_topic_0000001798619409_ul849244711561"></a><a name="en-us_topic_0000001798619409_ul849244711561"></a><ul id="en-us_topic_0000001798619409_ul849244711561"><li>The B-axis value can be less than or equal to 128. </li><li>The N-axis value can be less than or equal to 256. </li><li>The S-axis value can be less than or equal to 65535. </li><li>The D-axis value can be less than or equal to 512.</li></ul>
    </td>
    </tr>
    <tr id="en-us_topic_0000001798619409_row1782312260569"><td class="cellrowborder" valign="top" width="30.570000000000004%" headers="mcps1.1.3.1.1 "><p id="en-us_topic_0000001798619409_p128231426175620"><a name="en-us_topic_0000001798619409_p128231426175620"></a><a name="en-us_topic_0000001798619409_p128231426175620"></a><span id="en-us_topic_0000001798619409_ph12807852115620"><a name="en-us_topic_0000001798619409_ph12807852115620"></a><a name="en-us_topic_0000001798619409_ph12807852115620"></a><a name="en-us_topic_0000001798619409_en-us_topic_0000001312391781_term11962195213215_7"></a><a name="en-us_topic_0000001798619409_en-us_topic_0000001312391781_term11962195213215_7"></a>Atlas A2 products</span></p>
    <p id="en-us_topic_0000001798619409_p16629103195810"><a name="en-us_topic_0000001798619409_p16629103195810"></a><a name="en-us_topic_0000001798619409_p16629103195810"></a><span id="en-us_topic_0000001798619409_ph1464135665612"><a name="en-us_topic_0000001798619409_ph1464135665612"></a><a name="en-us_topic_0000001798619409_ph1464135665612"></a><a name="en-us_topic_0000001798619409_en-us_topic_0000001312391781_term1253731311225_7"></a><a name="en-us_topic_0000001798619409_en-us_topic_0000001312391781_term1253731311225_7"></a>Atlas A3 products</span></p>
    </td>
    <td class="cellrowborder" Walin="top" width="69.43%" headers="MMCPS1.1.3.1.2 "><a name="ZH-cn_topic_0000001798619409_ul103175710575"></a><a name="ZH-cn_topic_0000001798619409_ul103175710575"></a><ul id="en-us_topic_0000001798619409_ul103175710575"> <li>supports B-axis less than or equal to 65536 (64k), and D-axis 32-byte misaligned only up to 128. </li><li>Supports N-axis sizes less than or equal to 256. </li><li>Supports S-axis less than or equal to 20971520 (20M). In long sequence scenarios, if the computational load is too high, the PFA operator may time out (an AI Core error type error, errorStr is timeout or trap error). In this case, you are advised to perform S-splitting. Note: The computational load here is affected by B, S, N, and D, with higher values indicating greater computation. Typical timeout long sequence scenarios (that is, the product of B, S, N, and D is larger) include but are not limited to: <A then = "en-us_topic_0000001798619409_ul103175718575"></a> <a then = "en-us_topic_0000001798619409_ul103175718575" ></a><ul id="en-us_topic_0000001798619409_ul103175718575"><li>B=1,Q<sub>N</sub>=20,Q<sub>S</sub>=1048576,D= 256,KV<sub>N</sub>=1,KV<sub>S</sub>=1048576. </li><li>B=1,Q<sub>N</sub>=2,Q<sub>S</sub>=10485760,D= 256,KV<sub>N</sub>=2,KV<sub>S</sub>=10485760. </li><li>B=20,Q<sub>N</sub>=1,Q<sub>S</sub>=1048576,D= 256,KV<sub>N</sub>=1,KV<sub>S</sub>=1048576. </li><li>B=1,Q<sub>N</sub>=10,Q<sub>S</sub>=1048576,D= 512,KV<sub>N</sub>=1,KV<sub>S</sub>=1048576. </li></ul>
    </li><li>The D axis must be less than or equal to 512. When <code>input_layout</code> is BSH or BSND, N*D must be less than 65535.</li></ul>
    </td>
    </tr>
    </tbody>
    </table>

- The parameter `sparse_mode` currently supports only the values `0, 1, 2, 3, 4`. Passing other values causes an error.
    - When `sparse_mode` is 0, if `atten_mask` is a null pointer, the input parameters `pre_tokens` and `next_tokens` are ignored (set to `INT_MAX` internally).
    - When `sparse_mode` is 2, 3, or 4, the shape of `atten_mask` must be $(S, S)$, $(1, S, S)$, or $(1, 1, S, S)$, where the value of $S$ must be fixed to 2048. The user must ensure that the passed `atten_mask` is lower-triangular. If `atten_mask` is not passed or the passed shape is incorrect, an error is reported.
    - When `sparse_mode` is 1, 2, or 3, the input parameters `pre_tokens` and `next_tokens` are ignored and assigned according to the related rules.

- Comprehensive restrictions on the number of `torch.int8` quantization-related input parameters and the input and output data formats:
    - Scenario where the input is `torch.int8` and the output is `torch.int8`: the input parameters `deq_scale1`, `quant_scale1`, `deq_scale2`, and `quant_scale2` must all exist, and `quant_offset2` is optional and defaults to `0` when not passed.
    - Scenario where the input is `torch.int8` and the output is `torch.float16`: the input parameters `deq_scale1`, `quant_scale1`, and `deq_scale2` must all exist. If the input parameter `quant_offset2` or `quant_scale2` exists (that is, is not `None`), an error is reported and returned.
    - Scenario where the input is `torch.float16` or `torch.bfloat16` and the output is `torch.int8`: the input parameter `quant_scale2` must exist, and `quant_offset2` is optional and defaults to `0` when not passed. If the input parameter `deq_scale1`, `quant_scale1`, or `deq_scale2` exists (that is, is not `None`), an error is reported and returned.
    - The input parameters `quant_offset2` and `quant_scale2` support the pertensor and perchannel formats and the `torch.float32` and `torch.bfloat16` data types. If `quant_offset2` is passed, its type and shape information must be the same as those of `quant_scale2`. When the input is `torch.bfloat16`, both `torch.float32` and `torch.bfloat16` are supported. Otherwise, only `torch.float32` is supported. In the perchannel format, when the output layout is $BSH$, the product of all dimensions of `quant_scale2` must be equal to $H$; for other layouts, the product must be equal to $N*D$. When the output layout is $BSH$, the shape of `quant_scale2` is passed as $(1, 1, H)$ or $(H,)$. When the output is $BNSD$, $(1, N, 1, D)$ or $(N, D)$ is recommended. When the output is $BSND$, $(1, 1, N, D)$ or $(N, D)$ is recommended. In the pertensor format, aligning the $D$ axis to 32 bytes is recommended.
    - For perchannel format, left padding, Ring Attention (a distributed attention computation scheme for ultra-long sequences that splits KV sequences across multiple cards and completes attention computation by circularly passing KV blocks between cards), and scenarios where $D$ is not 32-byte aligned are not currently supported for `quant_scale2` and `quant_offset2`.
    - When the output is `torch.int8`, the scenario where sparse is `band` and `pre_tokens`/`next_tokens` are negative is not supported currently.

- Usage constraints for the `pse_shift` feature:
    - This function is supported when the data type of `query` is `torch.float16`, `torch.bfloat16`, or `torch.int8`.
    - When `query`, `key`, and `value` are all `torch.float16` and `pse_shift` is provided, high-precision mode is enforced. The constraints are the same as those of high-precision mode.
    - $Q\_S$ must be greater than or equal to the $S$ length of `query`, and $KV\_S$ must be greater than or equal to the $S$ length of `key`.

- When the output is `torch.int8`, a non-null pointer and a non-empty `Tensor` value are passed for the input parameter `quant_offset2`, and `sparse_mode`, `pre_tokens`, and `next_tokens` meet the following conditions, some rows of the matrix may be all
    - `sparse_mode=0`, if `atten_mask` is a non-null pointer, the interception condition is met for each batch when `actual_seq_lengths - actual_seq_lengths_kv - pre_tokens > 0` or `next_tokens < 0`.
    - `sparse_mode=1` or `2`: the interception condition is never met.
    - `sparse_mode=3`: for each batch, `actual_seq_lengths_kv-actual_seq_lengths<0`, and the interception condition is met.
    - `sparse_mode=4`: when `pre_tokens<0` or for each batch `next_tokens+actual_seq_lengths_kv-actual_seq_lengths<0`, the interception condition is met.

- Separation of the kv fake-quantization parameters is not supported currently.
- The scenario of dimension misalignment is not supported currently.

## Example

- Single-operator call

    ```python
    >>> import torch
    >>> import torch_npu
    >>> import math
    >>>
    >>> # Generate random data and send it to the npu
    >>> q = torch.randn(1, 8, 164, 128, dtype=torch.float16).npu()
    >>> k = torch.randn(1, 8, 1024, 128, dtype=torch.float16).npu()
    >>> v = torch.randn(1, 8, 1024, 128, dtype=torch.float16).npu()
    >>> scale = 1/math.sqrt(128.0)
    >>> actseqlen = [164]
    >>> actseqlenkv = [1024]
    >>> atten_mask = torch.triu(torch.ones((164, 1024), dtype=torch.bool), diagonal=1).npu()
    >>>
    >>> # Call the PFA operator
    >>> out = torch_npu.npu_prompt_flash_attention(q, k, v,
    ... atten_mask = atten_mask, actual_seq_lengths = actseqlen, actual_seq_lengths_kv = actseqlenkv,
    ... num_heads = 8, input_layout = "BNSD", scale_value=scale, pre_tokens=65535, next_tokens=65535)
    >>> print(out.shape)
    torch.Size([1, 8, 164, 128])
    >>> print(out.dtype)
    torch.float16
    ```

- Graph mode call

    ```python
    # Configure graph capture
    import torch
    import torch_npu
    import math

    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig
    import torch._dynamo
    TORCHDYNAMO_VERBOSE=1
    TORCH_LOGS="+dynamo"

    # Configure logging and debug settings for graph capture
    import logging
    from torchair.core.utils import logger
    logger.setLevel(logging.DEBUG)
    config = CompilerConfig()
    config.debug.graph_dump.type = "pbtxt"
    npu_backend = tng.get_npu_backend(compiler_config=config)
    from torch.library import Library, impl

    # Generate data
    q = torch.randn(1, 8, 164, 128, dtype=torch.float16).npu()
    k = torch.randn(1, 8, 1024, 128, dtype=torch.float16).npu()
    v = torch.randn(1, 8, 1024, 128, dtype=torch.float16).npu()
    scale = 1/math.sqrt(128.0)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self):
            return torch_npu.npu_prompt_flash_attention(q, k, v, num_heads = 8, input_layout = "BNSD", scale_value=scale, pre_tokens=65535, next_tokens=65535)

    def MetaInfershape():
        with torch.no_grad():
            model = Model()
            model = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
            graph_output = model()

        single_op = torch_npu.npu_prompt_flash_attention(q, k, v, num_heads = 8, input_layout = "BNSD", scale_value=scale, pre_tokens=65535, next_tokens=65535)
        print("single op output:", single_op, single_op.shape)
        print("graph output:", graph_output, graph_output.shape)

    if __name__ == "__main__":
        MetaInfershape()
    ```

    The output example is as follows:

    ```text
    single op output: tensor([[[[ 0.0219,  0.0201,  0.0049,  ...,  0.0118, -0.0011, -0.0140],
            [ 0.0294,  0.0256, -0.0081,  ...,  0.0267,  0.0067, -0.0117],
            [ 0.0285,  0.0296,  0.0011,  ...,  0.0150,  0.0056, -0.0062],
            ...,
            [ 0.0177,  0.0194, -0.0060,  ...,  0.0226,  0.0029, -0.0039],
            [ 0.0180,  0.0186, -0.0067,  ...,  0.0204, -0.0045, -0.0164],
            [ 0.0176,  0.0288, -0.0091,  ...,  0.0304,  0.0033, -0.0173]]]],
            device='npu:0', dtype=torch.float16) torch.Size([1, 8, 164, 128])

    graph output: tensor([[[[ 0.0219,  0.0201,  0.0049,  ...,  0.0118, -0.0011, -0.0140],
            [ 0.0294,  0.0256, -0.0081,  ...,  0.0267,  0.0067, -0.0117],
            [ 0.0285,  0.0296,  0.0011,  ...,  0.0150,  0.0056, -0.0062],
            ...,
            [ 0.0177,  0.0194, -0.0060,  ...,  0.0226,  0.0029, -0.0039],
            [ 0.0180,  0.0186, -0.0067,  ...,  0.0204, -0.0045, -0.0164],
            [ 0.0176,  0.0288, -0.0091,  ...,  0.0304,  0.0033, -0.0173]]]],
            device='npu:0', dtype=torch.float16) torch.Size([1, 8, 164, 128])
    ```
