# torch\_npu.npu\_weight\_quant\_batchmatmul<a name="ZH-CN_TOPIC_0000002231202136"></a>

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id39 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id39 -->

## 功能说明

- API功能：对量化权重`weight`反量化后与`x`做矩阵乘。传入`quant_scale`时再量化输出。支持的量化模式因产品而异，MX模式仅支持Ascend 950PR&950DT系列产品。
- 计算公式：

     $$
     y = x @ ANTIQUANT(weight) + bias
     $$
     公式中的$weight$为伪量化场景的输入，其反量化公式$ANTIQUANT(weight)$为：
     $$
     ANTIQUANT(weight) = (weight + antiquantOffset) * antiquantScale
     $$
     当配置了`quant_scale`时，会对输出进行量化处理，其量化公式为：
     $$
     y = QUANT(x @ ANTIQUANT(weight) + bias) \\
     = (x @ ANTIQUANT(weight) + bias) * quantScale + quantOffset
     $$
     当`quant_scale`配置为None时，则直接输出：
     $$
     y = x @ ANTIQUANT(weight) + bias
     $$

不同产品支持的量化模式不同，如下所示：

<!-- npu="950" id4 -->
- <term>Ascend 950PR&950DT系列产品</term>：pertensor、perchannel、pergroup、MX（MicroScaling）
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3系列产品</term>：pertensor、perchannel、pergroup
<!-- end id5 -->
<!-- npu="910b" id6 -->
- <term>Atlas A2系列产品</term>：pertensor、perchannel、pergroup
<!-- end id6 -->
<!-- npu="310p" id7 -->
- <term>Atlas推理系列产品</term>：pertensor、perchannel、pergroup
<!-- end id7 -->

## 函数原型

```python
torch_npu.npu_weight_quant_batchmatmul(x, weight, antiquant_scale, antiquant_offset=None, quant_scale=None, quant_offset=None, bias=None, antiquant_group_size=0, inner_precise=0, weight_dtype=None) -> Tensor
```

## 参数说明

- **x** (`Tensor`)：必选参数，即矩阵乘中的左矩阵。对应公式中的$x$。数据格式支持$ND$，支持带transpose的非连续的Tensor，支持输入维度为两维\(M, K\)及以上维度，维度数大于2时后两维为\(M, K\)，前缀维为batch维。
    <!-- npu="310p" id40 -->
    - <term>Atlas推理系列产品</term>：数据类型支持`torch.float16`。
    <!-- end id40 -->

    <!-- npu="910b" id8 -->
    - <term>Atlas A2系列产品</term>：数据类型支持`torch.float16`、`torch.bfloat16`。
    <!-- end id8 -->
    <!-- npu="A3" id9 -->
    - <term>Atlas A3系列产品</term>：数据类型支持`torch.float16`、`torch.bfloat16`。
    <!-- end id9 -->
    <!-- npu="950" id10 -->
    - <term>Ascend 950PR&950DT系列产品</term>：数据类型支持`torch.float16`、`torch.bfloat16`。
    <!-- end id10 -->

- **weight** (`Tensor`)：必选参数，即矩阵乘中的右矩阵。对应公式中的$weight$。支持带transpose的非连续的Tensor，支持输入维度为两维\(K, N\)及以上维度，维度数大于2时后两维为\(K, N\)，前缀维为batch维。数据格式支持$ND$、$FRACTAL\_NZ$。当数据格式为$ND$时，perchannel场景下为提高性能推荐使用transpose后的`weight`输入。
    <!-- npu="310p" id44 -->
    - <term>Atlas推理系列产品</term>：数据类型支持`torch.int8`。数据格式支持$ND$、$FRACTAL\_NZ$，其中$FRACTAL\_NZ$格式只在“图模式”有效，需依赖接口torch\_npu.npu\_format\_cast完成$ND$到$FRACTAL\_NZ$的转换，可参考[调用示例](#zh-cn_topic_0000001771071862_section14459801435)。
    <!-- end id44 -->

    <!-- npu="910b" id11 -->
    - <term>Atlas A2系列产品</term>：数据类型支持`torch.int8`、`torch.int32`（通过`torch.int32`承载`torch_npu.int4`的输入，可参考[torch\_npu.npu\_convert\_weight\_to\_int4pack](torch_npu-npu_convert_weight_to_int4pack.md)的调用示例）。数据格式支持$ND$、$FRACTAL\_NZ$。
    <!-- end id11 -->
    <!-- npu="A3" id12 -->
    - <term>Atlas A3系列产品</term>：数据类型支持`torch.int8`、`torch.int32`（通过`torch.int32`承载`torch_npu.int4`的输入，可参考[torch\_npu.npu\_convert\_weight\_to\_int4pack](torch_npu-npu_convert_weight_to_int4pack.md)的调用示例）。数据格式支持$ND$、$FRACTAL\_NZ$。
    <!-- end id12 -->
    <!-- npu="950" id13 -->
    - <term>Ascend 950PR&950DT系列产品</term>：数据类型支持`torch.int8`、`torch.float8_e4m3fn`、`torch_npu.hifloat8`、`torch_npu.int4`、`torch.int32`（通过`torch.int32`承载`torch_npu.int4`的输入，可参考[torch\_npu.npu\_convert\_weight\_to\_int4pack](torch_npu-npu_convert_weight_to_int4pack.md)调用示例）、`torch_npu.float4_e2m1fn_x2`、`torch.float32`（通过`torch.float32`承载`torch_npu.float4_e2m1fn_x2`的输入，可参考[torch\_npu.npu\_convert\_weight\_to\_int4pack](torch_npu-npu_convert_weight_to_int4pack.md)调用示例）。
      - 对于不同的伪量化算法模式，`weight`的数据格式为$FRACTAL\_NZ$仅在如下场景下支持：
        - perchannel模式：`weight`的数据类型为`torch.int8`，`x`非转置；`weight`的数据类型为`torch_npu.int4`、`torch.int32`，`weight`非转置，`x`非转置。
        - pergroup模式：`weight`的数据类型为`torch.int8`、`torch_npu.int4`、`torch.int32`、`torch_npu.float4_e2m1fn_x2`、`torch.float32`，`weight`非转置，`x`非转置。
        - MX模式：`weight`的数据类型为`torch_npu.float4_e2m1fn_x2`、`torch.float32`，`weight`非转置，`x`非转置。
    <!-- end id13 -->

- **antiquant\_scale** (`Tensor`)：必选参数。反量化的缩放因子，用于weight矩阵反量化，对应反量化公式中的$antiquantScale$，数据格式支持$ND$。支持带transpose的非连续的Tensor。`antiquant_scale`支持的shape与量化方式相关：

    - pertensor模式：输入shape为\(1,\)或\(1, 1\)。
    - perchannel模式：输入shape为\(1, N\)或\(N,\)。
    - pergroup模式：输入shape为\(\lceil K / antiquant\_group\_size \rceil, N\)。
    - MX模式：输入shape为\(⌈K/antiquant\_group\_size⌉, N\)，其中`antiquant_group_size`表示k被分组的每组大小，仅支持32。

    `antiquant_scale`支持的dtype如下：

    <!-- npu="310p" id45 -->
    - <term>Atlas推理系列产品</term>：数据类型支持`torch.float16`，其数据类型需与`x`保持一致。
    <!-- end id45 -->

    <!-- npu="910b" id14 -->
    - <term>Atlas A2系列产品</term>：数据类型支持`torch.float16`、`torch.bfloat16`、`torch.int64`。
        - 若输入为`torch.float16`、`torch.bfloat16`，其数据类型需与`x`保持一致。
        - 若输入为`torch.int64`，`x`数据类型必须为`torch.float16`且不带transpose输入，同时`weight`数据类型必须为`torch.int8`、数据格式为$ND$、带transpose输入，可参考[调用示例](#zh-cn_topic_0000001771071862_section14459801435)。此时只支持perchannel场景，M范围为\[1, 96\]，且K和N要求64对齐。
    <!-- end id14 -->
    <!-- npu="A3" id15 -->
    - <term>Atlas A3系列产品</term>：数据类型支持`torch.float16`、`torch.bfloat16`、`torch.int64`。
        - 若输入为`torch.float16`、`torch.bfloat16`，其数据类型需与`x`保持一致。
        - 若输入为`torch.int64`，`x`数据类型必须为`torch.float16`且不带transpose输入，同时`weight`数据类型必须为`torch.int8`、数据格式为$ND$、带transpose输入，可参考[调用示例](#zh-cn_topic_0000001771071862_section14459801435)。此时只支持perchannel场景，M范围为\[1, 96\]，且K和N要求64对齐。
    <!-- end id15 -->
    <!-- npu="950" id16 -->
    - <term>Ascend 950PR&950DT系列产品</term>：数据类型支持`torch.float16`、`torch.bfloat16`，其数据类型需与`x`保持一致。MX模式要求`antiquant_scale`类型为`torch.uint8`，用以承载`torch.float8_e8m0fnu`数据。
    <!-- end id16 -->

- **antiquant\_offset** (`Tensor`)：可选参数。反量化的偏移量，用于weight矩阵反量化。对应反量化公式中的$antiquantOffset$，默认值为None，数据格式支持$ND$，支持带transpose的非连续的Tensor，支持输入维度为两维\(1, N\)或一维\(N, \)、\(1, \)。
    <!-- npu="310p" id46 -->
    - <term>Atlas推理系列产品</term>：数据类型支持`torch.float16`，其数据类型需与`antiquant_scale`保持一致。pergroup场景shape要求为\(ceil\_div\(K, antiquant\_group\_size\), N\)。
    <!-- end id46 -->

    <!-- npu="910b" id17 -->
    - <term>Atlas A2系列产品</term>：数据类型支持`torch.float16`、`torch.bfloat16`、`torch.int32`。pergroup场景shape要求为\(ceil\_div\(K, antiquant\_group\_size\), N\)。
        - 若输入为`torch.float16`、`torch.bfloat16`，其数据类型需与`antiquant_scale`保持一致。
        - 若输入为`torch.int32`，`antiquant_scale`的数据类型必须为`torch.int64`。
    <!-- end id17 -->
    <!-- npu="A3" id18 -->
    - <term>Atlas A3系列产品</term>：数据类型支持`torch.float16`、`torch.bfloat16`、`torch.int32`。pergroup场景shape要求为\(ceil\_div\(K, antiquant\_group\_size\), N\)。
        - 若输入为`torch.float16`、`torch.bfloat16`，其数据类型需与`antiquant_scale`保持一致。
        - 若输入为`torch.int32`，`antiquant_scale`的数据类型必须为`torch.int64`。
    <!-- end id18 -->
    <!-- npu="950" id19 -->
    - <term>Ascend 950PR&950DT系列产品</term>：数据类型支持`torch.float16`、`torch.bfloat16`，其数据类型需与`x`保持一致。在`weight`为浮点类型时要求`antiquant_offset`为None。
    <!-- end id19 -->

- **quant\_scale** (`Tensor`)：可选参数。量化的缩放因子，用于输出矩阵的量化，默认值为None，仅在`weight`格式为$ND$时支持。数据类型支持`torch.float32`、`torch.int64`，数据格式支持$ND$，支持输入维度为两维\(1, N\)或一维\(N, \)、\(1, \)。当`antiquant_scale`的数据类型为`torch.int64`时，此参数必须为空。
    <!-- npu="310p" id47 -->
    - <term>Atlas推理系列产品</term>：暂不支持此参数。
    <!-- end id47 -->

    <!-- npu="950" id20 -->
    - <term>Ascend 950PR&950DT系列产品</term>：暂不支持此参数。
    <!-- end id20 -->

- **quant\_offset** (`Tensor`)：可选参数。量化的偏移量，用于输出矩阵的量化，对应量化公式中的$quantOffset$，默认值为None，仅在`weight`格式为$ND$时支持。数据类型支持`torch.float32`，数据格式支持$ND$，支持输入维度为两维\(1, N\)或一维\(N, \)、\(1, \)。当`antiquant_scale`的数据类型为`torch.int64`时，此参数必须为空。
    <!-- npu="310p" id48 -->
    - <term>Atlas推理系列产品</term>：暂不支持此参数。

    <!-- end id48 -->
    <!-- npu="950" id21 -->
    - <term>Ascend 950PR&950DT系列产品</term>：暂不支持此参数。
    <!-- end id21 -->

- **bias** (`Tensor`)：可选参数，即矩阵乘中的偏置项，对应公式中的$bias$。默认值为None，数据格式支持$ND$，不支持非连续的Tensor，支持输入维度为两维\(1, N\)或一维\(N, \)。
    <!-- npu="310p" id49 -->
    - <term>Atlas推理系列产品</term>：数据类型支持`torch.float16`。
    <!-- end id49 -->

    <!-- npu="910b" id22 -->
    - <term>Atlas A2系列产品</term>：数据类型支持`torch.float16`、`torch.float32`。当`x`数据类型为`torch.bfloat16`，`bias`需为`torch.float32`；当`x`数据类型为`torch.float16`，`bias`需为`torch.float16`。
    <!-- end id22 -->
    <!-- npu="A3" id23 -->
    - <term>Atlas A3系列产品</term>：数据类型支持`torch.float16`、`torch.float32`。当`x`数据类型为`torch.bfloat16`，`bias`需为`torch.float32`；当`x`数据类型为`torch.float16`，`bias`需为`torch.float16`。
    <!-- end id23 -->
    <!-- npu="950" id24 -->
    - <term>Ascend 950PR&950DT系列产品</term>：数据类型支持`torch.float16`、`torch.float32`、`torch.bfloat16`。
        - 当`x`数据类型为`torch.float16`时，`bias`需为`torch.float16`。
        - 当`x`数据类型为`torch.bfloat16`时需满足以下约束：
            - 当`weight`数据类型为`torch.int8`、`torch.int4`、`torch.int32`时，`bias`可为`torch.float32`、`torch.bfloat16`；
            - 当`weight`数据类型为`torch.int8`，数据格式为$FRACTAL\_NZ$格式时，`bias`需为`torch.float32`；
            - 其余情况`bias`需为`torch.bfloat16`。
    <!-- end id24 -->

- **antiquant\_group\_size** (`int`)：可选参数。用于控制pergroup场景下group大小，其他量化场景不生效，默认值为0。
  - pergroup场景下要求传入值的范围为\[32, K-1\]且必须是32的倍数。
  - MX场景下要求`antiquant_group_size`取值为32。
- **inner\_precise** (`int`)：可选参数。计算模式选择，默认为0。0表示高精度模式，1表示高性能模式，可能会影响精度。当`weight`以`torch.int32`类型且以$FRACTAL\_NZ$格式输入，M不大于16的pergroup场景下可以设置为1，提升性能。其他场景不建议使用高性能模式。
- **weight\_dtype** (`torch.dtype`或`int`)：可选参数，默认值为`None`，表示TorchNPU对`weight`的扩展数据类型。

  <!-- npu="310p" id25 -->
  - <term>Atlas推理系列产品</term>：暂不支持此参数。
  <!-- end id25 -->
  <!-- npu="910b" id26 -->
  - <term>Atlas A2系列产品</term>：暂不支持此参数。
  <!-- end id26 -->
  <!-- npu="A3" id27 -->
  - <term>Atlas A3系列产品</term>：暂不支持此参数。
  <!-- end id27 -->
  <!-- npu="950" id28 -->
  - <term>Ascend 950PR&950DT系列产品</term>：仅支持`torch_npu.hifloat8`。
  <!-- end id28 -->

## 返回值说明<a name="zh-cn_topic_0000001771071862_section22231435517"></a>

`Tensor`

当输入存在`quant_scale`时输出数据类型为`torch.int8`，当输入不存在`quant_scale`时输出数据类型和输入`x`一致。

## 约束说明<a name="zh-cn_topic_0000001771071862_section12345537164214"></a>

- 该接口支持推理场景下使用。
- 该接口支持单算子模式和TorchAir图模式。

  <!-- npu="A3,910b,310p" id29 -->
  - <term>Atlas推理系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：需注意，当输入`weight`为$FRACTAL\_NZ$，暂不支持单算子调用，只支持图模式调用。
  <!-- end id29 -->

- `x`和`weight`后两维必须为\(M, K\)和\(K, N\)格式。

  <!-- npu="A3,910b,310p" id30 -->
  - <term>Atlas推理系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：K、N的范围为\[1, 65535\]；在`x`为非转置时，M的范围为\[1, 2^31-1\]，在`x`为转置时，M的范围为\[1, 65535\]。
  <!-- end id30 -->
  <!-- npu="950" id31 -->
  - <term>Ascend 950PR&950DT系列产品</term>：K、N的范围为\[1, 2^31-1\]；在`x`为非转置时，M的范围为\[1, 2^31-1\]，在`x`为转置时，M的范围为\[1, 2^31-1\]。
  <!-- end id31 -->

- `x`和`weight`维度数均大于2时，二者维度数需相同，且batch维需逐一相等；一方为两维、另一方维度数大于2时，输出batch维与维度数大于2的一方保持一致，输出shape为\(batch..., M, N\)。
- 不支持空Tensor输入。
- 如果`antiquant_offset`存在，`antiquant_scale`和`antiquant_offset`的输入shape要保持一致。
- `quant_scale`和`quant_offset`的输入shape要保持一致，且`quant_offset`不能独立于`quant_scale`存在。
- 如需传入`torch.int64`数据类型的`quant_scale`，需要提前调用`torch_npu.npu_trans_quant_param`接口将数据类型为`torch.float32`的`quant_scale`和`quant_offset`转换为数据类型为`torch.int64`的`quant_scale`输入，可参考[调用示例](#zh-cn_topic_0000001771071862_section14459801435)。
- 当输入`weight`为$FRACTAL\_NZ$格式且类型为`torch.int32`时：

  <!-- npu="A3,910b,310p" id32 -->
  - <term>Atlas推理系列产品</term>、<term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>：perchannel场景需满足`weight`为转置输入；pergroup场景需满足`x`为转置输入，`weight`为非转置输入，`antiquant_group_size`为64或128，K为`antiquant_group_size`对齐，N为64对齐。
  <!-- end id32 -->
  <!-- npu="950" id33 -->
  - <term>Ascend 950PR&950DT系列产品</term>：pergroup场景需满足`x`和`weight`为非转置输入，`antiquant_group_size`要求传入值的范围为\[32, K-1\]且必须是32的倍数。
  <!-- end id33 -->

- 当输入`weight`类型为`torch.int8`、`torch.float8_e4m3fn`、`torch_npu.hifloat8`、`torch_npu.float4_e2m1fn_x2`、`torch.float32`时，K、N不要求32字节对齐。
- 不支持输入`weight` shape为\(1, 8\)且类型为`torch_npu.int4`，同时`weight`带有transpose的场景，否则会报错`x`矩阵和`weight`矩阵K轴不匹配，该场景建议走非量化算子获取更高精度和性能。
- 当`antiquant_scale`为`torch.float16`、`torch.bfloat16`，单算子模式要求`x`和`antiquant_scale`数据类型一致，图模式允许不一致，如果出现不一致，接口内部会自行判断是否转换成一致的数据类型。用户可dump图信息查看实际参与计算的数据类型。

<!-- npu="950" id34 -->
- <term>Ascend 950PR&950DT系列产品</term>：
  - **数据预处理方案说明**：通过`torch_npu.npu_format_cast`和`torch_npu.npu_convert_weight_to_int4pack`对伪量化输入进行预处理的方案（包括以`torch.int32`、`torch.float32`承载`torch_npu.int4`、`torch.float4_e2m1fn_x2`的输入数据类型）将在后续版本废弃。为确保预处理结果符合算子输入要求，自TorchNPU 26.3.0版本起，请在本接口调用前统一使用[torch\_npu.npu\_weight\_quant\_preprocess](torch_npu-npu_weight_quant_preprocess.md)预处理输入。该接口会为输入确定芯片亲和的数据类型和排布格式，用户无需自行选择；其输出`out_weight`、`out_weight_scale`、`out_weight_offset`、`out_bias`可以直接作为本接口的`weight`、`antiquant_scale`、`antiquant_offset`、`bias`输入。
  - 当`weight`是`torch.int8`，数据格式为$FRACTAL\_NZ$格式时，仅支持图模式。K、N的范围是\[2, 65535\]。pergroup场景需满足`x`为转置输入，`weight`为非转置输入，`antiquant_group_size`为64或128，K为`antiquant_group_size`对齐，N为64对齐。
  - 当`weight`是`torch_npu.hifloat8`时，使用8bits数据类型进行承载，`weight_dtype`传入`torch_npu.hifloat8`。
  - 当`weight`是`torch.float8_e4m3fn`、`torch_npu.hifloat8`时仅支持perchannel量化模式。
  - 当`weight`是`torch.float8_e4m3fn`、`torch_npu.hifloat8`、`torch_npu.float4_e2m1fn_x2`、`torch.float32`时，不支持`antiquant_offset`参数。
  - 当`weight`是`torch_npu.float4_e2m1fn_x2`、`torch.float32`且为MX模式时，要求`antiquant_scale`类型为`torch.uint8`，`antiquant_offset`必须为None，`antiquant_group_size`为32。
  - 当`weight`是`torch_npu.int4`、`torch_npu.float4_e2m1fn_x2`时尾轴大小要8对齐。
<!-- end id34 -->

## 调用示例<a name="zh-cn_topic_0000001771071862_section14459801435"></a>

- 单算子模式调用
    <!-- npu="A3,910b" id35 -->
    - weight非transpose+quant\_scale场景，仅支持如下产品：
        - <term>Atlas A2系列产品</term>
        - <term>Atlas A3系列产品</term>

            ```python
            import torch
            import torch_npu
            # 输入int8+ND
            cpu_x = torch.randn((8192, 320),dtype=torch.float16)
            cpu_weight = torch.randint(low=-8, high=8, size=(320, 256),dtype=torch.int8)
            cpu_antiquantscale = torch.randn((1, 256),dtype=torch.float16)
            cpu_antiquantoffset = torch.randn((1, 256),dtype=torch.float16)
            cpu_quantscale = torch.randn((1, 256),dtype=torch.float32)
            cpu_quantoffset = torch.randn((1, 256),dtype=torch.float32)
            quantscale= torch_npu.npu_trans_quant_param(cpu_quantscale.npu(), cpu_quantoffset.npu())
            npu_out = torch_npu.npu_weight_quant_batchmatmul(cpu_x.npu(), cpu_weight.npu(), cpu_antiquantscale.npu(), cpu_antiquantoffset.npu(),quantscale.npu())
            ```
    <!-- end id35 -->
      
    <!-- npu="A3,910b" id36 -->
    - weight transpose+antiquant\_scale场景（通过`npu_trans_quant_param`将浮点缩放因子转换为`torch.int64`），仅支持如下产品：
        - <term>Atlas A2系列产品</term>
        - <term>Atlas A3系列产品</term>

            ```python
            import torch
            import torch_npu
            cpu_x = torch.randn((96, 320),dtype=torch.float16)
            cpu_weight = torch.randint(low=-8, high=8, size=(256, 320),dtype=torch.int8)
            cpu_antiquantscale = torch.randn((256),dtype=torch.float16)
            # 构建int64类型的scale参数
            antiquant_scale = torch_npu.npu_trans_quant_param(cpu_antiquantscale.to(torch.float32).npu()).reshape(256, 1)
            cpu_antiquantoffset = torch.randint(-128, 127, (256, 1), dtype=torch.int32)
            npu_out = torch_npu.npu_weight_quant_batchmatmul(cpu_x.npu(), cpu_weight.transpose(-1,-2).npu(), antiquant_scale.transpose(-1,-2).npu(), cpu_antiquantoffset.transpose(-1,-2).npu())
            ```
    <!-- end id36 -->

    <!-- npu="A3,910b" id37 -->
    - weight transpose+antiquant\_scale场景（antiquant\_scale为`torch.float16`类型），仅支持如下产品：

        - <term>Atlas A2系列产品</term>
        - <term>Atlas A3系列产品</term>

            ```python
            import torch
            import torch_npu
            # 输入int8+ND
            cpu_x = torch.randn((96, 320),dtype=torch.float16)
            cpu_weight = torch.randint(low=-8, high=8, size=(256, 320),dtype=torch.int8)
            cpu_antiquantscale = torch.randn((256,1),dtype=torch.float16)
            cpu_antiquantoffset = torch.randint(-128, 127, (256,1), dtype=torch.float16)
            npu_out = torch_npu.npu_weight_quant_batchmatmul(cpu_x.npu(), cpu_weight.npu().transpose(-1, -2), cpu_antiquantscale.npu().transpose(-1, -2), cpu_antiquantoffset.npu().transpose(-1, -2))
            ```
    <!-- end id37 -->

    <!-- npu="950" id41 -->
    - weight `torch_npu.hifloat8`场景，仅支持<term>Ascend 950PR&950DT系列产品</term>。

        ```python
        import torch
        import torch_npu

        m, k, n = 96, 320, 256
        x = torch.randn((m, k), dtype=torch.float16).npu()
        # hifloat8数据类型用int8表示
        weight = torch.randint(32, 64, (n, k), dtype=torch.uint8).npu().transpose(-2, -1)
        antiquant_scale = torch.randn((n, 1), dtype=x.dtype).npu().transpose(-2, -1)
        out_weight, out_scale, _, _ = torch_npu.npu_weight_quant_preprocess(weight, antiquant_scale, x_dtype=x.dtype,
                                                                            weight_dtype=torch_npu.hifloat8,
                                                                            weight_scale_dtype=antiquant_scale.dtype)
        npu_out = torch_npu.npu_weight_quant_batchmatmul(x, out_weight, out_scale, weight_dtype=torch_npu.hifloat8)
        ```
    <!-- end id41 -->
    <!-- npu="950" id42 -->
    - weight `torch_npu.float4_e2m1fn_x2` + MX场景，仅支持<term>Ascend 950PR&950DT系列产品</term>。

        ```python
        import torch
        import torch_npu

        weight_trans = False  # True 表示 weight 转置输入

        m, k, n = 1, 256, 128
        g = k // 32  # k_group_size=32，scale 的 K 维组数

        # weight: float4_e2m1，每个 uint8 打包2个fp4数据
        # weight_scale: float8_e8m0，使用 uint8 承载，shape {K/32, N}
        if weight_trans:
            # 转置输入：weight 沿K维打包，view shape {K/2, N}，stride [1, K/2]
            # 转置输入时 weight_scale 需与 weight 布局一致（同为转置视图）
            weight = torch.randint(0, 255, (n, k // 2), dtype=torch.uint8).npu().transpose(0, 1)
            weight_scale = torch.randint(124, 130, (n, g), dtype=torch.uint8).view(torch.float8_e8m0fnu).npu().transpose(0, 1)
        else:
            # 非转置输入：weight 沿N维打包，shape {K, N/2}
            weight = torch.randint(0, 255, (k, n // 2), dtype=torch.uint8).npu()
            weight_scale = torch.randint(124, 130, (g, n), dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()

        out_weight, out_weight_scale, _, _ = torch_npu.npu_weight_quant_preprocess(
            weight,
            weight_scale,
            x_dtype=torch.float16,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            weight_scale_dtype=torch.float8_e8m0fnu,
            k_group_size=32
        )
        x = torch.randn((m, k), dtype=torch.float16).npu()
        npu_out = torch_npu.npu_weight_quant_batchmatmul(x, out_weight, out_weight_scale,
                                                        weight_dtype=torch_npu.float4_e2m1fn_x2, antiquant_group_size=32)
        ```
    <!-- end id42 -->

- 图模式调用
    - weight输入为ND格式。

        ```python
        # 使用TorchAir编译权重反量化矩阵乘。此示例的weight为ND格式，antiquant_scale用于反量化。
        # 图模式
        import torch
        import torch_npu
        import  torchair as tng
        from torchair.configs.compiler_config import CompilerConfig
        config = CompilerConfig()
        config.debug.graph_dump.type = "pbtxt"
        npu_backend = tng.get_npu_backend(compiler_config=config)

        cpu_x = torch.randn((8192, 320),device='npu',dtype=torch.bfloat16)
        cpu_weight = torch.randint(low=-8, high=8, size=(320, 256), dtype=torch.int8, device='npu')
        cpu_antiquantscale = torch.randn((1, 256),device='npu',dtype=torch.bfloat16)
        cpu_antiquantoffset = torch.randn((1, 256),device='npu',dtype=torch.bfloat16)

        class MyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def forward(self, x, weight, antiquant_scale, antiquant_offset, quant_scale,quant_offset, bias, antiquant_group_size):
                return torch_npu.npu_weight_quant_batchmatmul(x, weight, antiquant_scale, antiquant_offset, quant_scale ,quant_offset, bias, antiquant_group_size)

        cpu_model = MyModel()
        model = cpu_model.npu()
        model = torch.compile(model, backend=npu_backend, dynamic=True)
        npu_out = model(cpu_x.npu(), cpu_weight.npu(), cpu_antiquantscale.npu(), cpu_antiquantoffset.npu(), None, None, None, 0)
        ```

    <!-- npu="950" id43 -->
    - weight `torch_npu.hifloat8`场景，仅支持<term>Ascend 950PR&950DT系列产品</term>。

        ```python
        import torch
        import torch_npu
        import torchair as tng
        from torchair.configs.compiler_config import CompilerConfig

        config = CompilerConfig()
        config.debug.graph_dump.type = "pbtxt"
        npu_backend = tng.get_npu_backend(compiler_config=config)

        m, k, n = 96, 320, 256
        x = torch.randn((m, k), dtype=torch.bfloat16).npu()
        weight = torch.randint(32, 64, (k, n), dtype=torch.uint8).npu()
        antiquant_scale = torch.randn((1, n), dtype=x.dtype).npu()
        out_weight, out_scale, _, _ = torch_npu.npu_weight_quant_preprocess(weight, antiquant_scale, x_dtype=x.dtype,
                                                                            weight_dtype=torch_npu.hifloat8,
                                                                            weight_scale_dtype=antiquant_scale.dtype)


        class MyModel(torch.nn.Module):
            def forward(self, x, weight, antiquant_scale):
                return torch_npu.npu_weight_quant_batchmatmul(x, weight, antiquant_scale, weight_dtype=torch_npu.hifloat8)


        model = torch.compile(MyModel().npu(), backend=npu_backend, dynamic=True)
        npu_out = model(x, out_weight, out_scale)
        ```
    <!-- end id43 -->
    <!-- npu="310p" id50 -->
    - weight输入为FRACTAL\_NZ格式，仅支持<term>Atlas推理系列产品</term>。

        ```python
        # 使用FRACTAL_NZ权重编译反量化矩阵乘。示例中的格式编号29对应FRACTAL_NZ。
        import torch_npu
        import torch
        from torchair.configs.compiler_config import CompilerConfig
        import torchair as tng
        config = CompilerConfig()
        config.debug.graph_dump.type = "pbtxt"
        npu_backend = tng.get_npu_backend(compiler_config=config)
        class NPUQuantizedLinearA16W8(torch.nn.Module):
            def __init__(self,
                         weight,
                         antiquant_scale,
                         antiquant_offset,
                         quant_offset=None,
                         quant_scale=None,
                         bias=None,
                         transpose_x=False,
                         transpose_weight=True,
                         w4=False):
                super().__init__()

                self.dtype = torch.float16
                self.weight = weight.to(torch.int8).npu()
                self.transpose_weight = transpose_weight

                FRACTAL_NZ = 29
                if self.transpose_weight:
                    self.weight = torch_npu.npu_format_cast(self.weight.contiguous(), FRACTAL_NZ)
                else:
                    self.weight = torch_npu.npu_format_cast(self.weight.transpose(0, 1).contiguous(), FRACTAL_NZ) # n,k ->nz

                self.bias = bias
                self.antiquant_scale = antiquant_scale
                self.antiquant_offset = antiquant_offset
                self.quant_offset = quant_offset
                self.quant_scale = quant_scale
                self.transpose_x = transpose_x

            def forward(self, x):
                x = torch_npu.npu_weight_quant_batchmatmul(x.transpose(0, 1) if self.transpose_x else x,
                                                           self.weight.transpose(0, 1),
                                                           self.antiquant_scale.transpose(0, 1),
                                                           self.antiquant_offset.transpose(0, 1),
                                                           self.quant_scale,
                                                           self.quant_offset,
                                                           self.bias)
                return x


        m, k, n = 4, 1024, 4096
        cpu_x = torch.randn((m, k),dtype=torch.float16)
        cpu_weight = torch.randint(1, 10, (k, n),dtype=torch.int8)
        cpu_weight = cpu_weight.transpose(-1, -2)

        cpu_antiquantscale = torch.randn((1, n),dtype=torch.float16)
        cpu_antiquantoffset = torch.randn((1, n),dtype=torch.float16)
        cpu_antiquantscale = cpu_antiquantscale.transpose(-1, -2)
        cpu_antiquantoffset = cpu_antiquantoffset.transpose(-1, -2)
        model = NPUQuantizedLinearA16W8(cpu_weight.npu(), cpu_antiquantscale.npu(), cpu_antiquantoffset.npu())
        model = torch.compile(model, backend=npu_backend, dynamic=True)
        out = model(cpu_x.npu())
        ```
    <!-- end id50 -->

    <!-- npu="950,910b" id38 -->
    - weight输入为FRACTAL\_NZ格式+`torch.int8`场景，仅支持如下产品：

      - <term>Ascend 950PR&950DT系列产品</term>
      - <term>Atlas A2系列产品</term>

        ```python
        import torch_npu
        import torch
        from torchair.configs.compiler_config import CompilerConfig
        import torchair as tng
        import numpy as np
        config = CompilerConfig()
        config.debug.graph_dump.type = "pbtxt"
        npu_backend = tng.get_npu_backend(compiler_config=config)

        class NPUQuantizedLinearA16W8(torch.nn.Module):
            def __init__(self,
                            weight,
                            antiquant_scale,
                            antiquant_offset,
                            quant_offset=None,
                            quant_scale=None,
                            bias=None,
                            transpose_x=False,
                            transpose_weight=False,
                            w4=False,
                            antiquant_group_size=0):
                super().__init__()
                self.dtype = torch.float16
                self.weight = weight.to(torch.int8).npu()
                self.transpose_weight = transpose_weight
                FRACTAL_NZ = 29
                if self.transpose_weight:
                    self.weight = torch_npu.npu_format_cast(self.weight.transpose(0, 1).contiguous(), FRACTAL_NZ)
                else:
                    self.weight = torch_npu.npu_format_cast(self.weight.contiguous(), FRACTAL_NZ)
                self.bias = bias
                self.antiquant_scale = antiquant_scale
                self.antiquant_offset = antiquant_offset
                self.quant_offset = quant_offset
                self.quant_scale = quant_scale
                self.transpose_x = transpose_x
                self.antiquant_group_size = antiquant_group_size

            def forward(self, x):
                x = torch_npu.npu_weight_quant_batchmatmul(x.transpose(0, 1) if self.transpose_x else x,
                                                            self.weight.transpose(0, 1) if self.transpose_weight else self.weight,
                                                            self.antiquant_scale.transpose(0, 1) if self.transpose_weight else self.antiquant_scale,
                                                            self.antiquant_offset.transpose(0, 1) if self.transpose_weight else self.antiquant_offset,
                                                            self.quant_scale,
                                                            self.quant_offset,
                                                            bias=self.bias,
                                                            antiquant_group_size=self.antiquant_group_size)
                return x


        m, k, n = 4, 128, 256
        transpose_weight=False
        group_size = 64


        cpu_x = torch.randn((m, k), dtype=torch.float16)
        cpu_weight = torch.randint(1, 10, (k, n), dtype=torch.int8)
        cpu_bias = torch.randn((1, n), dtype=torch.float16)
        cpu_antiquantscale = torch.randn((k // group_size, n), dtype=torch.float16)
        cpu_antiquantoffset = torch.randn((k // group_size, n), dtype=torch.float16)
        model = NPUQuantizedLinearA16W8(cpu_weight.npu(), cpu_antiquantscale.npu(), cpu_antiquantoffset.npu(),
                                        transpose_weight=transpose_weight, bias=cpu_bias.npu(),
                                        antiquant_group_size=group_size)
        model = torch.compile(model, backend=npu_backend, dynamic=False)
        npu_out = model(cpu_x.npu())
        ```
    <!-- end id38 -->
