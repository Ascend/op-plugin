# torch\_npu.npu\_weight\_quant\_preprocess

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：支持
<!-- end id1 -->

## 功能说明

该接口针对Matmul类算子的伪量化参数进行预处理，目前支持处理的数据流如下：

- MM_MX_A8W4数据流：表示QuantBatchMatmulV4算子的MX量化场景，A8W4表示左矩阵为`torch.float8_e4m3fn`，右矩阵为`torch_npu.float4_e2m1fn_x2`。预处理后`weight`转换为FRACTAL\_NZ格式，`weight_scale`转换为FRACTAL\_NZ\_C0\_2格式（ScaleNZ）。
- GMM_MX_A8W4数据流：表示GroupedMatmul算子的MX量化场景，A8W4表示左矩阵为`torch.float8_e4m3fn`，右矩阵为`torch_npu.float4_e2m1fn_x2`。
- MM_A16S4数据流：表示WeightQuantBatchMatmulV2算子的pertensor/perchannel/pergroup量化场景，A16S4表示左矩阵为`torch.float16`/`torch.bfloat16`，右矩阵为`torch_npu.int4`。
- MM_A16F4数据流：表示WeightQuantBatchMatmulV2算子的pergroup量化场景，A16F4表示左矩阵为`torch.float16`/`torch.bfloat16`，右矩阵为`torch_npu.float4_e2m1fn_x2`（使用`torch.uint8`承载）。
- MM_MX_A16F4数据流：表示WeightQuantBatchMatmulV2算子的MX量化场景，A16F4表示左矩阵为`torch.float16`/`torch.bfloat16`，右矩阵为`torch_npu.float4_e2m1fn_x2`（使用`torch.uint8`承载）。
- MM_A16INT8数据流：表示WeightQuantBatchMatmulV2算子的pertensor/perchannel/pergroup量化场景，A16INT8表示左矩阵为`torch.float16`/`torch.bfloat16`，右矩阵为`torch.int8`。
- MM_A16FP8HIF8数据流：表示WeightQuantBatchMatmulV2算子的perchannel量化场景，A16FP8HIF8表示左矩阵为`torch.float16`/`torch.bfloat16`，右矩阵为`torch.float8_e4m3fn`或`torch_npu.hifloat8`。
- MM_A8F4_TCG数据流：表示QuantBatchMatmulV4算子的T-CG伪量化场景，A8F4表示左矩阵为`torch.float8_e4m3fn`，右矩阵为`torch_npu.float4_e2m1fn_x2`（使用`torch.uint8`承载）。

## 函数原型

```python
torch_npu.npu_weight_quant_preprocess(weight, weight_scale, x_dtype, weight_dtype, weight_scale_dtype, weight_offset=None, bias=None, x_scale_dtype=None, k_group_size=0) -> Tuple[Tensor, Tensor, Tensor, Tensor]
```

## 参数说明

- **weight**（`Tensor`）：**必选参数**，Matmul的权重矩阵，支持非连续`Tensor`。
  - 逻辑数据类型支持`torch_npu.int4`（使用`torch.uint8`承载）、`torch_npu.float4_e2m1fn_x2`（使用`uint8`承载）、`torch.int8`、`torch.float8_e4m3fn`、`torch_npu.hifloat8`（使用`torch.uint8`承载），数据格式支持$ND$，支持2维或3维输入，逻辑shape分别为$(K, N)$、$(G, K, N)$，其中$G$表示GroupedMatmul算子的G轴。1个`torch.uint8`元素打包2个4比特数据（仅4比特类型），要求打包维度的元素个数为偶数：沿K维打包时`weight`的物理K维长度为$K/2$，沿N维打包时物理N维长度为$N/2$；`torch.int8`/`torch.float8_e4m3fn`/`torch_npu.hifloat8`为1字节元素，无打包约束。
- **weight\_scale**（`Tensor`）：**必选参数**，权重的反量化scale参数，支持非连续`Tensor`。
  - 逻辑数据类型支持`torch.float8_e8m0fnu`（使用`torch.uint8`承载）、`torch.float16`、`torch.bfloat16`，数据格式支持$ND$、$NCL$。
    - MX量化场景：A8W4数据流支持3维或4维输入，shape分别为$(ceil\_div(K, 64), N, 2)$、$(G, ceil\_div(K, 64), N, 2)$，其中$G$表示GroupedMatmul算子的G轴；MM_MX_A16F4数据流支持2维输入，shape为$(ceil\_div(K, 32), N)$。
    - pertensor量化场景：shape为$(1)$、$(1, 1)$。
    - perchannel量化场景：shape为$(N)$、$(1, N)$。
    - pergroup量化场景：shape为$(G, N)$，其中$G$表示group数量。
- **x\_dtype**（`int`）：**必选参数**，Matmul的激活矩阵的数据类型。
  - A16S4/A16F4/A16INT8/A16FP8HIF8数据流支持`torch.float16`、`torch.bfloat16`；A8W4/A8F4数据流支持`torch.float8_e4m3fn`。
- **weight\_dtype**（`int`）：**必选参数**，用于指定`weight`中实际承载的数据类型。
  - A16S4数据流取值为`torch_npu.int4`；A16INT8数据流取值为`torch.int8`；A16FP8HIF8数据流取值为`torch.float8_e4m3fn`或`torch_npu.hifloat8`（使用`uint8`承载）；其余数据流取值为`torch_npu.float4_e2m1fn_x2`。
- **weight\_scale\_dtype**（`int`）：**必选参数**，用于指定`weight_scale`中实际承载的数据类型，取值需与`weight_scale`的实际数据类型一致。
  - 支持`torch.float8_e8m0fnu`、`torch.float16`、`torch.bfloat16`。
- **weight\_offset**（`Tensor`）：**可选参数**，权重的反量化offset参数，默认值为`None`。
  - MM_A16S4和MM_A16INT8数据流支持透传，其shape和数据类型需与`weight_scale`保持一致。其他数据流传入`None`。
- **bias**（`Tensor`）：**可选参数**，Matmul的偏置矩阵，必须为连续的`Tensor`，默认值为`None`。
  - 数据类型支持`torch.float16`、`torch.bfloat16`、`torch.float32`，数据格式支持$ND$，支持1维或2维输入，shape为$(N)$、$(1, N)$或$(G, N)$。
- **x\_scale\_dtype**（`int`）：**可选参数**，激活的量化scale参数的数据类型，默认值为`None`。
  - A8W4数据流仅支持`torch.float8_e8m0fnu`；A16S4/A16F4/A16INT8/A16FP8HIF8/A8F4数据流请传入`None`。
- **k\_group\_size**（`int`）：**可选参数**，权重在pergroup量化时K维度的group大小，默认值为`0`。
  - MM_MX_A8W4/MM_MX_A16F4数据流MX量化场景下取值为`32`；MM_A8F4_TCG数据流T-CG伪量化场景下取值为`32`；MM_A16S4/MM_A16F4/MM_A16INT8数据流pergroup量化场景取值为大于`0`的整数；其余场景使用默认值`0`。

## 返回值说明

`Tuple[Tensor, Tensor, Tensor, Tensor]`

返回四个`Tensor`：

- **out\_weight**（`Tensor`）：表示预处理后的`weight`，在不同场景下输出的数据格式如下：
  - A16S4数据流下pertensor（`weight`转置/非转置）、perchannel（`weight`转置）、pergroup（`weight`转置）量化场景：`weight`的数据格式仍为$ND$。
  - A16S4数据流下perchannel（`weight`非转置）、pergroup（`weight`非转置）量化场景：`weight`的数据格式由$ND$转为$FRACTAL\_NZ\_C0\_8$。
  - A16INT8数据流下所有场景（pertensor/perchannel/pergroup，`weight`转置/非转置）：`weight`的数据格式仍为$ND$（直拷透传）。
  - A16FP8HIF8数据流下所有场景：`weight`的数据格式仍为$ND$（转置/非转置均直拷透传）。
  - A8W4数据流下MX量化场景：`weight`的数据格式由$ND$转为$FRACTAL\_NZ\_C0\_16$。该格式按Torch层uint8字节口径标记，16字节对应32个FP4数据，转换到ACL侧对应逻辑$FRACTAL\_NZ\_C0\_32$格式；view shape为$\{K/2, N\}$，stride为$[1, K/2]$，storage shape为$\{ceil\_div(K, 32), ceil\_div(N, 16), 16, 16\}$（字节口径）。
  - A16F4数据流下pergroup量化场景（仅支持`weight`非转置）：`weight`的数据格式由$ND$转为$FRACTAL\_NZ\_C0\_8$。
  - A16F4数据流下MX量化场景：`weight`转置输入时输出为$ND$直拷，与输入保持相同的sizes/strides；非转置输入时由$ND$转为$FRACTAL\_NZ\_C0\_8$。
  - A8F4数据流下T-CG伪量化场景：`weight`转置输入时输出为$ND$直拷，与输入保持相同的sizes/strides；非转置输入时由$ND$转为$FRACTAL\_NZ\_C0\_32$，storage shape为$\{ceil\_div(N, 32), ceil\_div(K, 16), 16, 32\}$（N块在前）。
- **out\_weight\_scale**（`Tensor`）：预处理后的`weight_scale`，数据类型与输入`weight_scale`相同。A8W4数据流下MX量化场景转换为$FRACTAL\_NZ\_C0\_2$格式（ScaleNZ），view shape与输入`weight_scale`相同，storage shape为$\{ceil\_div(N, 16), ceil\_div(K, 64), 16, 2\}$，可作为`torch_npu.npu_quant_matmul`的ScaleNZ输入。
- **out\_weight\_offset**（`Tensor`）：预处理后的`weight_offset`，未传入`weight_offset`时返回空`Tensor`；在MM_A16S4和MM_A16INT8数据流中传入时透传，与输入保持相同的sizes/strides。
- **out\_bias**（`Tensor`）：预处理后的`bias`，数据类型与输入`bias`相同（若提供了`bias`）。

## 约束说明

当前支持如下参数组合：

- **MM_MX_A8W4数据流**：
  - `weight`数据类型必须为`torch_npu.float4_e2m1fn_x2`，数据格式为$ND$，K必须满足$K \% k\_group\_size = 0$。
  - `weight`的逻辑shape为$\{K, N\}$；使用`torch.uint8`承载fp4数据时，view shape为$\{K/2, N\}$，storage shape为$\{N, K/2\}$（transposed），stride为$[1, K/2]$。
  - `weight_scale`数据类型必须为`torch.float8_e8m0fnu`，数据格式为$ND$/$NCL$。
  - `weight_scale`的view shape为$\{ceil\_div(K, 64), N, 2\}$，storage shape为$\{N, ceil\_div(K, 64), 2\}$（transposed）。
  - `k_group_size`必须等于`32`。
  - `x_dtype`必须为`torch.float8_e4m3fn`。
  - `x_scale_dtype`必须为`torch.float8_e8m0fnu`。
  - 当前不支持`weight_offset`，必须传入`None`。
  - `out_weight`的输出格式、view shape、stride和storage shape参见[返回值说明](#返回值说明)。
  - `out_weight_scale`输出为$FRACTAL\_NZ\_C0\_2$格式，view shape为$\{ceil\_div(K, 64), N, 2\}$，storage shape为$\{ceil\_div(N, 16), ceil\_div(K, 64), 16, 2\}$，可作为`torch_npu.npu_quant_matmul`的ScaleNZ输入。
- **GMM_MX_A8W4数据流**：
  - `weight`数据类型必须为`torch_npu.float4_e2m1fn_x2`，数据格式为$ND$，K必须满足$K \% k\_group\_size = 0$。
  - `weight`的逻辑shape为$\{G, K, N\}$；使用`torch.uint8`承载fp4数据时，view shape为$\{G, K/2, N\}$，storage shape为$\{G, N, K/2\}$（transposed），stride为$[K * N/2, 1, K/2]$。
  - `weight_scale`数据类型必须为`torch.float8_e8m0fnu`，数据格式为$ND$/$NCL$。
  - `weight_scale`的view shape为$\{G, ceil\_div(K, 64), N, 2\}$，storage shape为$\{G, N, ceil\_div(K, 64), 2\}$（transposed），stride为$[N * ceil\_div(K, 64) * 2, 2, ceil\_div(K, 64) * 2, 1]$。
  - `k_group_size`必须等于`32`。
  - `x_dtype`必须为`torch.float8_e4m3fn`。
  - `x_scale_dtype`必须为`torch.float8_e8m0fnu`。
  - 当前不支持`weight_offset`，必须传入`None`。
- **MM_A16S4数据流**：
  - `weight`数据类型必须为`torch_npu.int4`，使用`torch.uint8`承载（1个`torch.uint8`元素打包2个`torch_npu.int4`数据），数据格式为$ND$，支持2维输入，转置与非转置均支持。
  - 非转置时`weight`的shape为$\{K, N/2\}$（沿N维打包），转置时shape为$\{K/2, N\}$（沿K维打包），打包维度的元素个数须为偶数。
  - `weight_scale`数据类型为`torch.float16`或`torch.bfloat16`，其shape决定量化粒度。
  - `x_dtype`必须为`torch.float16`或`torch.bfloat16`。
  - `x_scale_dtype`必须传入`None`。
  - `weight_offset`支持透传，shape和数据类型需与`weight_scale`保持一致。
  - 根据`weight_scale`的shape分为如下三种场景：
    - pertensor：`weight_scale`仅含单个元素，shape为$\{1\}$或$\{1, 1\}$；`k_group_size`使用默认值`0`；`out_weight`为$ND$直拷输出，与输入`weight`保持相同的sizes/strides。
    - perchannel：`weight_scale`的shape为$\{N\}$或$\{1, N\}$；`k_group_size`使用默认值`0`；转置输入时`out_weight`为$ND$直拷输出，非转置输入时`out_weight`为$FRACTAL\_NZ\_C0\_8$输出，storage shape为$\{ceil\_div(N, 16), ceil\_div(K, 16), 16, 8\}$（N块在前）。
    - pergroup：`weight_scale`的shape为$\{G, N\}$，其中$G$为group数量且$G > 1$；`k_group_size`必须大于`0`，表示K维pergroup的group大小；输出路由与perchannel场景一致；`weight`转置输入时，`weight_scale`需与`weight`布局一致（同为转置视图）。
- **MM_A16F4数据流**：
  - `weight`数据类型必须为`torch_npu.float4_e2m1fn_x2`，使用`torch.uint8`承载（1个`torch.uint8`元素打包2个fp4数据），数据格式为$ND$，支持2维输入，仅支持非转置，shape为$\{K, N/2\}$（沿N维打包），打包维度的元素个数须为偶数。
  - `weight_scale`数据类型为`torch.float16`或`torch.bfloat16`，shape为$\{G, N\}$，其中$G$为group数量且$G > 1$。
  - `k_group_size`必须大于`0`，表示K维pergroup的group大小。
  - `x_dtype`必须为`torch.float16`或`torch.bfloat16`。
  - `x_scale_dtype`必须传入`None`。
  - 当前不支持`weight_offset`，必须传入`None`。
  - `out_weight`为$FRACTAL\_NZ\_C0\_8$输出，storage shape为$\{ceil\_div(N, 16), ceil\_div(K, 16), 16, 8\}$（N块在前）。
- **MM_MX_A16F4数据流**：
  - `weight`数据类型必须为`torch_npu.float4_e2m1fn_x2`，使用`torch.uint8`承载（1个`torch.uint8`元素打包2个fp4数据），数据格式为$ND$，支持2维输入，转置与非转置均支持。
  - 非转置时`weight`的shape为$\{K, N/2\}$（沿N维打包）；转置时shape为$\{K/2, N\}$（沿K维打包），stride为$[1, K/2]$；打包维度的元素个数须为偶数，且K必须满足$K \% 32 = 0$。
  - `weight_scale`数据类型必须为`torch.float8_e8m0fnu`，shape为$\{ceil\_div(K, 32), N\}$；`weight`转置输入时，`weight_scale`需与`weight`布局一致（同为转置视图，stride为$[1, ceil\_div(K, 32)]$）。
  - `k_group_size`必须等于`32`。
  - `x_dtype`必须为`torch.float16`或`torch.bfloat16`。
  - `x_scale_dtype`必须传入`None`。
  - 当前不支持`weight_offset`，必须传入`None`。
- **MM_A16INT8数据流**：
  - `weight`数据类型必须为`int8`，数据格式为$ND$，支持2维输入，转置与非转置均支持。
  - `weight`的shape为$\{K, N\}$，`int8`为1字节元素，无打包约束。
  - `weight_scale`数据类型为`torch.float16`或`torch.bfloat16`（须与`x_dtype`一致），其shape决定量化粒度。
  - `x_dtype`必须为`float16`或`bfloat16`。
  - `x_scale_dtype`必须传入`None`。
  - `weight_offset`支持透传，shape和数据类型需与`weight_scale`保持一致。
  - 根据`weight_scale`的shape分为如下三种场景：
    - pertensor：`weight_scale`仅含单个元素，shape为$\{1\}$或$\{1, 1\}$；`k_group_size`使用默认值`0`；`out_weight`为$ND$直拷输出，与输入`weight`保持相同的sizes/strides。
    - perchannel：`weight_scale`的shape为$\{N\}$或$\{1, N\}$；`k_group_size`使用默认值`0`；转置/非转置输入时`out_weight`均为$ND$直拷输出，与输入`weight`保持相同的sizes/strides。
    - pergroup：`weight_scale`的shape为$\{G, N\}$，其中$G$为group数量且$G > 1$；`k_group_size`必须大于`0`，表示K维pergroup的group大小；转置/非转置输入均为$ND$直拷输出；`weight`转置输入时，`weight_scale`需与`weight`布局一致（同为转置视图）。
- **MM_A16FP8HIF8数据流**：
  - `weight`数据类型必须为`float8_e4m3fn`或`hifloat8`，数据格式为$ND$，支持2维输入，转置与非转置均支持。
  - `weight`的shape为$\{K, N\}$，均为1字节元素，无打包约束。
  - `weight_scale`数据类型为`float16`或`bfloat16`（须与`x_dtype`一致），shape为$\{N\}$或$\{1, N\}$（仅支持perchannel量化）。
  - `x_dtype`必须为`float16`或`bfloat16`。
  - `x_scale_dtype`必须传入`None`。
  - `k_group_size`使用默认值`0`。
  - 当前不支持`weight_offset`，必须传入`None`。
  - `out_weight`为$ND$直拷输出（转置/非转置均直拷透传），与输入`weight`保持相同的sizes/strides。
- **MM_A8F4_TCG数据流**：
  - `weight`数据类型必须为`torch_npu.float4_e2m1fn_x2`，使用`torch.uint8`承载（1个`torch.uint8`元素打包2个fp4数据），数据格式为$ND$，支持2维输入，转置与非转置均支持。
  - 非转置时`weight`的shape为$\{K, N/2\}$（沿N维打包）；转置时shape为$\{K/2, N\}$（沿K维打包），stride为$[1, K/2]$；打包维度的元素个数须为偶数。
  - `weight_scale`数据类型为`torch.float16`或`torch.bfloat16`，shape为$\{G, N\}$，其中$G$为group数量且$G > 1$；`weight`转置输入时，`weight_scale`需与`weight`布局一致（同为转置视图）。
  - `k_group_size`必须等于`32`。
  - `x_dtype`必须为`torch.float8_e4m3fn`。
  - `x_scale_dtype`必须传入`None`。
  - 当前不支持`weight_offset`，必须传入`None`。
  - `weight`非转置输入时`out_weight`为$FRACTAL\_NZ\_C0\_32$输出；转置输入时`out_weight`为$ND$直拷输出，与输入保持相同的sizes/strides，可直接作为`torch_npu.npu_quant_matmul`的`x2`传入（T-CG伪量化场景）。

## 调用示例

<!-- npu="950" id2 -->
以下示例适用于<term>Ascend 950PR&950DT系列产品</term>。

- MM_MX_A8W4数据流场景

  ```python
  import torch
  import torch_npu

  # MM_MX_A8W4 数据流示例
  k = 64  # 逻辑K维长度
  n = 128
  m = 32
  packed_k = k // 2
  k_scale = (k + 63) // 64

  # weight: float4_e2m1，每个 uint8 打包2个fp4数据
  # logical shape: {K, N}, view: {K/2, N}, storage: {N, K/2}
  cpu_weight = torch.randint(0, 255, (n, packed_k), dtype=torch.uint8)
  weight = cpu_weight.npu().transpose(0, 1)

  # weight_scale: float8_e8m0, 3-D transposed
  # view: {ceil_div(K, 64), N, 2}, storage: {N, ceil_div(K, 64), 2}
  cpu_scale = torch.randint(0, 255, (n, k_scale, 2), dtype=torch.uint8)
  weight_scale = cpu_scale.npu().transpose(0, 1)

  out_weight, out_weight_scale, out_weight_offset, out_bias = torch_npu.npu_weight_quant_preprocess(
      weight,
      weight_scale,
      x_dtype=torch.float8_e4m3fn,
      weight_dtype=torch_npu.float4_e2m1fn_x2,
      weight_scale_dtype=torch.float8_e8m0fnu,
      weight_offset=None,
      bias=None,
      x_scale_dtype=torch.float8_e8m0fnu,
      k_group_size=32
  )
  # out_weight：Torch层format为FRACTAL_NZ_C0_16（字节口径），对应ACL侧FP4逻辑FRACTAL_NZ_C0_32。
  # out_weight_scale：ScaleNZ，format为FRACTAL_NZ_C0_2，可直接传给npu_quant_matmul。

  # 下游MX伪量化A8W4矩阵乘示例。
  x1 = torch.ones((m, k), dtype=torch.float32).to(torch.float8_e4m3fn).npu()
  pertoken_scale = torch.full((m, k_scale, 2), 127, dtype=torch.uint8).npu()
  npu_out = torch_npu.npu_quant_matmul(
      x1, out_weight, out_weight_scale,
      pertoken_scale=pertoken_scale,
      x2_dtype=torch_npu.float4_e2m1fn_x2,
      pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
      scale_dtype=torch_npu.float8_e8m0fnu,
      output_dtype=torch.float16,
      group_sizes=[1, 1, 32],
  )
  ```

- GMM_MX_A8W4数据流场景

  ```python
  import torch
  import torch_npu

  # GMM_MX_A8W4 数据流示例
  g = 4
  k = 64  # 逻辑K维长度
  n = 128
  packed_k = k // 2
  k_scale = (k + 63) // 64

  # weight: float4_e2m1，每个 uint8 打包2个fp4数据
  # logical shape: {G, K, N}, view: {G, K/2, N}, storage: {G, N, K/2}
  cpu_weight = torch.randint(0, 255, (g, n, packed_k), dtype=torch.uint8)
  weight = cpu_weight.npu().transpose(1, 2)

  # weight_scale: float8_e8m0, 4-D transposed
  # view: {G, ceil_div(K, 64), N, 2}, storage: {G, N, ceil_div(K, 64), 2}
  cpu_scale = torch.randint(0, 255, (g, n, k_scale, 2), dtype=torch.uint8)
  weight_scale = cpu_scale.npu().transpose(1, 2)

  out_weight, out_weight_scale, out_weight_offset, out_bias = torch_npu.npu_weight_quant_preprocess(
      weight,
      weight_scale,
      x_dtype=torch.float8_e4m3fn,
      weight_dtype=torch_npu.float4_e2m1fn_x2,
      weight_scale_dtype=torch.float8_e8m0fnu,
      weight_offset=None,
      bias=None,
      x_scale_dtype=torch.float8_e8m0fnu,
      k_group_size=32
  )
  ```

- MM_A16S4数据流场景（默认perchannel、`weight`非转置，输出$FRACTAL\_NZ\_C0\_8$）

  ```python
  import torch
  import torch_npu
  import numpy as np

  # MM_A16S4 数据流示例
  # 开关：量化类型与 weight 转置状态
  quant_mode = "perchannel"  # 可选 "pertensor" / "perchannel" / "pergroup"
  weight_trans = False       # True 表示 weight 转置输入

  k, n = 256, 128
  k_group_size = 64 if quant_mode == "pergroup" else 0

  # weight: int4，每个 uint8 打包2个int4数据
  weight_int4 = torch.randint(low=-8, high=8, size=(k, n), dtype=torch.int8)
  w = (weight_int4.numpy() & 0xF).astype(np.uint8)
  if weight_trans:
      # 转置输入：沿K维打包，logical shape {K, N}，物理shape {N, K/2}
      # 转置视图 shape {K/2, N}，stride [1, K/2]
      packed = np.ascontiguousarray((w[1::2, :].T << 4) | w[0::2, :].T)
      weight = torch.from_numpy(packed).npu().transpose(0, 1)
  else:
      # 非转置输入：沿N维打包，logical shape {K, N}，packed shape {K, N/2}
      weight = torch.from_numpy((w[:, 1::2] << 4) | w[:, 0::2]).npu()

  # weight_scale: float16，shape 按量化类型区分
  if quant_mode == "pertensor":
      weight_scale = torch.randn((1,), dtype=torch.float16).npu()
  elif quant_mode == "perchannel":
      weight_scale = torch.randn((n,), dtype=torch.float16).npu()
  else:  # pergroup
      g = (k + k_group_size - 1) // k_group_size
      weight_scale = torch.randn((g, n), dtype=torch.float16)
      if weight_trans:
          # 转置输入时 weight_scale 需与 weight 布局一致（同为转置视图）
          weight_scale = weight_scale.t().contiguous().t()
      weight_scale = weight_scale.npu()

  out_weight, out_weight_scale, out_weight_offset, out_bias = torch_npu.npu_weight_quant_preprocess(
      weight,
      weight_scale,
      x_dtype=torch.float16,
      weight_dtype=torch_npu.int4,
      weight_scale_dtype=torch.float16,
      k_group_size=k_group_size
  )
  ```

- MM_A16F4数据流场景（pergroup、`weight`非转置，输出$FRACTAL\_NZ\_C0\_8$）

  ```python
  import torch
  import torch_npu

  # MM_A16F4 数据流示例
  k, n = 256, 128
  k_group_size = 64
  g = (k + k_group_size - 1) // k_group_size

  # weight: float4_e2m1，每个 uint8 打包2个fp4数据
  # 非转置输入：沿N维打包，logical shape {K, N}，packed shape {K, N/2}
  weight = torch.randint(0, 255, (k, n // 2), dtype=torch.uint8).npu()

  # weight_scale: float16，pergroup shape {G, N}
  weight_scale = torch.randn((g, n), dtype=torch.float16).npu()

  out_weight, out_weight_scale, out_weight_offset, out_bias = torch_npu.npu_weight_quant_preprocess(
      weight,
      weight_scale,
      x_dtype=torch.float16,
      weight_dtype=torch_npu.float4_e2m1fn_x2,
      weight_scale_dtype=torch.float16,
      k_group_size=k_group_size
  )
  ```

- MM_MX_A16F4数据流场景

  ```python
  import torch
  import torch_npu

  # MM_MX_A16F4 数据流示例
  # 开关：weight 转置状态
  weight_trans = False  # True 表示 weight 转置输入

  k, n = 256, 128
  g = k // 32  # k_group_size=32，scale 的 K 维组数

  # weight: float4_e2m1，每个 uint8 打包2个fp4数据
  # weight_scale: float8_e8m0，使用 uint8 承载，shape {K/32, N}
  if weight_trans:
      # 转置输入：weight 沿K维打包，view shape {K/2, N}，stride [1, K/2]
      # 转置输入时 weight_scale 需与 weight 布局一致（同为转置视图）
      weight = torch.randint(0, 255, (n, k // 2), dtype=torch.uint8).npu().transpose(0, 1)
      weight_scale = torch.randint(0, 255, (n, g), dtype=torch.uint8).view(
          torch.float8_e8m0fnu).npu().transpose(0, 1)
  else:
      # 非转置输入：weight 沿N维打包，shape {K, N/2}
      weight = torch.randint(0, 255, (k, n // 2), dtype=torch.uint8).npu()
      weight_scale = torch.randint(0, 255, (g, n), dtype=torch.uint8).view(
          torch.float8_e8m0fnu).npu()

  out_weight, out_weight_scale, out_weight_offset, out_bias = torch_npu.npu_weight_quant_preprocess(
      weight,
      weight_scale,
      x_dtype=torch.float16,
      weight_dtype=torch_npu.float4_e2m1fn_x2,
      weight_scale_dtype=torch.float8_e8m0fnu,
      k_group_size=32
  )
  ```

- MM_A16INT8数据流场景（perchannel、`weight`非转置，输出$ND$直拷）

  ```python
  import torch
  import torch_npu

  # MM_A16INT8 数据流示例
  # 开关：量化类型与 weight 转置状态
  quant_mode = "perchannel"  # 可选 "pertensor" / "perchannel" / "pergroup"
  weight_trans = False       # True 表示 weight 转置输入

  k, n = 256, 128
  k_group_size = 64 if quant_mode == "pergroup" else 0

  # weight: int8，1 字节元素无打包约束
  if weight_trans:
      # 转置输入：logical shape {K, N}，物理 shape {N, K}，转置视图 stride [1, K]
      weight = torch.randint(low=-128, high=128, size=(n, k), dtype=torch.int8).npu().transpose(0, 1)
  else:
      # 非转置输入：shape {K, N}
      weight = torch.randint(low=-128, high=128, size=(k, n), dtype=torch.int8).npu()

  # weight_scale: float16，shape 按量化类型区分
  if quant_mode == "pertensor":
      weight_scale = torch.randn((1,), dtype=torch.float16).npu()
  elif quant_mode == "perchannel":
      weight_scale = torch.randn((n,), dtype=torch.float16).npu()
  else:  # pergroup
      g = (k + k_group_size - 1) // k_group_size
      weight_scale = torch.randn((g, n), dtype=torch.float16)
      if weight_trans:
          # 转置输入时 weight_scale 需与 weight 布局一致（同为转置视图）
          weight_scale = weight_scale.t().contiguous().t()
      weight_scale = weight_scale.npu()

  out_weight, out_weight_scale, out_weight_offset, out_bias = torch_npu.npu_weight_quant_preprocess(
      weight,
      weight_scale,
      x_dtype=torch.float16,
      weight_dtype=torch.int8,
      weight_scale_dtype=torch.float16,
      k_group_size=k_group_size
  )
  ```

- MM_A16FP8HIF8数据流场景（perchannel、`weight`非转置，输出$ND$直拷）

  ```python
  import torch
  import torch_npu

  # MM_A16FP8HIF8 数据流示例
  # 开关：weight 数据类型与转置状态
  use_hifloat8 = False       # True 表示 hifloat8（uint8 承载），False 表示 float8_e4m3fn
  weight_trans = False       # True 表示 weight 转置输入

  k, n = 256, 128

  # weight: float8_e4m3fn（原生 dtype）或 hifloat8（uint8 承载），1 字节元素
  if use_hifloat8:
      weight_dtype = torch_npu.hifloat8
      if weight_trans:
          weight = torch.randint(0, 255, (n, k), dtype=torch.uint8).npu().transpose(0, 1)
      else:
          weight = torch.randint(0, 255, (k, n), dtype=torch.uint8).npu()
  else:
      weight_dtype = torch.float8_e4m3fn
      if weight_trans:
          weight = torch.randint(0, 255, (n, k), dtype=torch.uint8).to(torch.float8_e4m3fn).npu().transpose(0, 1)
      else:
          weight = torch.randint(0, 255, (k, n), dtype=torch.uint8).to(torch.float8_e4m3fn).npu()

  # weight_scale: float16，仅支持 perchannel，shape 为 {N} 或 {1, N}
  weight_scale = torch.randn((n,), dtype=torch.float16).npu()

  # A16FP8HIF8 数据流不支持 weight_offset（传 None），k_group_size 使用默认值 0
  out_weight, out_weight_scale, out_weight_offset, out_bias = torch_npu.npu_weight_quant_preprocess(
      weight,
      weight_scale,
      x_dtype=torch.float16,
      weight_dtype=weight_dtype,
      weight_scale_dtype=torch.float16,
      weight_offset=None,
      k_group_size=0
  )
  ```

- MM_A8F4_TCG数据流场景

  ```python
  import torch
  import torch_npu

  # MM_A8F4_TCG 数据流示例
  # 开关：weight 转置状态（True：out_weight 为 ND 直拷；False：out_weight 为 FRACTAL_NZ_C0_32）
  weight_trans = True

  m, k, n = 64, 256, 128
  k_group_size = 32
  g = k // k_group_size

  x1 = torch.randint(-5, 5, (m, k), dtype=torch.int8).to(torch.float8_e4m3fn).npu()

  # weight: float4_e2m1，每个 uint8 打包2个fp4数据
  # weight_scale: float16，pergroup shape {G, N}
  if weight_trans:
      # 转置输入：沿K维打包，view shape {K/2, N}，stride [1, K/2]
      # 转置输入时 weight_scale 需与 weight 布局一致（同为转置视图）
      weight = torch.randint(0, 255, (n, k // 2), dtype=torch.uint8).npu().transpose(0, 1)
      weight_scale = torch.randn((n, g), dtype=torch.float16).npu().transpose(0, 1)
  else:
      # 非转置输入：沿N维打包，shape {K, N/2}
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

  # 下游 torch_npu.npu_quant_matmul（T-CG 伪量化）：preprocess 输出可直接作为 x2/x2Scale 传入
  # y_scale 需由 float32 打包为 int64
  y_scale = torch_npu.npu_trans_quant_param(torch.randn(1, n, dtype=torch.float32).npu())
  npu_out = torch_npu.npu_quant_matmul(
      x1, out_weight, out_weight_scale,
      x2_dtype=torch_npu.float4_e2m1fn_x2,
      y_scale=y_scale, group_sizes=[0, 0, k_group_size], output_dtype=torch.float16
  )
  ```
<!-- end id2 -->
