# torch_npu.npu_rotate_quant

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

## 功能说明

`npu_rotate_quant`是一种融合旋转（Rotate）和量化（Quant）的计算方法。该方法适用于需要对输入数据进行旋转变换后进行量化的场景，融合算子在底层能够对部分过程并行，达到性能优化的效果。

## 函数原型

```python
torch_npu.npu_rotate_quant(x, rotation, *, alpha=None, dst_dtype=None, axis=-1, round_mode="rint", scale_alg=0, dst_type_max=0.0, transpose_y=False) -> (Tensor, Tensor)
```

## 参数说明

- **x**（`Tensor`）：必选输入，输入Tensor。数据类型支持`torch.bfloat16`和`torch.float16`，数据格式支持ND，支持非连续的Tensor。
- **rotation**（`Tensor`）：必选输入，旋转矩阵Tensor。支持二维输入。<term>Ascend 950PR&950DT系列产品</term>也支持三维分块旋转矩阵，形状见约束说明。数据类型支持`torch.bfloat16`和`torch.float16`，数据格式支持ND，支持非连续的Tensor。
- **alpha**（`Tensor`）：可选输入，旋转角度缩放因子，数据类型为1维`Tensor`，默认值为None。
- **dst_dtype**（`torch.dtype`或`int`）：可选输入，指定量化输出的类型，传None时当做`torch.int8`处理。支持的量化输出类型包括：`torch.int8`、`torch.quint4x2`、`torch_npu.float4_e2m1fn_x2`、`torch.float8_e5m2`、`torch.float8_e4m3fn`。在<term>Ascend 950PR&950DT系列产品</term> 上，请按下方约束说明显式选择该产品支持的类型。
- **axis**（`int`）：可选输入，指定量化输出的轴，默认值为-1。
- **round_mode**（`str`）：可选输入，指定取整模式，支持"rint"、"round"、"floor"，默认值为"rint"。
- **scale_alg**（`int`）：可选输入，指定量化缩放因子的计算方法，默认值为0。各取值的含义和适用的输出类型见下方约束说明。
- **dst_type_max**（`float`）：可选输入，指定计算缩放因子时使用的量化上界，默认值为0.0。使用`scale_alg=2`时需要显式指定该值。
- **transpose_y**（`bool`）：可选输入，指定输出是否转置，默认值为False，当前版本仅支持False。

## 返回值说明

- **y**（`Tensor`）：输出的量化结果，数据类型根据`dst_dtype`决定。数据格式支持ND，int场景中支持非连续的Tensor。
- **scale**（`Tensor`）：输出的量化因子，数据类型根据`dst_dtype`决定。当`dst_dtype`为MX类型（`torch_npu.float4_e2m1fn_x2`/`torch.float8_e5m2`/`torch.float8_e4m3fn`）时，`scale`为MX格式量化因子（`torch.uint8`表示`torch.float8_e8m0fnu`）；其他类型时，`scale`为pertoken量化因子（`torch.float32`）。

## 约束说明

- 该接口支持推理和训练场景下使用。
<!-- npu="A3,910b" id20 -->
- 该接口仅在Atlas A2系列产品和Atlas A3系列产品上支持图模式。
<!-- end id20 -->
<!-- npu="950" id21 -->
- 该接口在Ascend 950PR&950DT系列产品上不支持图模式。
<!-- end id21 -->
- 对于输入数据的shape，存在以下约束：
    <!-- npu="A3,910b" id5 -->
    - 在Atlas A2系列产品和Atlas A3系列产品上，`rotation`的shape仅支持`[K, K]`一种形式，`K`的取值范围为[16, 1024]。
    <!-- end id5 -->
    <!-- npu="950" id6 -->
    - 在Ascend 950PR&950DT系列产品上，`rotation`的shape支持`[K, K]`和`[block_num, K, K]`两种形式，`K`仅支持32、64、128三种取值，其中`block_num = N/K`，`N`为输入`x`最后一维的大小。
    <!-- end id6 -->
    - 输入`x`的最后一维需要能被`K`整除。
      <!-- npu="A3,910b" id7 -->
      - 在Atlas A2系列产品和Atlas A3系列产品上，`x`的shape仅支持2维，最后一维的大小需要在128~16000之间且必须同时可被8整除。
      <!-- end id7 -->
      <!-- npu="950" id8 -->
      - 在Ascend 950PR&950DT系列产品上，`x`的shape支持1~7维，且当`dst_dtype`为`torch_npu.float4_e2m1fn_x2`时，输入`x`的最后一维必须同时可被2整除。
      <!-- end id8 -->
- 对于输入数据的取值范围，存在以下约束：   
    <!-- npu="A3,910b" id9 -->
    - `dst_dtype`在Atlas A2系列产品和Atlas A3系列产品上仅支持`torch.int8`和`torch.quint4x2`。
    <!-- end id9 -->
    <!-- npu="950" id10 -->
    - `dst_dtype`在Ascend 950PR&950DT系列产品上仅支持`torch_npu.float4_e2m1fn_x2`、`torch.float8_e5m2`和`torch.float8_e4m3fn`。
    <!-- end id10 -->
    <!-- npu="A3,910b" id11 -->
    - `alpha`在Atlas A2系列产品和Atlas A3系列产品上仅支持传入None，无实际功能。
    <!-- end id11 -->
    <!-- npu="950" id12 -->
    - `alpha`在Ascend 950PR&950DT系列产品上取值范围为(0.0, 1.0)，传入None或不在有效取值范围内时不做处理。
    <!-- end id12 -->
    <!-- npu="A3,910b" id13 -->
    - `axis`在Atlas A2系列产品和Atlas A3系列产品上仅支持-1或1。
    <!-- end id13 -->
    <!-- npu="950" id14 -->
    - `axis`在Ascend 950PR&950DT系列产品上仅支持-1或D-1，D为输入`x`的维度数。
    <!-- end id14 -->
    <!-- npu="950" id15 -->
    - 在Ascend 950PR&950DT系列产品上，当`dst_dtype`为`torch.float8_e5m2`或`torch.float8_e4m3fn`时，`round_mode`仅支持"rint"。
    <!-- end id15 -->
    <!-- npu="A3,910b" id16 -->
    - `scale_alg`在Atlas A2系列产品和Atlas A3系列产品上仅支持0，按行计算缩放因子，取每行元素的最大绝对值除以目标量化范围的最大值。
    <!-- end id16 -->
    <!-- npu="950" id17 -->
    - 在Ascend 950PR&950DT系列产品上，MX量化沿量化轴每32个元素分为一组。`scale_alg`的取值含义如下：
        - 0：根据组内最大绝对值的指数和目标类型的最大正则数指数计算共享指数，支持FP8和FP4输出。
        - 1：将组内最大绝对值除以目标类型可表示的最大值，再将结果向上舍入到2的整数次幂作为缩放因子，仅适用于`torch.float8_e5m2`和`torch.float8_e4m3fn`。
        - 2：根据组内最大绝对值和`dst_type_max`确定共享指数，仅适用于`torch_npu.float4_e2m1fn_x2`。
    <!-- end id17 -->
    <!-- npu="A3,910b" id18 -->
    - `dst_type_max`在Atlas A2系列产品和Atlas A3系列产品上仅支持0.0。
    <!-- end id18 -->
    <!-- npu="950" id19 -->
    - `dst_type_max`在Ascend 950PR&950DT系列产品上，当`scale_alg`为2时取值范围为[6.0, 12.0]，其余场景仅支持0.0。
    <!-- end id19 -->
- `x`和`rotation`的数据类型必须一致。

## 调用示例

- 单算子模式调用

  <!-- npu="A3,910b" id22 -->
  - <term>Atlas A2系列产品</term>、<term>Atlas A3系列产品</term>

    ```python
    # 对输入执行旋转和INT8量化，分别返回量化张量与量化尺度。
    import torch
    import torch_npu

    x = torch.randn(512, 1024, dtype=torch.bfloat16, device="npu")
    rotation = torch.randn(128, 128, dtype=torch.bfloat16, device="npu")
    y, scale = torch_npu.npu_rotate_quant(x, rotation, dst_dtype=torch.int8)
    ```
  <!-- end id22 -->

  <!-- npu="950" id23 -->
  - <term>Ascend 950PR&950DT系列产品</term>

    ```python
    # 显式设置量化选项，分别读取旋转后的量化张量及其尺度。
    import torch
    import torch_npu

    x = torch.randn(512, 1024, dtype=torch.bfloat16, device="npu")
    rotation = torch.randn(128, 128, dtype=torch.bfloat16, device="npu")
    y, scale = torch_npu.npu_rotate_quant(
        x, rotation, dst_dtype=torch_npu.float4_e2m1fn_x2, axis=-1, round_mode="rint"
    )
    ```
  <!-- end id23 -->

<!-- npu="A3,910b" id4 -->
- 图模式调用（仅在Atlas A2系列产品和Atlas A3系列产品上支持）：

    ```python
    # 旋转和量化在同一个模型中执行，使用TorchAir编译并返回量化结果及尺度。
    import torch
    import torch_npu
    import torchair as tng
    from torchair.configs.compiler_config import CompilerConfig

    config = CompilerConfig()
    npu_backend = tng.get_npu_backend(compiler_config=config)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self, x, rotation):
            output = torch_npu.npu_rotate_quant(x, rotation, dst_dtype=torch.int8)
            return output

    def gen_input_data(M, N, K):
        x = torch.randn(M, N, dtype=torch.bfloat16)
        rotation = torch.randn(K, K, dtype=torch.bfloat16)
        return x, rotation

    M = 512
    N = 1024
    K = 1024
    x, rotation = gen_input_data(M, N, K)

    model = Model().npu()
    model = torch.compile(model, backend=npu_backend, dynamic=False)
    y = model(x.npu(), rotation.npu())
    ```
<!-- end id4 -->
