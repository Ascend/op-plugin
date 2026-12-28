# torch_npu.npu_rotate_quant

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

`npu_rotate_quant` is a fused computation method that combines rotation and quantization. It applies to scenarios where the input data needs to be rotated before quantization. The fused operator can execute part of the process in parallel at the lower layer to optimize performance.

## Prototype

```python
torch_npu.npu_rotate_quant(x, rotation, *, alpha=None, dst_dtype=None, axis=-1, round_mode="rint", scale_alg=0, dst_type_max=0.0, transpose_y=False) -> (Tensor, Tensor)
```

## Parameters

- **`x`** (`Tensor`): Required. Input tensor. The data type can be `torch.bfloat16` or `torch.float16`. The data layout can be ND. Non-contiguous tensors are supported.
- **`rotation`** (`Tensor`): Required input, the tensor of the rotation matrix. Supports two-dimensional input. Ascend 950PR&950DT products also support three-dimensional block rotation matrices, see constraint description for shapes. The data type can be `torch.bfloat16` or `torch.float16`, the data layout can be ND, and non-contiguous tensors are supported.
- **`alpha`** (`Tensor`): Optional. Scaling factor for the rotation angle. It must be a 1D `Tensor`. The default value is `None`.
- **`dst_dtype`** (`torch.dtype` or `int`): Optional input that specifies the data type for the quantized output. If set to None, it will be treated as `torch.int8`. Supported quantized output types include `torch.int8`, `torch.quint4x2`, `torch_npu.float4_e2m1fn_x2`, `torch.float8_e5m2`, and `torch.float8_e4m3fn`. On Ascend 950PR&950DT products, please explicitly choose a type supported by the product according to the constraints described below.
- **`axis`** (`int`): Optional. Specifies the axis of the quantization output. The default value is `-1`.
- **`round_mode`** (`str`): Optional. Specifies the rounding mode. The value can be "rint", "round", or "floor". The default value is `"rint"`.
- **`scale_alg`** (`int`): Optional input. Specifies the calculation method of the quantization scale. The default value is `0`. For the meaning of each value and the applicable output types, see the constraint description below.
- **`dst_type_max`** (`float`): Optional input. Specifies the quantization upper bound used when calculating the scale. The default value is `0.0`. When `scale_alg=2` is used, this value must be explicitly specified.
- **`transpose_y`** (`bool`): Optional. Specifies whether to transpose the output. The default value is `False`. Only False is supported in the current version.

## Return Values

- **`y`** (`Tensor`): Quantization output. The data type is determined by `dst_dtype`. The data layout can be ND. For integer scenarios, non-contiguous tensors are supported.
- **`scale`** (`Tensor`): Output quantization factor. The data type is determined by `dst_dtype`. When `dst_dtype` is an MX type (`torch_npu.float4_e2m1fn_x2`/`torch.float8_e5m2`/`torch.float8_e4m3fn`), `scale` is an MX-format quantization factor (`torch.uint8` representing `torch.float8_e8m0fnu`). For other types, `scale` is a pertoken quantization factor (`torch.float32`).

## Constraints

- This API can be used in inference and training scenarios.
<!-- npu="A3,910b" id20 -->
- This API supports graph mode only on Atlas A2 products and Atlas A3 products.
<!-- end id20 -->
<!-- npu="950" id21 -->
- Graph mode is not supported by this API on Ascend 950PR&950DT products.
<!-- end id21 -->
- The following constraints apply to the shape of the input data:
    <!-- npu="A3,910b" id5 -->
    - On Atlas A2 products and Atlas A3 products, the shape of `rotation` supports only `[K, K]`, where the value range of `K` is [16, 1024].
    <!-- end id5 -->
    <!-- npu="950" id6 -->
    - On the Ascend 950PR&950DT products, the shape of `rotation` supports two forms: `[K, K]` and `[block_num, K, K]`. `K` only supports three values: 32, 64, and 128, where `block_num = N/K`, and `N` is the size of the last dimension of the input `x`.
    <!-- end id6 -->
    - The last dimension of the input `x` must be divisible by `K`.
      <!-- npu="A3,910b" id7 -->
      - On Atlas A2 products and Atlas A3 products, the shape of `x` supports only 2D, and the size of the last dimension must be in [128, 16000] and must be divisible by 8.
      <!-- end id7 -->
      <!-- npu="950" id8 -->
      - On the Ascend 950PR&950DT products, the shape of `x` supports 1 to 7 dimensions, and when `dst_dtype` is `torch_npu.float4_e2m1fn_x2`, the last dimension of the input `x` must be divisible by 2.
      <!-- end id8 -->
- Regarding the value range of input data, the following constraints exist:
    <!-- npu="A3,910b" id9 -->
    - On Atlas A2 products and Atlas A3 products, `dst_dtype` supports only `torch.int8` and `torch.quint4x2`.
    <!-- end id9 -->
    <!-- npu="950" id10 -->
    - `dst_dtype` is only supported on Ascend 950PR&950DT products for `torch_npu.float4_e2m1fn_x2`, `torch.float8_e5m2`, and `torch.float8_e4m3fn`.
    <!-- end id10 -->
    <!-- npu="A3,910b" id11 -->
    - On Atlas A2 products and Atlas A3 products, `alpha` supports only None and has no actual function.
    <!-- end id11 -->
    <!-- npu="950" id12 -->
    - On Ascend 950PR&950DT products, the value range of `alpha` is (0.0, 1.0). If None is passed or the value is out of the valid range, no processing is performed.
    <!-- end id12 -->
    <!-- npu="A3,910b" id13 -->
    - On Atlas A2 products and Atlas A3 products, `axis` supports only -1 or 1.
    <!-- end id13 -->
    <!-- npu="950" id14 -->
    - The `axis` on Ascend 950PR&950DT products only supports -1 or D-1, where D is the number of dimensions of the input `x`.
    <!-- end id14 -->
    <!-- npu="950" id15 -->
    - On the Ascend 950PR&950DT products, when `dst_dtype` is `torch.float8_e5m2` or `torch.float8_e4m3fn`, `round_mode` only supports "rint".
    <!-- end id15 -->
    <!-- npu="A3,910b" id16 -->
    - On Atlas A2 products and Atlas A3 products, `scale_alg` supports only 0. The scale is calculated per row by dividing the maximum absolute value of each row by the maximum value of the target quantization range.
    <!-- end id16 -->
    <!-- npu="950" id17 -->
    - On Ascend 950PR&950DT products, MX quantization divides the quantization axis into groups of 32 elements. The meanings of the `scale_alg` values are as follows:
        - 0: Calculates the shared exponent based on the exponent of the maximum absolute value in the group and the maximum normal exponent of the target type. Supports both FP8 and FP4 outputs.
        - 1: Divides the maximum absolute value in the group by the maximum value representable by the target type, then rounds the result up to an integer power of 2 as the scale. Applies only to `torch.float8_e5m2` and `torch.float8_e4m3fn`.
        - 2: Determines the shared exponent based on the maximum absolute value in the group and `dst_type_max`. Applies only to `torch_npu.float4_e2m1fn_x2`.
    <!-- end id17 -->
    <!-- npu="A3,910b" id18 -->
    - On Atlas A2 products and Atlas A3 products, `dst_type_max` supports only 0.0.
    <!-- end id18 -->
    <!-- npu="950" id19 -->
    - For the Ascend 950PR&950DT products, the `dst_type_max` takes a value range of [6.0, 12.0] when `scale_alg` is 2. In other scenarios, only 0.0 is supported.
    <!-- end id19 -->
- The data types of `x` and `rotation` must be the same.

## Example

- Single-operator call

  - Atlas A2 products, Atlas A3 products

    ```python
    # Perform rotation and INT8 quantization on the input, and return the quantized tensor and quantization scale, respectively.
    import torch
    import torch_npu

    x = torch.randn(512, 1024, dtype=torch.bfloat16, device="npu")
    rotation = torch.randn(128, 128, dtype=torch.bfloat16, device="npu")
    y, scale = torch_npu.npu_rotate_quant(x, rotation, dst_dtype=torch.int8)
    ```

  - Ascend 950PR&950DT products

    ```python
    # Explicitly set quantization options, then read the rotated, quantized tensor and its scale.
    import torch
    import torch_npu

    x = torch.randn(512, 1024, dtype=torch.bfloat16, device="npu")
    rotation = torch.randn(128, 128, dtype=torch.bfloat16, device="npu")
    y, scale = torch_npu.npu_rotate_quant(
        x, rotation, dst_dtype=torch_npu.float4_e2m1fn_x2, axis=-1, round_mode="rint"
    )
    ```

<!-- npu="A3,910b" id4 -->
- Graph mode call (supported only on Atlas A2 products and Atlas A3 products):

    ```python
    # Rotation and quantization are performed in the same model, compiled with TorchAir, and the quantization results and scales are returned.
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
