# torch_npu.npu_anti_quant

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

- API function: Performs dequantization on tensor `x`, restoring quantized low-precision data to floating-point numbers. Dequantization is the inverse of quantization and converts low-precision data (such as `torch.int8`, `torch_npu.int4`, `torch_npu.hifloat8`, `torch.float8_e4m3fn`, and `torch.float8_e5m2`) back to high-precision floating-point numbers.

- Calculation formula: `out` is the output tensor, `x` is the quantized input, `scale` is the scaling factor, `offset` is the offset, and `dst_dtype` specifies the output data type.

  - When `offset` exists:

    $out = cast\_to\_dst\_dtype((x + offset) * scale)$

  - When `offset` does not exist:

    $out = cast\_to\_dst\_dtype(x * scale)$

## Prototype

```python
torch_npu.npu_anti_quant(x, scale, *, offset=None, dst_dtype=None, src_dtype=None) -> Tensor
```

## Parameters

- **`x`** (`Tensor`): Required. Input tensor to dequantize. The data layout can be `ND`, non-contiguous tensors, and empty tensors. Up to eight dimensions are supported.

  <!-- npu="310p" id5 -->
  - Atlas inference products: The data type can be `torch.int8`.
  <!-- end id5 -->
  <!-- npu="910b" id6 -->
  - Atlas A2 products: The data type can be `torch.int8` or `torch.int32`, where each value of `torch.int32` type data is composed of 8 `torch_npu.int4` numbers.
  <!-- end id6 -->
  <!-- npu="A3" id7 -->
  - Atlas A3 products: The data type can be `torch.int8` or `torch.int32`, where each value of `torch.int32` type data is composed of 8 `torch_npu.int4` numbers.
  <!-- end id7 -->
  <!-- npu="950" id8 -->
  - Ascend 950PR&950DT products: Data types supported include `torch.int8`, `torch.int32`, `torch_npu.hifloat8`, `torch.float8_e4m3fn`, and `torch.float8_e5m2`, where each value of `torch.int32` type data is composed of 8 `torch_npu.int4` values.
  <!-- end id8 -->

- **`scale`** (`Tensor`): Required. Scale value used for dequantization. The number of dimensions of `scale` must equal that of `x`, or `scale` must be 1D. If `x` is 1D, `scale` must have shape `[1]` or the same shape as `x`. If `scale` is 1D, its size must be `1`, `x[-1]`, or `x[-2]`. If `scale` is multidimensional, at most one dimension can be non-1, and that dimension can only be axis `-1` or `-2`. When `x` is `torch.int32` and dequantization uses the last axis, the last axis of `scale` must be eight times the size of the last axis of `x`. The data layout can be `ND` and non-contiguous tensors.

  <!-- npu="310p" id9 -->
  - Atlas inference products: The supported data type is `torch.float32`. `scale` must be 1D and can only have size `1` or the size of the last axis of `x`. When `x` is `torch.int32`, the size must be eight times the size of the last axis of `x`.
  <!-- end id9 -->
  <!-- npu="910b" id10 -->
  - Atlas A2 products: The supported data types are `torch.float32` and `torch.bfloat16`. `scale` must be 1D and can only have size `1` or the size of the last axis of `x`. When `x` is `torch.int32`, the size must be eight times the size of the last axis of `x`.
  <!-- end id10 -->
  <!-- npu="A3" id11 -->
  - Atlas A3 products: The supported data types are `torch.float32` and `torch.bfloat16`. `scale` must be 1D and can only have size `1` or the size of the last axis of `x`. When `x` is `torch.int32`, the size must be eight times the size of the last axis of `x`.
  <!-- end id11 -->
  <!-- npu="950" id12 -->
  - Ascend 950PR&950DT products: The data type can be `torch.float32` or `torch.bfloat16`. When the data type of `x` is `torch_npu.hifloat8`, `torch.float8_e4m3fn`, or `torch.float8_e5m2`, `scale` only supports `torch.float32`.
  <!-- end id12 -->

- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.

- **`offset`** (`Tensor`): Optional. Offset value used for dequantization. The data type and shape must be the same as those of `scale`. The data layout can be `ND` and non-contiguous tensors.

- **`dst_dtype`** (`torch.dtype` or `int`): Optional. Output data type. The default value is `torch.float16`.

  <!-- npu="310p" id13 -->
  - Atlas inference products: The data type can be `torch.float16`.
  <!-- end id13 -->
  <!-- npu="910b" id14 -->
  - Atlas A2 products: The data type can be `torch.float16` or `torch.bfloat16`.
  <!-- end id14 -->
  <!-- npu="A3" id15 -->
  - Atlas A3 products: The data type can be `torch.float16` or `torch.bfloat16`.
  <!-- end id15 -->
  <!-- npu="950" id16 -->
  - Ascend 950PR&950DT products: The data type can be `torch.float16` or `torch.bfloat16`.
  <!-- end id16 -->

- **`src_dtype`** (`torch.dtype` or `int`): Optional. Logical data type of `x`. The default value is `None`, in which case the type is inferred from the input. For a packed `torch.int32` tensor, the type is inferred as a 4-bit integer. When specified explicitly, use a 4-bit integer type supported by the corresponding product, such as `torch.quint4x2`.

  <!-- npu="310p" id17 -->
  - Atlas inference products: The data type can be `torch.int8`.
  <!-- end id17 -->
  <!-- npu="910b" id18 -->
  - Atlas A2 products: The data type can be `torch.quint4x2` or `torch.int8`.
  <!-- end id18 -->
  <!-- npu="A3" id19 -->
  - Atlas A3 products: The data type can be `torch.quint4x2` or `torch.int8`.
  <!-- end id19 -->
  <!-- npu="950" id20 -->
  - Ascend 950PR&950DT products: Data types supported include `torch.quint4x2`, `torch_npu.int4`, `torch.int8`, `torch_npu.hifloat8`, `torch.float8_e5m2`, and `torch.float8_e4m3fn`.
  <!-- end id20 -->

## Return Values

`Tensor`

Represents the computation result of `npu_anti_quant`, corresponding to $out$ in the formula. Supports non-contiguous tensors and empty tensors.

## Constraints

- This API supports inference and training scenarios.
- This API supports single-operator mode and TorchAir graph mode.
- Neither `x` nor `scale` can be `None`.

## Example

- Single-operator call

    ```python
    # Dequantize the INT8 input using scale and offset, and display the result converted to the target type.
    import torch
    import torch_npu

    x_tensor = torch.tensor([1, 2, 3, 4], dtype=torch.int8).npu()
    scale = torch.tensor([2.0], dtype=torch.float).npu()
    offset = torch.tensor([2.0], dtype=torch.float).npu()
    out = torch_npu.npu_anti_quant(x_tensor, scale, offset=offset, dst_dtype=torch.float16)
    print(out)
    ```

    The output example is as follows:

    ```text
    tensor([ 6.,  8., 10., 12.], device='npu:0', dtype=torch.float16)
    ```

- Graph mode call

    ```python
    # Dequantize the integer quantized input using scale and offset, and check the result with the compiled model.
    import torch
    import torch_npu
    import torchair as tng
    from torchair.ge_concrete_graph import ge_apis as ge
    from torchair.configs.compiler_config import CompilerConfig

    config = CompilerConfig()
    config.debug.graph_dump.type = 'pbtxt'
    npu_backend = tng.get_npu_backend(compiler_config=config)
    x_tensor = torch.tensor([1,2,3,4], dtype=torch.int8).npu()
    scale = torch.tensor([2.0], dtype=torch.float).npu()
    offset = torch.tensor([2.0], dtype=torch.float).npu()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
        def forward(self,x,scale,offset):
            return torch_npu.npu_anti_quant(x, scale, offset=offset, dst_dtype=torch.float16)

    cpu_model = Model()
    model = cpu_model.npu()
    model = torch.compile(model, backend=npu_backend, dynamic=False, fullgraph=True)
    output = model(x_tensor,scale,offset)
    print(output)
    ```

    The output example is as follows.

    ```output
    tensor([ 6.,  8., 10., 12.], device='npu:0', dtype=torch.float16)
    ```
