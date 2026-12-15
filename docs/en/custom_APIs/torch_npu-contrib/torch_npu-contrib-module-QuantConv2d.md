# torch_npu.contrib.module.QuantConv2d

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->

## Function

- Encapsulates the `torch_npu.npu_quant_conv2d` API to provide quantization-related functionality for the `Conv2d` operator.

- Formulas

  ![QuantConv2d quantized convolution calculation formula, illustrating the mathematical expression of quantization parameters involved in convolution operations](../../figures/en-us_formulaimage_0000001855947305.png)

## Prototype

```python
torch_npu.contrib.module.QuantConv2d(in_channels, out_channels, kernel_size, output_dtype, stride=1, padding=0, dilation=1, groups=1, bias=True, offset=False, offset_x=0, round_mode="rint", input_dtype=None, weight_dtype=None, device=None, dtype=None)
```

## Parameters

**Computation Parameters**

- **`in_channels`** (`int`): Required. Number of input channels of `Conv2d`.
- **`out_channels`** (`int`): Required. Number of output channels of `Conv2d`.
- **`kernel_size`** (`int`/`tuple`): Required. Size of the convolution kernel. It can be provided as a single value or a 2D tuple. The value range of `kernel_size` is [1, 255].
- **`output_dtype`** (`torch.dtype`): Required. Output data type. Currently, only `torch.float16` is supported.
- **`stride`** (`int`/`tuple`): Optional. Stride of `Conv2d`. The default value is `1`. It can be provided as a single value or a 2D tuple. The value range of `stride` is [1, 63].
- **`padding`** (`int`/`tuple`): Optional. Padding of `Conv2d`. The default value is `0`. It can be provided as a single value or a 2D tuple. The value range of `padding` is [0, 255].
- **`dilation`** (`int`/`tuple`): Optional. Dilation of `Conv2d`. The default value is `1`. It can be provided as a single value or a 2D tuple. The value range of `dilation` is [1, 255].
- **`groups`** (`int`): Optional. Number of groups for `Conv2d`. The default value is `1`. Currently, only the value `1` is supported.
- **`bias`** (`bool`): Optional. Specifies whether to include bias in the computation. The default value is `True`. If set to `False`, `bias` is excluded from the `QuantConv2d` computation.
- **`offset`** (`bool`): Optional. **Reserved parameter, currently not used**. The default value is `False`.
- **`offset_x`** (`int`): Optional. Actual value filled in padding. The default value is `0`.

     For example, if `padding` is `[1,1]` and `offset_x` is `1`, the fmap changes as follows.

    ![Schematic diagram of filling the actual values in the pad boundary of the feature map when padding is 1 and offset_x is 1](../../figures/en-us_image_0000001809304238.png)

- **`round_mode`** (`string`): Optional. The default value is `"rint"`. **Reserved parameter, currently not used.**
- **`device`** (`torch.device`): Optional. The default value is `None`. **Reserved parameter, not yet used**.
- **`input_dtype`** (`torch.dtype`): Optional. The input data type passed to `torch_npu.npu_quant_conv2d`. The default value is `None`, and the operator handles it according to the input tensor type.
- **`weight_dtype`** (`torch.dtype`): Optional. The data type of the weights passed to the underlying operator. The default value is `None`, and the operator handles it according to the type of the weight tensor.
- **`dtype`** (`torch.dtype`): Optional. The default value is `None`. **Reserved parameter, not yet used**.

**Computation Input**

**`quant_conv2d_input`** (`Tensor`): The data type can be `torch.int8`. The data layout can be NCHW. The shape must have four dimensions.

## Variable Description

- **`weight`** (`Tensor`): The data type can be `torch.int8`. The data layout can be NCHW. This parameter must be 4D.
- **`scale`** (`Tensor`): The data type can be `torch.float32` or `torch.int64`. The data layout can be ND. This parameter must be 1D with shape `(n,)`, where `n` matches the `out_channels` of `weight`.
- **`bias`** (`Tensor`): Optional. The data type can be `torch.int32`. The data layout can be ND. This parameter must be 1D with shape `(n,)`, where `n` matches the `out_channels` of `weight`.

## Output Description

`Tensor`

Computation result of QuantConv2d.

- If output_dtype is `torch.float16`, the output data type is `torch.float16`.
- Other data types are not supported.

## Constraints

- This API can be used in inference scenarios.
- This API supports only online inference in PyTorch static graph mode.

<!-- npu="310p" id4 -->
- Atlas inference products: Scenarios where the W axis of the output tensor is `1` are not supported.
<!-- end id4 -->

## Example

Graph mode call:

The example uses the TorchAir backend to compile a static graph. The input is a single-channel `torch.int8` feature map of size 64×64. It binds the 3×3 `weight`, quantization `scale`, and `bias` to the module before performing inference.

```python
import torch
import torch_npu
import torchair as tng

from torchair.configs.compiler_config import CompilerConfig
from torch_npu.contrib.module import QuantConv2d


torch_npu.npu.set_device(0)
config = CompilerConfig()
npu_backend = tng.get_npu_backend(compiler_config=config)

fmap = torch.randint(-1, 1, (1, 1, 64, 64), dtype=torch.int8).npu()
weight = torch.randint(-1, 1, (1, 1, 3, 3), dtype=torch.int8).npu()
scale = torch.rand((1,), dtype=torch.float32).npu()
bias = torch.randint(-1, 1, (1,), dtype=torch.int32).npu()

model = QuantConv2d(in_channels=1, out_channels=1, kernel_size=(3, 3), output_dtype=torch.float16).npu()
model.weight.data = weight
model.scale.data = scale
model.bias.data = bias

with torch.no_grad():
    static_graph_model = torch.compile(model, backend=npu_backend, dynamic=False)
    output = static_graph_model(fmap)
print("static graph result: ", output)
```

The output is a float16 tensor with shape `(1, 1, 62, 62)`.
