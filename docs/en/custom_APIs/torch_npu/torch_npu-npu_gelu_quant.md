# torch_npu.npu_gelu_quant

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->

## Function

- API function: Applies the Gaussian Error Linear Unit (GELU) activation to a tensor and then performs static or dynamic quantization on the result.

- Formulas:

  - **First compute Gelu to obtain geluOut**

     - approximate = "tanh"

       $$
       geluOut = 0.5 * self * (1 + Tanh(\sqrt{2 / \pi} * (self + 0.044715 * self^{3})))
       $$

     - approximate = "none"

       $$
       geluOut = 0.5 * self * [1 + erf(self/\sqrt{2})]
       $$

  - **Then quantize geluOut**

     - quant_mode = "static"

       $$
       y = round\_to\_dstType(geluOut * input\_scale + input\_offset, round\_mode)
       $$

     - quant_mode = "dynamic"

       $$
       geluOut = geluOut * input\_scale \\
       Max = amax(abs(geluOut), dim=-1, keepdim=True) \\
       scale\_keepdim = Max / maxValue \\
       y = round\_to\_dstType(geluOut / scale\_keepdim, round\_mode) \\
       out\_scale = squeeze(scale\_keepdim, dim=-1)
       $$

  - maxValue: Maximum value of the corresponding data type.

    | Data Type | maxValue |
    | :---: | :---: |
    | `torch.int8` | 127 |
    | `torch.float8_e4m3fn` | 448 |
    | `torch.float8_e5m2` | 57344 |
    | `torch_npu.hifloat8` | 32768 |

## Prototype

```python
torch_npu.npu_gelu_quant(self, *, input_scale=None, input_offset=None, approximate="none", quant_mode="dynamic", dst_type=None, round_mode="rint") -> (Tensor, Tensor)
```

## Parameters

- **`self`** (`Tensor`): Required. Input tensor to be activated by Gelu and quantized. The data type can be `torch.float16`, `torch.bfloat16`, or `torch.float32`. The data layout can be ND. Non-contiguous tensors are supported. Empty tensors are not supported.
  - When `quant_mode` is `"dynamic"`, the shape can have 2 to 8 dimensions.
  - When `quant_mode` is `"static"`, the shape can have 1 to 8 dimensions.
- **`*`**: Position delimiter used to distinguish positional arguments from keyword arguments. Variables before it are positional arguments and must be passed in order. Variables after it are optional keyword arguments that can be passed in any order using key-value pairs. If not specified, their default values are used.
- **`input_scale`** (`Tensor`): Optional. Input quantization scale (static scenario) or smooth scaling scale (dynamic scenario). The data type must be the same as that of `self` or use a higher precision (for example, `self` is `torch.bfloat16` and `input_scale` is `torch.float32`). Only a 1D shape is supported, and the size can only be the last-axis dimension of `self` or 1. Non-contiguous tensors are supported. The data layout can be ND. When `quant_mode` is `"static"`, this parameter is required and cannot be `None`. When `quant_mode` is `"dynamic"`, it is optional.
- **`input_offset`** (`Tensor`): Optional. Bias of the quantized input in the static quantization scenario. The default value is `None`. The data type and shape must be consistent with those of `input_scale`, and only a 1D shape is supported. When `quant_mode` is `"dynamic"` and `input_scale` is `None`, `input_offset` must also be `None`.
- **`approximate`** (`str`): Optional. GELU approximation mode. Valid values are "none" and "tanh", corresponding to ERF and tanh modes, respectively. Default value: "none".
- **`quant_mode`** (`str`): Optional. Quantization mode. The value can be `"static"` (static quantization) or `"dynamic"` (dynamic quantization). The default value is `"dynamic"`.
- **`dst_type`** (`int`): Optional. Specifies the data type of the quantized output `y`. The data type can be `torch.int8`, `torch_npu.hifloat8`, `torch.float8_e5m2`, or `torch.float8_e4m3fn`. The default value is `None`, which indicates `torch.int8`.
- **`round_mode`** (`str`): Optional. The rounding mode during quantization, default value is `"rint"`. `rint` rounds to the nearest representable value with ties to even, `round` rounds half away from zero, and `hybrid` is the stochastic rounding of HIF8.
  - When `dst_type` is `torch.int8`, `torch.float8_e4m3fn`, or `torch.float8_e5m2`, only `"rint"` is supported.
  - When `dst_type` is `torch_npu.hifloat8`, `"round"` and `"hybrid"` are supported.

## Return Values

- **`y`** (`Tensor`): Result of quantization after Gelu activation. The data type is specified by `dst_type`, and the shape is the same as that of the input `self`. When `dst_type` is `torch_npu.hifloat8`, the data type of `y` is `torch.uint8` (which actually carries the `torch_npu.hifloat8` type).
- **`out_scale`** (`Tensor`): Quantization scale computed during dynamic quantization. The data type is `torch.float32`, and the shape is the shape of `self` with the last dimension removed. When `quant_mode` is `"static"`, `out_scale` is an empty tensor.

## Constraints

- This API can be used in inference scenarios.
- This API supports single-operator mode and graph mode.
- When `dst_type` is `torch_npu.hifloat8`, `round_mode` must be `"round"` or `"hybrid"`. The default value `"rint"` is not supported.

## Example

- Single-operator call

    ```python
  # Use the default settings when the quantization mode is not explicitly specified, quantize the GELU result, and return the corresponding scale.
  import torch
  import torch_npu

  x = torch.randn((32,128), dtype=torch.float32).npu()
  y, scale = torch_npu.npu_gelu_quant(x)
  ```

- Graph mode call

    ```python
  import torch
  import torch_npu
  import torchair
  import numpy as np

  class NetModel(torch.nn.Module):
      def __init__(self):
          super().__init__()
      def forward(self, x, input_scale=None, input_offset=None, approximate='none', quant_mode='dynamic', dst_type=None, round_mode="rint"):
          return torch_npu.npu_gelu_quant(x, input_scale=input_scale, input_offset=input_offset, approximate=approximate, quant_mode=quant_mode, dst_type=dst_type, round_mode=round_mode)
  # Execute GELU and dynamic quantization in a TorchAir graph, and retrieve the quantized result and its scale.
  x = torch.randn((32,128), dtype=torch.float16).npu()
  model = NetModel()
  config = torchair.CompilerConfig()
  npu_backend = torchair.get_npu_backend(compiler_config=config)
  model = torch.compile(model, backend=npu_backend, dynamic=True)
  y, scale = model(x)
  ```
