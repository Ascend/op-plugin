# (beta) torch_npu.contrib.module.ModulatedDeformConv

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas inference products</term>: Supported
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas training products</term>: Supported
<!-- end id4 -->

## Function

Applies an NPU-based modulated deformable 2D convolution operation.

## Prototype

```python
torch_npu.contrib.module.ModulatedDeformConv(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, deformable_groups=1, bias=True, pack=True)
```

## Parameters

**Computation Parameters**

- **`in_channels`** (`int`): Required. The number of channels in the input image.
- **`out_channels`** (`int`): Required. The number of channels produced by the convolution.
- **`kernel_size`** (`int` or `Tuple`): Required. The size of the convolution kernel.
- **`stride`** (`int`): Optional. Convolution stride. Default value is `1`.
- **`padding`** (`int`): Optional. Adds zero padding to both sides of the input. The default value is `0`.
- **`dilation`** (`int`): Optional. Spacing of the kernel elements. Default value is `1`.
- **`groups`** (`int`): Optional. The number of blocked connections from input channels to output channels. The default value is `1`.
- **`deformable_groups`** (`int`): Optional. The number of deformable groups. The default value is `1`.
- **`bias`** (`bool`): Optional. If set to `True`, a learnable bias is added to the output. The default value is `True`.
- **`pack`** (`bool`): Optional. The default value is `True`. The module internally uses `conv_offset` convolution to generate offsets and masks. When set to `False`, the caller provides the offsets and masks.

**Computation Input**

- **`x`** (`Tensor | tuple[Tensor, Tensor, Tensor]`): Required input. When `pack=True`, it is an input tensor of shape `(N, C, H, W)`. When `pack=False`, it is `(input, offset, mask)`.
- **`offset`** (`Tensor`): Provided by the caller in the input tuple when `pack=False`. Represents the 2D offset of each convolution sampling point, with shape `(N, 2 * K, H_out, W_out)`.
- **`mask`** (`Tensor`): Provided by the caller in the input tuple when `pack=False`. Represents the modulation mask of each sampling point, with shape `(N, K, H_out, W_out)`. Internally generated masks are mapped to `[0, 1]` through sigmoid.

Here, `K = deformable_groups * kernel_height * kernel_width`, and `H_out` and `W_out` are the output spatial dimensions.

## Return Values

`Tensor`

Convolution calculation result.

## Constraints

ModulatedDeformConv only implements operations for the `torch.float32` data type. When `pack=True`, the module initializes the weights and biases of the internal convolution `conv_offset` to 0.

## Example

Example performs deformable convolution on an input with a batch size of 2, 32 channels, and a spatial size of 5×5. The module uses a 1×1 convolution kernel to internally generate sampling offsets and modulation masks.

```python
import torch, torch_npu
from torch_npu.contrib.module import ModulatedDeformConv
m = ModulatedDeformConv(32, 32, 1).npu()
input_tensor = torch.randn(2, 32, 5, 5).npu()
output = m(input_tensor)
print(output.shape)
```

The sample output is as follows.

```text
torch.Size([2, 32, 5, 5])
```
