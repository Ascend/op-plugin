# (beta) torch_npu.contrib.module.Focus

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

Replaces the native `Focus` module in YOLOv5 with an NPU affinity implementation.

## Prototype

```python
torch_npu.contrib.module.Focus(c1, c2, k=1, s=1, p=None, g=1, act=True)
```

## Parameters

**Computation Parameters**

- **`c1`** (`int`): Required. Number of channels in the input image. The value must be a positive integer.
- **`c2`** (`int`): Required. Number of channels produced by the convolution. The value must be a positive integer.
- **`k`** (`int`): Optional. Size of the convolution kernel. The default value is `1`.
- **`s`** (`int`): Optional. Convolution stride. The default value is `1`.
- **`p`** (`int`): Optional. Convolution padding size. The default value is `None`, which means the padding amount is automatically calculated based on the kernel size. The value range is an integer greater than or equal to 0.
- **`g`** (`int`): Optional. Number of groups from input channels to output channels. The default value is `1`.
- **`act`** (`bool`): Optional. Specifies whether to use the activation function. The default value is `True`.

**Computation Input**

- **x** (`Tensor`): Required. Input tensor with shape `(N, c1, H, W)`, where `N` is the batch size. The number of channels must match the constructor parameter `c1`, and both the height `H` and width `W` must be even.

## Return Values

`Tensor`

Focus calculation results.

## Example

The example input has 8 channels. Focus samples from four groups of spaced positions and concatenates them, then uses convolution to generate 13 output channels. Gradients are allowed to be computed on the input to verify backpropagation.

```python
import torch, torch_npu
from torch_npu.contrib.module import Focus
input = torch.randn(4, 8, 300, 40).npu()
input.requires_grad_(True)
fast_focus = Focus(8, 13).npu()
output = fast_focus(input)
output.sum().backward()
print(output.shape)
```

The output shape is `(4, 13, 150, 20)`.
