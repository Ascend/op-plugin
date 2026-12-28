# (beta) torch_npu.npu_conv3d

> [!NOTICE]  
> This API has been deprecated and can be replaced with the `torch.nn.functional.conv3d` API.

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

Applies a 3D convolution to an input image composed of multiple input planes.

## Prototype

```python
torch_npu.npu_conv3d(input, weight, bias, stride, padding, dilation, groups) -> Tensor
```

## Parameters

- **`input`** (`Tensor`): Required. Input tensor with shape `(minibatch, in_channels, iT, iH, iW)`. `iT`, `iH`, and `iW` are the depth, height, and width of the input, respectively.
- **`weight`** (`Tensor`): Required. Convolution kernel tensor with shape `(out_channels, in_channels/groups, kT, kH, kW)`. `kT`, `kH`, and `kW` are the depth, height, and width of the convolution kernel, respectively.
- **`bias`** (`Tensor`): Required. Can be set to `None`. When passing a tensor, the shape should be (out_channels,).
- **`stride`** (`List[int]`): Required. Specifies the convolution stride in depth, height, and width, with each element being a positive integer.
- **`padding`** (`List[int]`): Required. Specifies the amount of padding on both sides of the input for depth, height, and width, with each element being a non-negative integer.
- **`dilation`** (`List[int]`): Required. Specifies the spacing of convolution kernel elements in depth, height, and width, with each element being a positive integer.
- **`groups`** (`int`): Required. Must be a positive integer. The number of input and output channels must be divisible by groups.
