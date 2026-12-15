# (beta) torch_npu.npu_deformable_conv2d

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

- Description: Computes the output of deformable convolution using the expected input.

- Formulas:

  Assume the input (self) has the shape [N, in_channels, in_height, in_width], and the output (out) has the shape [N, out_channels, out_height, out_width]. Calculate out_height and out_width based on the existing parameters:

  $$
  out\_height = (in\_height + padding[0] + padding[1] - ((K\_H - 1) * dilation[2] + 1)) // stride[2] + 1
  $$

  $$
  out\_width = (in\_width + padding[2] + padding[3] - ((K\_W - 1) * dilation[3] + 1)) // stride[3] + 1
  $$

  Standard convolution computes the index of the sampling point:

  $$
  x = -padding[2] + ow*stride[3] + kw*dilation[3], where kw ranges from (0, K\_W-1)
  $$

  $$
  y = -padding[0] + oh * stride[2] + kh * dilation[2], where kh takes values (0, K\_H-1)
  $$

  Performs deformable convolution based on the provided offset and calculates the indices after applying the offset:

  $$
  (x,y) = (x + offsetX, y + offsetY)
  $$

  Calculates the value of the offset point using bilinear interpolation:

  $$
  (x_{0}, y_{0}) = (int(x), int(y)) \\
  (x_{1}, y_{1}) = (x_{0} + 1, y_{0} + 1)
  $$

  $$
  weight_{00} = (x_{1} - x) * (y_{1} - y) \\
  weight_{01} = (x_{1} - x) * (y - y_{0}) \\
  weight_{10} = (x - x_{0}) * (y_{1} - y) \\
  weight_{11} = (x - x_{0}) * (y - y_{0}) \\
  $$

  $$
  deformOut(x, y) = weight_{00} * self(x_{0}, y_{0}) + weight_{01} * self(x_{0}, y_{1}) + weight_{10} * self(x_{1}, y_{0}) + weight_{11} * self(x_{1}, y_{1})
  $$

  In modulation mode, multiply each interpolation result by the corresponding mask and then store it in `deformOut`. When modulation is off, the mask is equivalent to 1.

  Output is calculated using the `groups` grouping of ordinary convolution. Let the number of input channels per group $C_g = C_{\text{in}}/\text{groups}$, and output channel $j$ belongs to the grouping $g=\lfloor j/(C_{\text{out}}/\text{groups})\rfloor$:

  $$
  \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) + \sum_{k = 0}^{C_g - 1} \text{weight}(C_{\text{out}_j}, k) \star \text{deformOut}(N_i, gC_g+k)
  $$

## Prototype

```python
torch_npu.npu_deformable_conv2d(self, weight, offset, bias, kernel_size, stride, padding, dilation=[1,1,1,1], groups=1, deformable_groups=1, modulated=True) -> (Tensor, Tensor)
```

## Parameters

- **`self`** (`Tensor`): Required. 4D tensor of the input image, $self$ in the formula. Empty tensors are not supported; non-contiguous tensors are supported. The data layout is $NCHW$ or $ND$, with data stored in the following order: `[batch, in_channels, in_height, in_width]`. Here, in_height \* in_width must not exceed 2147483647.
- **`weight`** (`Tensor`): Required. A learnable 4D tensor for the convolutional kernel, $weight$ in the formula. Empty tensors are not supported; non-contiguous tensors are supported. The data layout is $NCHW$ or $ND$, and must match that of `self`. The data is stored in the following order: `[out_channels, in_channels / groups, filter_height, filter_width]`, where `filter_height` represents the height of the kernel and `filter_width` represents the width of the kernel.
- **`offset`** (`Tensor`): Required. A 4D tensor for coordinate offsets and masks. For each sampling point, offsetX and offsetY represent the horizontal and vertical offsets, respectively, in units of input pixels. Let K = deformable_groups × filter_height × filter_width; channels [0, K) store offsetX, and channels [K, 2K) store offsetY. When modulation is enabled, the last K channels store the mask. Empty tensors are not supported, but non-contiguous tensors are supported. The data layout is $NCHW$ or $ND$, and the data layout must match that of `self`. When `modulated` is True, the data is stored in the following order: `[batch, deformable_groups * filter_height * filter_width * 3, out_height, out_width]`. When `modulated` is False, the data is stored as `[batch, deformable_groups * filter_height * filter_width * 2, out_height, out_width]`.
- **`bias`** (`Tensor`): Optional. A 1D tensor that adds an additive bias to the filter output, $bias$ in the formula. Empty tensors are not supported, but non-contiguous tensors are supported. The data layout is $ND$. Passing `None` indicates no bias. If not `None`, the data is stored in `[out_channels]` order.
- **`kernel_size`** (`List[int]`): Required. Kernel size, $K\_H$ and $K\_W$ in the formula. This parameter must be a tuple or list of two integers, ($K\_H$, $K\_W$). Each element must be greater than 0. $K\_H * K\_W$ must not exceed 2048, and $K\_H * K\_W * in\_channels/groups$ must not exceed 65535.
- **`stride`** (`List[int]`): Required. A list of 4 integers representing the sliding window stride for each input dimension, $stride$ in the formula. The dimension order is interpreted according to `self`'s data format. All elements must be greater than zero, and the N and C dimensions must be set to 1.
- **`padding`** (`List[int]`): Required. A list of 4 integers specifying the non-negative pixel padding for the four sides of the input in the order [top, bottom, left, right], $padding$ in the formula.
- **`dilation`** (`List[int]`): Optional. A list of 4 integers representing the dilation factor for each input dimension, $dilation$ in the formula. The order of dimensions is interpreted according to `self`'s data format. All elements must be greater than zero, and N and C dimensions must be set to 1. The default value is `[1, 1, 1, 1]`.
- **`groups`** (`int`): Optional. Of type `int32`, representing the number of groups from input channels to output channels. Both `in_channels` and `out_channels` must be divisible by the number of `groups`, and the value of `groups` must be greater than zero. The default value is `1`.
- **`deformable_groups`** (`int`): Optional. Of type `int32`, representing the number of deformable group partitions. `in_channels` must be divisible by `deformable_groups`, and the value of `deformable_groups` must be greater than zero. The default value is `1`.
- **`modulated`** (`bool`): Optional. Specifies whether `offset` contains a mask. Default value: `True`. If `False`, `offset` does not contain a mask.

## Return Values

- **conv_output** (`Tensor`): The resulting tensor after deformable convolution, $out$ in the formula. Empty tensors are not supported, but non-contiguous tensors are supported. The shape is `[batch, out_channels, out_height, out_width]`. The data format must be the same as `self`.
- **deformable_offset** (`Tensor`): The sampled result tensor of deformable convolution, $deformOut$ in the formula. Empty tensors are not supported; non-contiguous tensors are supported. The shape is `[batch, in_channels, out_height * K_H, out_width * K_W]`. The data format must be the same as `self`.

## Constraints

- This API supports only single-operator mode.

<!-- npu="A3,910b,910,310p" id6 -->
- Atlas A3 training products, Atlas A2 training products, Atlas inference products, Atlas training products: All input parameters of tensor type, regardless of the data type entered, will be automatically converted to `torch.float32`. The data type of output parameters is `torch.float32`.
<!-- end id6 -->
<!-- npu="950" id7 -->
- Ascend 950PR&950DT products: The input and output data types remain consistent, supporting `torch.float16`, `torch.float32`, and `torch.bfloat16`. The `modulated` parameter can only be configured as True.
<!-- end id7 -->

## Example

An example uses a 5×5 convolution kernel and 1 deformable group. Each sampling location corresponds to a horizontal offset, vertical offset, and a modulation mask, so the number of channels in `offset` is 75.

```python
import torch, torch_npu
x = torch.rand(16, 32, 32, 32).npu()
weight = torch.rand(32, 32, 5, 5).npu()
offset = torch.rand(16, 75, 32, 32).npu()
output, deformable_offset = torch_npu.npu_deformable_conv2d(x, weight, offset, None, kernel_size=[5, 5], stride = [1, 1, 1, 1], padding = [2, 2, 2, 2])
print(output.shape)
print(deformable_offset.shape)
```

Output of one run:

```text
torch.Size([16, 32, 32, 32])
torch.Size([16, 32, 160, 160])
```
