# (beta) torch_npu.npu_ps_roi_pooling

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Performs Position Sensitive ROI Pooling.

## Prototype

```python
torch_npu.npu_ps_roi_pooling(x, rois, spatial_scale, group_size, output_dim) -> Tensor
```

## Parameters

- **`x`** (`Tensor`): Required. Input feature map with shape `(N, C, H, W)`. `N` is the batch size, `C = output_dim * group_size**2`, and `H` and `W` are the height and width of the feature map, respectively.
- **`rois`** (`Tensor`): Tensor with shape `(batch, 5, rois_num)` that describes the ROIs. Each ROI consists of five elements: `batch_id`, `x1`, `y1`, `x2`, and `y2`. `batch_id` is the index of the input feature map, and `x1`, `y1`, `x2`, and `y2` must be greater than or equal to `0.0`.
- **`spatial_scale`** (`float`): Scaling factor that maps input coordinates to ROI coordinates. The data type can be `float32`.
- **`group_size`** (`int`): Specifies the number of groups used to encode the position-sensitive score map. This value must be in the range `(0, 128)`. The data type can be `int32`.
- **`output_dim`** (`int`): Number of output channels. The value must be greater than 0, and the data type can be `int32`.

## Example

The input contains 2 feature maps. An ROI is specified for batch indices 0 and 1, respectively. The number of groups and the number of output channels are both 2, corresponding to an input channel number of 2×2×2.

```python
import torch
import torch_npu

x = torch.arange(1, 65, dtype=torch.float16, device="npu").reshape(2, 8, 2, 2)
rois = torch.tensor(
    [[[0.], [0.], [0.], [2.], [2.]], [[1.], [0.], [0.], [2.], [2.]]],
    dtype=torch.float16, device="npu",
)
output = torch_npu.npu_ps_roi_pooling(x, rois, 0.5, 2, 2)
print(output.shape)
```

Output:

```text
torch.Size([2, 2, 2, 2])
```
