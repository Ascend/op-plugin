# (beta) torch_npu.contrib.module.PSROIPool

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

Performs position-sensitive pooling on the regions of interest in the input feature map to obtain features with a fixed spatial size. It can be used to extract features from candidate regions of different sizes in object detection.

## Prototype

```python
torch_npu.contrib.module.PSROIPool(pooled_height=7, pooled_width=7, spatial_scale=0.0625, group_size=7, output_dim=22)
```

## Parameters

**Computation Parameters**

- **`pooled_height`** (`int`) - Pooled height.
- **`pooled_width`** (`int`) - pooling width.
- **`spatial_scale`** (`float`) - Scale the input box according to this parameter value.
- **`group_size`** (`int`) - The number of groups in the position-sensitive score map.
- **`output_dim`** (`int`) - number of output channels.

**Computation Input**

- **`features`** (`Tensor`) - A feature map with shape `(N, C, H, W)`, where `C = output_dim * group_size * group_size`.
- **`rois`** (`Tensor`) - ROI information tensor, at least three-dimensional, with the second dimension of size 5, corresponding to batch index and `x1, y1, x2, y2` coordinates. When shaped `(N, 5, R)`, `R` represents the number of ROIs per image.

## Return Values

`Tensor` 

The result of PSROIPool has a shape of (`rois.size(0) * rois.size(2)`, `output_dim`, `pooled_height`, `pooled_width`).

## Constraints

Only implemented `pooled_height == pooled_width == group_size`.

## Example

Example of performing position-sensitive pooling on a feature map containing 8 channels. The pooling height, width, and group size are all 2, and the number of output channels is 2. Use `spatial_scale=1.0` because the ROI coordinates are already at the feature map scale.

```python
import torch
import torch_npu
from torch_npu.contrib.module import PSROIPool

features = torch.ones((1, 8, 4, 4), device="npu")
rois = torch.tensor([[[0.], [0.], [0.], [3.], [3.]]], device="npu")
model = PSROIPool(pooled_height=2, pooled_width=2, spatial_scale=1.0, group_size=2, output_dim=2).npu()
print(model(features, rois).shape)
```

The sample output is as follows.

```text
torch.Size([1, 2, 2, 2])
```
