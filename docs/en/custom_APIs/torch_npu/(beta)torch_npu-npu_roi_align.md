# (beta) torch_npu.npu_roi_align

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

Obtains the candidate region feature matrix from a feature map. This is a custom Faster R-CNN operator.

## Prototype

```python
torch_npu.npu_roi_align(features, rois, spatial_scale, pooled_height, pooled_width, sample_num, roi_end_mode) -> Tensor
```

## Parameters

- **`features`** (`Tensor`): Required. Feature map to be processed, and must be a 4-dimensional tensor.
- **`rois`** (`Tensor`): Required. ROI positions. Supports a 2D tensor with shape `(N, 5)`. `N` represents the number of ROIs, and `5` represents the image index of the ROI and the ROI coordinates, namely `index`, `x0`, `y0`, `x1`, and `y1`.
- **`spatial_scale`** (`float`): Required. Specifies the scaling ratio between `features` and the original image. The data type can be `float32`.
- **`pooled_height`** (`int`): Required. Specifies the height of the output image. The data type can be `int32`.
- **`pooled_width`** (`int`): Required. Specifies the width of the output image. The data type can be `int32`.
- **`sample_num`** (`int`): Required. Specifies the number of sampling points per pooling unit in the height and width directions. When set to `0`, the number of sampling points is determined adaptively based on the scaled ROI size and the pooling output size. Data type supported is `int32`.
- **`roi_end_mode`** (`int`): Required. Specifies how ROI coordinates are processed before pooling. The data type can be `int32`. `0` does not offset coordinates. `1` adds `spatial_scale` to the scaled bottom-right coordinate. Values `2` and `3` both subtract `0.5` from all four scaled coordinates, for the PyTorch and MMDetection alignment modes, respectively.

## Constraints

The operator implementation is consistent with the NumPy implementation. However, compared to the CUDA implementation, the backward computation of this operator has precision differences.

## Example

Extracts one ROI from a single-channel 6 x 6 feature map and sets both `pooled_height` and `pooled_width` to 3, producing a 3 x 3 feature matrix.

```python
import torch
import torch_npu

x = torch.arange(1, 37, dtype=torch.float32, device="npu").reshape(1, 1, 6, 6)
rois = torch.tensor([[0, -2.0, -2.0, 22.0, 22.0]], device="npu")
out = torch_npu.npu_roi_align(x, rois, 0.25, 3, 3, 2, 0)
print(out.cpu())
```

The output is a 3 x 3 ROI feature matrix.

```text
tensor([[[[ 4.5000,  6.5000,  8.5000],
          [16.5000, 18.5000, 20.5000],
          [28.5000, 30.5000, 32.5000]]]])
```
