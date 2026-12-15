# (beta) torch_npu.contrib.module.ROIAlign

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

Performs a region of interest alignment (ROIAlign) operation using the NPU API.

## Prototype

```python
torch_npu.contrib.module.ROIAlign(output_size, spatial_scale, sampling_ratio, aligned=True)
```

## Parameters

**Computation Parameters**

- **`output_size`** (`Tuple`): `(height, width)`, represents the height and width of the output.
- **`spatial_scale`** (`float`): The scaling factor of the input box coordinates relative to the original input image, used to map the ROI box coordinates to the feature map scale. The value must be positive.
- **`sampling_ratio`** (`int`): The number of input samples collected for each output sample. 0 means dense sampling.
- **`aligned`** (`bool`): If the value is `False`, the original implementation in Detectron is used. If the value is `True`, the results can be aligned more accurately. The default value is `True`.

    > [!NOTE]
    > aligned=True meaning:
    > Given a continuous coordinate `c`, use `floor(c - 0.5)` and `ceil(c - 0.5)` to compute its two neighboring pixel indices (in the pixel model). For example, `c = 1.3` has a discrete index pixel neighborhood of `[0]` and `[1]` (sampling the underlying signal from continuous coordinates 0.5 to 1.5). However, the original ROIAlign (`aligned=False`) does not subtract 0.5 when computing neighboring pixel indices, so when performing bilinear interpolation, it uses pixels that are not fully aligned (slightly misaligned relative to our pixel model). When `aligned=True`, the ROI is first properly scaled, then shifted by -0.5 before calling ROIAlign. This generates the correct neighborhood. For relevant validation, see [detectron2/tests/layers/test_roi_align.py](https://github.com/facebookresearch/detectron2/blob/v0.2/tests/layers/test_roi_align.py). If ROIAlign is used with convolutional layers, the difference does not affect the model's performance.

**Computation Input**

- **`input_tensor`** (`Tensor`): Input tensor, in `NCHW` format.
- **`rois`** (`Tensor`): ROI boxes, a 2D tensor with the second dimension of size 5, where the first column represents the ROI box index and the remaining 4 columns are the coordinates of the ROI box.

## Return Values

`Tensor` 

ROIAlign calculation result.

## Example

Example of performing ROIAlign on a single-channel feature map of size 6×6. Each row of ROI data corresponds to the batch index and `(x1, y1, x2, y2)`, with coordinates mapped to the feature map after being multiplied by `spatial_scale`.

```python
import torch, torch_npu
from torch_npu.contrib.module import ROIAlign
input1 = torch.FloatTensor([[[[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18], [19, 20, 21, 22, 23, 24], [25, 26, 27, 28, 29, 30], [31, 32, 33, 34, 35, 36]]]]).npu()
roi = torch.tensor([[0, -2.0, -2.0, 22.0, 22.0]]).npu()
output_size = (3, 3)
spatial_scale = 0.25
sampling_ratio = 2
aligned = False
input1.requires_grad = True
model = ROIAlign(output_size, spatial_scale, sampling_ratio, aligned=aligned).npu()
output = model(input1, roi)
output.sum().backward()
print(output.shape)
```

One ROI corresponds to a 3×3 output feature map.
