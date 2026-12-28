# (beta) torch_npu.contrib.function.npu_single_level_responsible_flags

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

Uses an NPU operator to generate responsible flags for anchors in a single feature map.

## Prototype

```python
torch_npu.contrib.function.npu_single_level_responsible_flags(featmap_size, gt_bboxes, stride, num_base_anchors)
```

## Parameters

- **`featmap_size`** (`tuple[int, int] | list[int]`): Size of the feature map, arranged as `[height, width]`.
- **`gt_bboxes`** (`Tensor`): Ground-truth boxes with shape `(num_boxes, 4)`, with coordinates in order `(x1, y1, x2, y2)`.
- **`stride`** (`tuple[int, int] | list[int]`): Sampling stride at the current level, arranged as `[stride in width direction, stride in height direction]`.
- **`num_base_anchors`** (`int`): Number of base anchors.

## Return Values

`Tensor` 

Represents the valid flag for each anchor point in a single-layer feature map. The output size is [featmap\_size[0] \* featmap_size[1] \* num\_base\_anchors].

> [!NOTE]
>
> The `torch_npu.npu_anchor_response_flags` called by this API has been marked as deprecated and may trigger deprecation warnings at runtime.

## Example

Example calculates anchor box matching labels for feature maps of three different resolutions separately. The image boxes are input as a `(128, 4)` tensor, with 3 base anchor boxes set at each position.

```python
import torch
import torch_npu
from torch_npu.contrib.function import npu_single_level_responsible_flags
featmap_sizes = [[10, 10], [20, 20], [40, 40]]
stride = [[32, 32], [16, 16], [8, 8]]
gt_bboxes = torch.randint(0, 512, size=(128, 4)).npu()
num_base_anchors = 3
featmap_level = len(featmap_sizes)
for i in range(featmap_level):
    out = npu_single_level_responsible_flags(featmap_sizes[i],gt_bboxes,stride[i],num_base_anchors)
    print(out.shape, out.max(), out.min())
```

The lengths of the three outputs are 300, 1200, and 4800, respectively, with each element represented by `0` or `1` to indicate whether the anchor box matches.
