# (beta) torch_npu.npu_anchor_response_flags

> [!NOTICE]
> This API has been deprecated. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

* Marks all reference anchor boxes in the corresponding grid based on the grid position of the ground truth box center in the feature map.

* Equivalent calculation logic:

    The following CPU reference implementation finds the corresponding feature map grid based on the center coordinates of the ground truth box and marks all the anchor boxes of that grid.

    ```python
    import torch

    def anchor_response_flags_golden(self, featmap_size, stride, num_base_anchors):
        feat_h, feat_w = featmap_size
        gt_bboxes_cx = (self[:, 0] + self[:, 2]) * 0.5
        gt_bboxes_cy = (self[:, 1] + self[:, 3]) * 0.5

        gt_bboxes_grid_x = torch.floor(gt_bboxes_cx / stride[0]).int().clamp(0, feat_w - 1)
        gt_bboxes_grid_y = torch.floor(gt_bboxes_cy / stride[1]).int().clamp(0, feat_h - 1)
        gt_bboxes_grid_idx = gt_bboxes_grid_y * feat_w + gt_bboxes_grid_x
        responsible_grid = torch.zeros(feat_h * feat_w, dtype=torch.uint8)
        gt_bboxes_grid_idx = gt_bboxes_grid_idx.long()
        responsible_grid[gt_bboxes_grid_idx] = 1
        responsible_grid = (
            responsible_grid[:, None]
            .expand(responsible_grid.size(0), num_base_anchors)
            .contiguous()
            .view(-1)
        )
        return responsible_grid

    ```

## Prototype

```python
torch_npu.npu_anchor_response_flags(self, featmap_size, stride, num_base_anchors) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Ground truth boxes, a 2D tensor with shape `[batch, 4]`, each row represents (x1, y1, x2, y2) in order, supporting float16 and float32.
- **`featmap_size`** (`List[int]`): Feature map size [feat_h, feat_w], length is 2.
- **`stride`** (`List[int]`): The sampling step size [stride_w, stride_h] of the feature map relative to the original image, with a length of 2.
- **`num_base_anchors`** (`int`): Required. The number of base anchors per grid, must be a non-negative integer. Returns an empty tensor if set to 0.

## Return Values

`Tensor`

Returns a one-dimensional uint8 tensor of length feat_h × feat_w × num_base_anchors. 1 indicates the corresponding anchor responds, 0 indicates no response.

## Example

```python
import torch
import torch_npu

# The feature map has a height of 3 and a width of 4, with a horizontal stride of 4 and a vertical stride of 2, and each grid has 2 anchor boxes.
boxes = torch.tensor([[4., 2., 6., 4.]], device="npu")
flags = torch_npu.npu_anchor_response_flags(boxes, [3, 4], [4, 2], 2)
print(flags.shape)
```

Output:

```text
torch.Size([24])
```
