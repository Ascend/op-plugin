# (beta) torch_npu.npu_grid_assign_positive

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

Performs positive sample assignment calculation, assigning detection boxes to GT based on the IoU threshold.

## Prototype

```python
torch_npu.npu_grid_assign_positive(self, overlaps, box_responsible_flags, max_overlaps, argmax_overlaps, gt_max_overlaps, gt_argmax_overlaps, num_gts, pos_iou_thr, min_pos_iou, gt_max_assign_all) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Required. A tensor of type `torch.float16` or `torch.float32`, with shape `(n,)`, corresponding to `assigned_gt_inds` in the example call.
- **`overlaps`** (`Tensor`): Required. Has the same data type as `self`, representing the IoU between `gt_bboxes` and `bboxes`, with shape `(k, n)`.
- **`box_responsible_flags`** (`Tensor`): Required. Supports `torch.uint8`. The shape is `(number of candidate boxes,)`. Marks whether the corresponding candidate box participates in positive-sample assignment for the current grid.
- **`max_overlaps`** (`Tensor`): Required. The maximum IoU between each proposal box and all ground truth boxes, with shape (num_proposals,). The data type is the same as `self`.
- **`argmax_overlaps`** (`Tensor`): Required. The index of the ground truth box corresponding to the maximum IoU for each candidate box, with shape (number of candidate boxes,). Data type is `torch.int32`.
- **`gt_max_overlaps`** (`Tensor`): Required. The maximum IoU between each ground truth box and all candidate boxes, with shape (number of ground truth boxes,). The data type is the same as `self`.
- **`gt_argmax_overlaps`** (`Tensor`): Required. The index of the candidate box with the highest IoU for each ground-truth box, with shape (number of ground-truth boxes,). Data type is `torch.int32`.
- **`num_gts`** (`int`): Required. Number of ground truth items, passed as a Python `int`.
- **`pos_iou_thr`** (`float`): Required. When the candidate box flag is valid and its maximum IoU is greater than this value, the candidate box is assigned to the corresponding ground-truth box.
- **`min_pos_iou`** (`float`): Required. When the maximum IoU between a ground-truth box and a candidate box is greater than this value, the candidate participates in positive-sample assignment by highest IoU.
- **`gt_max_assign_all`** (`bool`): Required. Specifies whether to assign all detection boxes that have the same highest overlap with a certain gt to that gt.

## Return Values

`Tensor`

Assignment results for each candidate box. The shape and data type are the same as those of `self`.

## Example

The example assigns 2 ground truth boxes to 4 candidate boxes. The rows of `overlaps` correspond to ground truth boxes, and the columns correspond to candidate boxes.

```python
import torch, torch_npu
assigned_gt_inds = torch.rand(4).npu()
overlaps = torch.rand(2,4).npu()
box_responsible_flags = torch.tensor([1, 1, 1, 0], dtype=torch.uint8).npu()
max_overlaps = torch.rand(4).npu()
argmax_overlaps = torch.tensor([1, 0, 1, 0], dtype=torch.int32).npu()
gt_max_overlaps = torch.rand(2).npu()
gt_argmax_overlaps = torch.tensor([1, 0],dtype=torch.int32).npu()
num_gts = overlaps.size(0)
output = torch_npu.npu_grid_assign_positive(assigned_gt_inds, overlaps, box_responsible_flags, max_overlaps, argmax_overlaps, gt_max_overlaps, gt_argmax_overlaps, num_gts, 0.5, 0., True)
print(output.shape)
```

Output of one run:

```text
torch.Size([4])
```
