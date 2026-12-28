# (beta) torch_npu.npu_nms_v4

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

Performs non-maximum suppression on candidate boxes, filters by score threshold and inter-box IoU, and returns the indices and valid count of the selected boxes.

## Prototype

```python
torch_npu.npu_nms_v4(boxes, scores, max_output_size, iou_threshold, scores_threshold, pad_to_max_output_size=False) -> (Tensor, Tensor)
```

## Parameters

- **`boxes`** (`Tensor`): Required. A 2D float tensor with shape `[num_boxes, 4]`. Each box provides a pair of diagonal vertex coordinates in the order `[y1, x1, y2, x2]`.
- **`scores`** (`Tensor`): Required. A 1-dimensional float tensor with shape [num_boxes], representing a score corresponding to each box.
- **`max_output_size`** (`Scalar`): Required. Scalar for the maximum number of boxes to select under non-max suppression.
- **`iou_threshold`** (`Tensor`): Required. 0D floating-point tensor, IoU threshold between boxes. When the IoU between a candidate box and a retained higher-scoring box exceeds this value, the candidate box is suppressed.
- **`scores_threshold`** (`Tensor`): Required. A 0-dimensional float tensor, representing the minimum score threshold for candidate boxes. The value should be consistent with the scale used by the input scores.
- **`pad_to_max_output_size`** (`bool`): Optional. If set to `True`, the output `selected_indices` will be padded to the length of max_output_size. The default value is `False`.

## Return Values

- **`selected_indices`** (`Tensor`): a 1-dimensional integer tensor of shape [M], representing the indices selected from the `boxes` tensor, where M <= max_output_size.
- **`valid_outputs`** (`Tensor`): A 0-dimensional integer tensor representing the number of valid elements in `selected_indices`, with valid elements arranged at the front in order.

## Example

Select candidate boxes from the input box and corresponding scores, and return the selected indices and their valid count.

```python
import torch
import torch_npu
boxes=torch.randn(100,4).npu()
scores=torch.randn(100).npu()
boxes.uniform_(0,100)
scores.uniform_(0,1)
max_output_size = 20
iou_threshold = torch.tensor(0.5).npu()
scores_threshold = torch.tensor(0.3).npu()
npu_output = torch_npu.npu_nms_v4(boxes, scores, max_output_size, iou_threshold, scores_threshold)
print(npu_output)
```

Output of one run:

```text
(tensor([57, 65, 25, 45, 43, 12, 52, 91, 23, 78, 53, 11, 24, 62, 22, 67,  9, 94,
        54, 92], device='npu:0', dtype=torch.int32), tensor(20, device='npu:0', dtype=torch.int32))
```
