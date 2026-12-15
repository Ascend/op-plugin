# (beta) torch\_npu.npu\_batch\_nms

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

## Supported Products

<!-- npu="910" id1 -->
- <term>Atlas training products</term>: Supported
<!-- end id1 -->
<!-- npu="310p" id2 -->
- <term>Atlas inference products</term>: Supported
<!-- end id2 -->

## Function

Performs Non-Maximum Suppression (NMS) on the detection boxes of each category in a batch processing manner to remove redundant detection boxes, and outputs the retained detection boxes along with their corresponding categories and scores.

## Prototype

```python
torch_npu.npu_batch_nms(self, scores, score_threshold, iou_threshold, max_size_per_class, max_total_size, change_coordinate_frame=False, transpose_box=False) -> (Tensor, Tensor, Tensor, Tensor)
```

## Parameters

- **`self`** (`Tensor`): Required. The input tensor, including batch size, data type `torch.float16`, example input: [batch_size, num_anchors, q, 4], where q=1 or q=`num_classes`.
- **`scores`** (`Tensor`): Required. Input score tensor, with data type `torch.float16`. Example input: [batch_size, num_anchors, num_classes].
- **`score_threshold`** (`float`): Required. Specifies the threshold for the score filter, used to filter boxes and remove boxes with low scores. The data type is `float32`.
- **`iou_threshold`** (`float`): Required. Intersection over Union (IoU) threshold. Candidate boxes are suppressed if their IoU with retained boxes exceeds this threshold. The data type is `float32`.
- **`max_size_per_class`** (`int`): Required. Specifies the maximum number of selectable boxes for each class.
- **`max_total_size`** (`int`): Required. Specifies the maximum number of boxes that can be selected for each batch.
- **`change_coordinate_frame`** (`bool`): Optional. Specifies whether to normalize the output bounding box coordinate matrix. Default value: `False`.
- **`transpose_box`** (`bool`): Optional. Determines whether to insert a transpose before this OP. The default value is `False`. `True` indicates that boxes are arranged as `(4, N)`. False indicates that boxes are arranged as `(N, 4)`.

## Return Values

- **`nmsed_boxes`** (`Tensor`): 3D tensor with shape \(batch, max\_total\_size, 4\), specifying the nms frame for each batch output, data type `torch.float16`.
- **`nmsed_scores`** (`Tensor`): 2D tensor with shape `(batch, max_total_size)`, specifying the nms score for each batch output. Data type `torch.float16`, batch matches the batch parameter `nmsed_boxes`.
- **`nmsed_classes`** (`Tensor`): 2D tensor with shape `(batch, max_total_size)`, specifying the nms category for each batch output, data type `torch.float16`.
- **`nmsed_num`**(`Tensor`): A 1D tensor with shape \(batch\), specifying the valid number of nmsed\_boxes, data type `torch.int32`.

## Example

The example performs batch non-maximum suppression by category. Returns the retained boxes, scores, categories, and the number of valid results for each batch.

```python
import torch, torch_npu
boxes = torch.randn(8, 2, 4, 4, dtype = torch.float16).to("npu")
scores = torch.randn(8, 2, 4, dtype = torch.float16).to("npu")
nmsed_boxes, nmsed_scores, nmsed_classes, nmsed_num = torch_npu.npu_batch_nms(boxes, scores, 0.3, 0.5, 3, 4)
```
