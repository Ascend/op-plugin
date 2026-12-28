# (beta) torch_npu.npu_nms_rotated

> [!NOTICE]  
> This API has been deprecated. You can refer to the [small operator stitching solution](https://gitcode.com/Ascend/op-plugin/blob/master/test/test_base_ops/test_nms_rotated.py) for replacement.

## Supported Products

<!-- npu="A3" id1 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->

## Function

Performs non-maximum suppression on rotated boxes, filters by score and inter-box IoU, and returns the indices and valid count of the selected boxes.

## Prototype

```python
torch_npu.npu_nms_rotated(dets, scores, iou_threshold, scores_threshold=0, max_output_size=-1, mode=0) -> (Tensor, Tensor)
```

## Parameters

- **`dets`** (`Tensor`): A 2D float tensor with shape [num_boxes, 5].
- **`scores`** (`Tensor`): A 1D float tensor with shape [num_boxes], representing a score corresponding to each box.
- **`iou_threshold`** (`float`): Required. IoU suppression threshold between boxes. When the IoU between a candidate box and a retained higher-scoring box exceeds this value, the candidate box is suppressed.
- **`scores_threshold`** (`float`): A scalar representing the score threshold that determines when to remove boxes, with a default value of 0.
- **`max_output_size`** (`int`): Indicates the maximum number of boxes to select without non-maximum suppression. The default value is `-1`, meaning no constraints are applied.
- **`mode`** (`int`): Specifies the layout type of `dets`, with a default value of 0. If `mode` is set to 0, the input values of `dets` are `x`, `y`, `w`, `h`, and `angle`. If `mode` is set to 1, the input values of `dets` are `x1`, `y1`, `x2`, `y2`, and `angle`.

## Return Values

- **`selected_index`** (`Tensor`): A 1D integer tensor with shape [M], representing the indices selected from the `dets` tensor. When `max_output_size` is non-negative, M does not exceed `max_output_size`. The default value -1 indicates no limit on the number of output boxes.
- **`selected_num`** (`Tensor`): A 1D integer tensor representing the number of valid elements in `selected_index`.

## Constraints

Scenarios with mode=1 are currently not supported.

## Example

Filter based on the scores of each rotated box. Return the selected input indices and the number of valid indices.

```python
import torch
import torch_npu
dets=torch.randn(100,5).npu()
scores=torch.randn(100).npu()
dets.uniform_(0,100)
scores.uniform_(0,1)
output1, output2 = torch_npu.npu_nms_rotated(dets, scores, 0.2, 0, -1, 0)
print(output1)
print(output2)
```

Output of one run:

```text
tensor([76, 48, 15, 65, 91, 82, 21, 96, 62, 90, 13, 59,  0, 18, 47, 23,  8, 56,
        55, 63, 72, 39, 97, 81, 16, 38, 17, 25, 74, 33, 79, 44, 36, 88, 83, 37,
        64, 45, 54, 41, 22, 28, 98, 40, 30, 20,  1, 86, 69, 57, 43,  9, 42, 27,
        71, 46, 19, 26, 78, 66,  3, 52], device='npu:0', dtype=torch.int32)
tensor([62], device='npu:0', dtype=torch.int32)
```
