# (beta) torch_npu.contrib.function.npu_multiclass_nms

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

Performs multi-class non-maximum suppression (NMS) calculations.

## Prototype

```python
torch_npu.contrib.function.npu_multiclass_nms(multi_bboxes, multi_scores, score_thr=0.05, nms_thr=0.45, max_num=50, score_factors=None)
```

## Parameters

- **`multi_bboxes`** (`Tensor`): Required. Candidate bounding box (bbox) tensor, with shape `(n, class, 4)` or `(n, 4)`.
- **`multi_scores`** (`Tensor`): Required. The class scores for each candidate box, with shape `(n, class + 1)`, where the last column contains the background class scores and can be ignored.
- **`score_thr`** (`float`): Optional. Default value is `0.05`. The threshold for candidate box scores; candidate boxes with scores below it will not be considered.
- **`nms_thr`** (`float`): Optional. Default value is `0.45`. NMS IoU threshold, range from 0 to 1. When the IoU of two candidate boxes is greater than this threshold, the candidate box with the higher score is retained.
- **`max_num`** (`int`): Optional. Default value is `50`. If the number of bboxes after NMS exceeds max_num, only max_num will be kept. If the number of bboxes after NMS is less than max_num, the output will be zero-padded to max_num, where the bboxes of invalid boxes are all 0 and the labels are 0, which can be identified by all-zero bboxes.
- **`score_factors`** (`Tensor`): Optional. The default value is `None`. When provided, a tensor of shape `(n,)` is used, with each value used to scale the scores of all foreground classes for the corresponding bounding box, corresponding row-wise to the 0th dimension of `multi_scores`.

## Return Values

`Tuple`

Represents candidate boxes and labels `(bboxes, labels)`, where the shape of bboxes is `(k, 5)` and the shape of labels is `(k)`. Labels are zero-based.

## Constraints

Under dynamic shape conditions, due to the limitations of NPU operators, a maximum of 20 classes is supported (the class dimension of multi_scores does not exceed 20) and 10,000 boxes (the n dimension of multi_bboxes does not exceed 10,000).

## Example

The example provides scores for 20 foreground categories for 1,000 candidate boxes. The last column is the score for the background category. After NMS, up to 3 results are retained, and the output includes the bounding boxes and scores, as well as the corresponding category labels.

```python
import torch, torch_npu
from torch_npu.contrib.function import npu_multiclass_nms
boxes = torch.randint(1, 255, size=(1000, 4)).npu().half()
scores = torch.randn(1000, 21).npu().half()
det_bboxes, det_labels = npu_multiclass_nms(boxes, scores, score_thr=0.3, nms_thr=0.5, max_num=3)
print(det_bboxes.shape)
print(det_labels.shape)
```

The sample output is as follows.

```text
torch.Size([3, 5])
torch.Size([3])
```
