# (beta) torch_npu.contrib.function.npu_batched_multiclass_nms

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

Performs batch multi-class non-maximum suppression (NMS) calculations.

## Prototype

```python
torch_npu.contrib.function.npu_batched_multiclass_nms(multi_bboxes, multi_scores, score_thr=0.05, nms_thr=0.45, max_num=50, score_factors=None)
```

## Parameters

- **`multi_bboxes`** (`Tensor`): Required. Candidate bounding box (bbox) tensor, with shape `(bs, n, class, 4)` or `(bs, n, 4)`.
- **`multi_scores`** (`Tensor`): Required. The class scores for each candidate box, with shape `(bs, n, class + 1)`, where the last column contains the background class score and can be ignored.
- **`score_thr`** (`float`): Optional. Default value is `0.05`. Candidate box score threshold, used on the same scale as `multi_scores`. Candidate boxes below the threshold do not participate in suppression.
- **`nms_thr`** (`float`): Optional. IoU threshold, default value is `0.45`. Suppresses candidate boxes whose IoU with high-scoring boxes of the same category exceeds this threshold.
- **`max_num`** (`int`): Optional. Default value is `50`. If the number of bboxes after NMS exceeds max_num, only max_num bboxes are retained. If the number of bboxes after NMS is less than max_num, the output will be zero-padded to max_num.
- **`score_factors`** (`Tensor`): Optional. The default value is `None`. Factors used to multiply the scores before applying NMS.

## Return Values

`Tuple`

Represents candidate boxes and labels `(bboxes, labels)`, tensors with shapes `(bs, k, 5)` and `(bs, k)`. Labels are zero-based.

## Constraints

Under dynamic shape conditions, up to 20 foreground classes (`class`) and 10,000 candidate boxes (`n`) are supported.

## Example

Example of performing NMS on a batch of 4 images. Each image has 200 candidate boxes and 16 foreground classes, with the last column of class scores corresponding to the background. At most 3 results are kept per image.

```python
import torch, torch_npu
from torch_npu.contrib.function import npu_batched_multiclass_nms
boxes = torch.randint(1, 255, size=(4, 200, 16, 4)).npu().half()
scores = torch.randn(4, 200, 17).npu().half()
det_bboxes, det_labels = npu_batched_multiclass_nms(boxes, scores, score_thr=0.3, nms_thr=0.5, max_num=3)
print(det_bboxes.shape)
print(det_labels.shape)
```

The sample output is as follows.

```text
torch.Size([4, 3, 5])
torch.Size([4, 3])
```
