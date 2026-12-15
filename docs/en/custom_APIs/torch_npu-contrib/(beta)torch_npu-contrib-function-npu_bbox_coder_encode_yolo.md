# (beta) torch_npu.contrib.function.npu_bbox_coder_encode_yolo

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

Calculates YOLO bounding box regression offsets based on the anchor box, ground truth box, and stride.

## Prototype

```python
torch_npu.contrib.function.npu_bbox_coder_encode_yolo(bboxes, gt_bboxes, stride)
```

## Parameters

- **`bboxes`** (`Tensor`): Required. Source boxes with shape `(N, 4)`, such as anchor boxes, supports `torch.float32` and `torch.float16`.
- **`gt_bboxes`** (`Tensor`): Required. The target boxes to be transformed, such as ground truth boxes. The shape and data type must be consistent with `bboxes`.
- **`stride`** (`Tensor`): Required. A stride tensor with shape `(N,)`, with each box corresponding to a stride. The operator accepts `torch.int32`. The wrapper will convert the input strides to `torch.int32`.

## Return Values

`Tensor`

Box transformation deltas.

## Example

An example provides a step size for each of the 1024 pairs of bounding boxes and calculates the four encoding increments for each pair of boxes.

```python
import torch, torch_npu
from torch_npu.contrib.function import npu_bbox_coder_encode_yolo
A = 1024
bboxes = torch.randn((A, 4), dtype=torch.float32).npu()
gt_bboxes = torch.randn((A, 4), dtype=torch.float32).npu()
stride = torch.randint(1, 32, size=(A,), dtype=torch.int32).npu()
out = npu_bbox_coder_encode_yolo(bboxes, gt_bboxes, stride)
torch.npu.synchronize()
print(out.shape)
```

The sample output is as follows.

```text
torch.Size([1024, 4])
```
