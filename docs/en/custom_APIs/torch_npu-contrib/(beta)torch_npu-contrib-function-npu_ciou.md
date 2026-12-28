# (beta) torch_npu.contrib.function.npu_ciou

> [!NOTICE]  
> This API has been deprecated. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Computes the Complete Intersection over Union (CIoU) loss between predicted and ground-truth bounding boxes based on an NPU-based CIoU operation.

## Prototype

```python
torch_npu.contrib.function.npu_ciou(boxes1, boxes2, trans=True, is_cross=False, mode=0)
```

## Parameters

- **`boxes1`** (`Tensor`): Predicted bounding boxes in `xywh` format with shape `(4, n)`.
- **`boxes2`** (`Tensor`): The corresponding ground truth bounding boxes, with shape `(4, n)`.
- **`trans`** (`bool`): Whether there is an offset, the default value is `True`.
- **`is_cross`** (`bool`): Controls the comparison method between two sets of boxes. The default value is `False`, calculating pairwise according to corresponding positions.
- **`mode`** (`int`): Select the calculation method for CIoU. `0` (default) is based on Intersection over Union (IoU), `1` is based on Intersection over Foreground (IoF).

## Return Values

`Tensor`. In the default one-to-one matching mode, the shape is `(1, n)`, with each item being the CIoU score of a pair of boxes.

## Constraints

- Reverse calculation requires `trans=True`, `is_cross=False`, `mode=0`.

## Example

The example calculates the CIoU scores for 32 pairs of predicted boxes and ground truth boxes, and then uses the sum of the scores to verify backpropagation.

```python
import torch
import torch_npu
from torch_npu.contrib.function import npu_ciou
box1 = torch.randn(4, 32).npu()
box1.requires_grad = True
box2 = torch.randn(4, 32).npu()
box2.requires_grad = True
ciou = npu_ciou(box1, box2)
ciou_sum = ciou.sum()
ciou_sum.backward()
```

Output contains 32 scores with shape `(1, 32)`. Summing them gives a scalar, and `backward()` computes the gradients of the two input tensors.
