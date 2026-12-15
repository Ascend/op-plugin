# (beta) torch_npu.contrib.function.npu_diou

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Implements NPU-based DIoU (Distance Intersection over Union) calculation. This algorithm comprehensively considers the distance between the centers of the predicted box and the ground truth box as well as the overlap rate of the bounding boxes, making bounding box regression tend to be stable.

## Prototype

```python
torch_npu.contrib.function.npu_diou(boxes1, boxes2, trans=True, is_cross=False, mode=0)
```

## Parameters

- **`boxes1`** (`Tensor`): Predicted detection boxes in `xywh` format, with shape `(4, n)`.
- **`boxes2`** (`Tensor`): The corresponding ground truth boxes, with shape `(4, n)`.
- **`trans`** (`bool`): Whether there is an offset, the default value is `True`.
- **`is_cross`** (`bool`): whether there is a cross operation between boxes1 and boxes2, the default value is `False`.
- **`mode`** (`int`): Select the calculation method for DIoU. `0` (default) is based on Intersection over Union (IoU), `1` is based on Intersection over Foreground (IoF).

## Return Values

Returns the DIoU score tensor. Suppose the first set has N boxes and the second set has M boxes. When `is_cross=False`, the output shape is (1, N), and each position corresponds to a box calculated one by one. When `is_cross=True`, the output shape is (M, N).

## Constraints

So far, DIoU backward only supports trans==True, is_cross==False, mode==0 in the current version. If backward propagation is needed, make sure the parameters are correct.

## Example

The example calculates DIoU scores for 32 pairs of predicted boxes and ground truth boxes, and then uses the sum of the scores to verify backpropagation.

```python
import torch
import torch_npu
from torch_npu.contrib.function import npu_diou
box1 = torch.randn(4, 32).npu()
box1.requires_grad = True
box2 = torch.randn(4, 32).npu()
box2.requires_grad = True
diou = npu_diou(box1, box2)
l = diou.sum()
l.backward()
```

Output contains 32 scores with shape `(1, 32)`. Summing them gives a scalar, and `backward()` computes the gradients of the two input tensors.
