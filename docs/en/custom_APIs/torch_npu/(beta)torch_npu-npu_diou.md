# (beta) torch_npu.npu_diou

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

Implements NPU-based DIoU (Distance Intersection over Union) calculation. This algorithm comprehensively considers the distance between the centers of the predicted box and the ground truth box as well as the overlap rate of the bounding boxes, making bounding box regression more stable and improving object localization accuracy.

## Prototype

```python
torch_npu.npu_diou(self, gtboxes, trans=False, is_cross=False, mode=0) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Required. Predicted boxes with shape `(4, n)`. The coordinate format is specified by `trans`.
- **`gtboxes`** (`Tensor`): Required. Ground-truth boxes with shape `(4, n)`, using the same coordinate format as `self`.
- **`trans`** (`bool`): Optional. The default value is `False`. When `False`, both inputs are interpreted as top-left and bottom-right coordinates `(x1, y1, x2, y2)`. When `True`, they are interpreted as center and width/height `(cx, cy, w, h)` and converted to corners before computation.
- **`is_cross`** (`bool`): Whether `self` and `gtboxes` are computed pairwise. The default value is `False`, in which case computation is done pairwise according to corresponding positions.
- **`mode`** (`int`): Select the calculation method for DIoU. 0 stands for IoU, 1 stands for IoF. The default value is `0`.

## Return Values

`Tensor`

DIoU calculation results. When `is_cross` is `False`, the shape is `(1, n)`. When `is_cross` is `True`, the shape is `(gtboxes.shape[1], self.shape[1])`.

## Constraints

So far, DIoU backward only supports `trans==True`, `is_cross==False`, `mode==0` in the current version. If backward propagation is needed, make sure the parameters are correct.

## Example

Example calculates DIoU for two sets of bounding boxes. After summing the scores into a scalar, call `backward()` to get the input gradients.

```python
import torch
import torch_npu
box1 = torch.randn(4, 32).npu()
box1.requires_grad = True
box2 = torch.randn(4, 32).npu()
box2.requires_grad = True
diou = torch_npu.npu_diou(box1, box2, trans=True)
l = diou.sum()
l.backward()
```
