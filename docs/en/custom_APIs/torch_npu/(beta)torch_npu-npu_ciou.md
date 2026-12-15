# (beta) torch_npu.npu_ciou

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

CIoU operation based on NPU, calculates the CIoU (Complete Intersection over Union) loss between the predicted bounding box and the ground truth bounding box.

## Prototype

```python
torch_npu.npu_ciou(boxes1, boxes2, trans=False, is_cross=True, mode=0, atan_sub_flag=False) -> Tensor
```

## Parameters

- **`boxes1`** (`Tensor`): Required. The predicted bounding boxes, with shape `(4, N)`, where `N` is the number of predicted boxes. When `is_cross=False`, `N` must match the number of boxes in `boxes2`.
- **`boxes2`** (`Tensor`): Required. Ground truth bounding boxes, with shape `(4, M)`, where `M` is the number of ground truth boxes.
- **`trans`** (`bool`): Optional. Specifies whether to apply an offset. Default value: `False`.
- **`is_cross`** (`bool`): Optional. Specifies whether to perform a cross operation between `boxes1` and `boxes2`. Default value: `True`.
- **`mode`** (`int`): Optional. To choose the calculation method of CIoU. 0 stands for IoU, 1 stands for IoF. The default value is `0`.
- **`atan_sub_flag`** (`bool`): Controls whether to generate the internal intermediate quantity atan_sub for use in backward computation. Set to `True` when backward propagation is needed, and follow the backward constraints described below. The Python API only returns the CIoU score.

## Return Values

`Tensor`

CIoU calculation result.

## Constraints

<!-- npu="950" id6 -->
- Ascend 950DT products: The second dimension of `boxes1` or `boxes2` only supports multiples of 1024, `is_cross` only supports False, and reverse computation is not supported for the time being.
<!-- end id6 -->
<!-- npu="A3,910b,910,310p" id7 -->
- Atlas A3 training products, Atlas A2 training products, Atlas inference products, Atlas training products: So far, CIoU backward computation only supports `trans==True`, `is_cross==False`, `mode==0` ('iou'). If backward propagation is needed, make sure the parameters are correct.
<!-- end id7 -->

## Example

Example of calculating the CIoU score of two NPU bounding box tensors, summing the scores, and then calling backpropagation.

```python
import torch
import torch_npu
box1 = torch.randn(4, 32).npu()
box1.requires_grad = True
box2 = torch.randn(4, 32).npu()
box2.requires_grad = True
ciou = torch_npu.npu_ciou(box1, box2, trans=True, is_cross=False, mode=0)
l = ciou.sum()
l.backward()
```
