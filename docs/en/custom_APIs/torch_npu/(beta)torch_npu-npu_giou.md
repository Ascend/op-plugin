# (beta) torch_npu.npu_giou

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

First computes the minimum enclosing area and IoU of two boxes, then calculates the proportion of the enclosing area that does not belong to either box, and finally subtracts this proportion from the IoU to obtain the GIoU.

## Prototype

```python
torch_npu.npu_giou(self, gtboxes, trans=False, is_cross=False, mode=0) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Required. Bounding boxes, a 2D tensor with shape `(N, 4)` and data type `torch.float16` or `torch.float32`. 'N' represents the number of bounding boxes, and the value '4' represents [x1, y1, x2, y2] or [x, y, w, h].
- **`gtboxes`** (`Tensor`): Required. Ground truth boxes, a 2D tensor with shape `(M, 4)` and data type `torch.float16` or `torch.float32`. 'M' represents the number of ground truth boxes, and '4' represents [x1, y1, x2, y2] or [x, y, w, h].
- **`trans`** (`bool`): Optional. Valid values: `True` (`xywh`) or `False` (`xyxy`). The default value is `False`.
- **`is_cross`** (`bool`): Optional. Specifies whether to perform a cross calculation. If `True`, the output shape is [M, N]. If `False`, the output shape is [1, N]. Default value: `False`.
- **`mode`** (`int`): Optional. Calculation mode, can be 0 or 1. 0 represents IoU, 1 represents IoF. Default value is `0`.

## Example

```python
>>> # When is_cross=False, compute GIoU pairwise for corresponding boxes.
>>> import torch
>>> import torch_npu
>>> import numpy as np
>>> a=np.random.uniform(0,1,(10,4)).astype(np.float16)
>>> b=np.random.uniform(0,1,(10,4)).astype(np.float16)
>>> box1=torch.from_numpy(a).to("npu")
>>> box2=torch.from_numpy(b).to("npu")
>>> output = torch_npu.npu_giou(box1, box2, trans=True, is_cross=False, mode=0)
```
