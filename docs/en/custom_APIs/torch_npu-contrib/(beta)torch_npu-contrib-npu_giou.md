# (beta) torch_npu.contrib.npu_giou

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

Provides an NPU implementation of the GIoU calculation API.

## Prototype

```python
torch_npu.contrib.npu_giou(boxes1, boxes2, is_permuted=True)
```

## Parameters

- **`boxes1`** (`Tensor`): Required. The predicted boxes, recommended to use `torch.float32`. Each row represents the center coordinates `(x, y)` and width and height `(w, h)`.
- **`boxes2`** (`Tensor`): Required. Ground truth boxes, corresponding one-to-one with `boxes1`, with the same shape.
- **`is_permuted`** (`bool`): Optional. Default value is `True`. Both sets of inputs are `(N, 4)`, and the API will transpose them to `(4, N)` used by the operator. If the input is already `(4, N)`, please pass `False`.

## Example

Calculate the GIoU of two pairs of predicted boxes and ground truth boxes. The first pair of boxes is identical, and the score is 1.

```python
import torch
import torch_npu
from torch_npu.contrib import npu_giou

boxes1 = torch.tensor([[10., 10., 4., 2.], [20., 20., 4., 4.]], device="npu")
boxes2 = torch.tensor([[10., 10., 4., 2.], [21., 20., 4., 4.]], device="npu")
scores = npu_giou(boxes1, boxes2)
print(scores)
```
