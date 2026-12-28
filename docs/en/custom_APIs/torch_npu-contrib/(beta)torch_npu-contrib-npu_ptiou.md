# (beta) torch_npu.contrib.npu_ptiou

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

Provides the PTIoU calculation operation for the NPU version. No tiny values are added for overlapping areas during the calculation.

## Prototype

```python
torch_npu.contrib.npu_ptiou(boxes1, boxes2, mode="ptiou", is_normalized=False, normalized_scale=100.)
```

## Parameters

- **`boxes1`** (`Tensor`): Required. Predicted detection boxes with shape `(n, 4)`. Each row is in `(x1, y1, x2, y2)` order, where `(x1, y1)` and `(x2, y2)` are the top-left and bottom-right coordinates, respectively, and must satisfy `x1 < x2` and `y1 < y2`.
- **`boxes2`** (`Tensor`): Required. Anchor boxes with shape `(m, 4)`. The coordinate order and value requirements are the same as those of `boxes1`.
- **`mode`** (`str`): Optional. Default value is `"ptiou"`. `"ptiou"` calls `torch_npu.npu_ptiou`, `"iou"` calls `torch_npu.npu_iou`, and other values will raise a `ValueError`.
- **`is_normalized`** (`bool`): Optional. Specifies whether the coordinate values have been normalized. Default value: `False`.
- **`normalized_scale`** (`float`): Optional. To set the normalization scale for restoring coordinates, default value is `100`.

## Constraints

This function is commonly used to predict the matching between detection boxes and anchor boxes. Currently, there is no corresponding backward operator, so it cannot be used for IOU_Loss. For normalized coordinates, you can set `is_normalized=True` to scale the coordinates by the specified `normalized_scale`. The specific computation is determined by the selected operator and its device implementation.

## Example

The example uses the default `ptiou` mode to calculate pairwise matching scores between 32 predicted boxes and 16 anchor boxes.

```python
import torch
import torch_npu


def make_boxes(count):
    top_left = torch.randint(0, 128, (count, 2))
    size = torch.randint(1, 129, (count, 2))
    return torch.cat((top_left, top_left + size), dim=1).to(device="npu", dtype=torch.float16)


box1 = make_boxes(32)
box2 = make_boxes(16)
iou = torch_npu.contrib.npu_ptiou(box1, box2)
```

Each score corresponds to a pair of predicted box and anchor box, which can be used for subsequent matching.
