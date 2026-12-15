# (beta) torch_npu.contrib.npu_iou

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

Calculates the Intersection over Union between two sets of detection boxes.

## Prototype

```python
torch_npu.contrib.npu_iou(boxes1, boxes2, mode="ptiou", is_normalized=False, normalized_scale=100.)
```

## Parameters

- **`boxes1`** (`Tensor`): Predicted detection boxes with shape `(n, 4)`.
- **`boxes2`** (`Tensor`): Predicted detection boxes with shape `(m, 4)`.
- **`mode`** (`str`): Calculation method for IoU. Valid values are `"iou"` and `"ptiou"`. `"iou"` calls `torch_npu.npu_iou`, and `"ptiou"` calls `torch_npu.npu_ptiou`. The default value is `"ptiou"`.
- **`is_normalized`** (`bool`): Specifies whether the coordinate values have been normalized. Default value: `False`.
- **`normalized_scale`** (`float`): Sets the normalization scale for restoring coordinates. Coordinates are restored by multiplying the normalized coordinates by this scale. The value must be greater than 0, and it should be used together with is_normalized. The default value is `100`.

## Constraints

This function is commonly used for bbox and anchor matching. So far, this function does not have a corresponding backward operator, so it cannot be used in `IoU_Loss`. For normalized coordinates, you can set `is_normalized=True` to scale the coordinates by the specified `normalized_scale`. The specific calculation is determined by the selected operator and its device implementation.

## Example

Example calculation of the pairwise overlap scores between 32 predicted boxes and 16 candidate boxes.

```python
import torch
import torch_npu.contrib
box1 = torch.randint(0, 256, size=(32, 4)).npu()
box2 = torch.randint(0, 256, size=(16, 4)).npu()
iou = torch_npu.contrib.npu_iou(box1, box2)
```

The result contains 32×16 paired scores.
