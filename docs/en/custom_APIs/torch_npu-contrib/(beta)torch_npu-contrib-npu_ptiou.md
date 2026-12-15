# (beta) torch_npu.contrib.npu_ptiou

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

Provides the PTIoU calculation operation for the NPU version. No tiny values are added for overlapping areas during the calculation.

## Prototype

```python
torch_npu.contrib.npu_ptiou(boxes1, boxes2, mode="ptiou", is_normalized=False, normalized_scale=100.)
```

## Parameters

- **`boxes1`** (`Tensor`): Required. Predicted detection boxes with shape `(n, 4)`.
- **`boxes2`** (`Tensor`): Required. An Anchor box with shape `(m, 4)`.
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
box1 = torch.randint(0, 256, size=(32, 4)).npu()
box2 = torch.randint(0, 256, size=(16, 4)).npu()
iou = torch_npu.contrib.npu_ptiou(box1, box2)
```

Each score corresponds to a pair of predicted box and anchor box, which can be used for subsequent matching.
