# (beta) torch_npu.contrib.function.npu_bbox_coder_decode_xywh2xyxy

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

Applies the predicted offsets to the base boxes to obtain bounding boxes in the `(x1, y1, x2, y2)` format.

## Prototype

```python
torch_npu.contrib.function.npu_bbox_coder_decode_xywh2xyxy(bboxes, pred_bboxes, means=None, stds=None, max_shape=None, wh_ratio_clip=16 / 1000)
```

## Parameters

- **`bboxes`** (`Tensor`): Base boxes, with shape `(N, 4)`, each row providing the coordinates of two diagonal vertices in the order (x1, y1, x2, y2). Supported data types are `torch.float` and `torch.half`.
- **`pred_bboxes`** (`Tensor`): Predicted offsets, with a shape of `(N, 4)`. They represent, in order, the horizontal and vertical center offsets, and the log-scale values of width and height. Supported data types are `torch.float` and `torch.half`.
- **`means`** (`List[float]`): The mean parameters for denormalizing the target delta coordinates, the default value is `None`. This parameter needs to align with the encoding parameters.
- **`stds`** (`List[float]`): The target unnormalized standard deviation of the delta coordinates. The default value is `None`. This parameter needs to align with the encoding parameters.
- **`max_shape`** (`tuple[int, int] | list[int] | None`): Optional. Specifies the image height and width as `(H, W)`, and decoding coordinates are cropped to this size. The default value is `None`, internally uses `[9999, 9999]`.
- **`wh_ratio_clip`** (`float`): Optional. Allowable aspect ratio clipping threshold, used to limit the variation in width and height of decoded boxes. The value must be greater than 0, and the default value is 16/1000 (that is, 0.016).

## Return Values

`Tensor`

Represents a box with shape `(N, 4)`, where 4 indicates `tl_x`, `tl_y`, `br_x`, `br_y`.

## Example

The example uses 1024 base boxes and the corresponding regression offsets as input, clipping the decoded coordinates to the 512×512 image range.

```python
import torch, torch_npu
from torch_npu.contrib.function import npu_bbox_coder_decode_xywh2xyxy
A = 1024
max_shape = 512
bboxes = (torch.rand(A, 4) * max_shape).npu()
pred_bboxes = torch.randn(A, 4).npu()
out = npu_bbox_coder_decode_xywh2xyxy(bboxes, pred_bboxes, max_shape=(max_shape, max_shape))
torch.npu.synchronize()
print(out.shape)
```

The sample output is as follows.

```text
torch.Size([1024, 4])
```
