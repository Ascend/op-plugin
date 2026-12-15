# (beta) torch\_npu.contrib.function.npu\_bbox\_coder\_encode\_xyxy2xywh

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

Calculates the center position and width-height offsets from the candidate box to the ground truth box, and normalizes them using `means` and `stds`.

## Prototype

```python
torch_npu.contrib.function.npu_bbox_coder_encode_xyxy2xywh(bboxes,gt_bboxes, means=None, stds=None, is_normalized=False, normalized_scale=10000.)
```

## Parameters

- **`bboxes`** (`Tensor`): The box to be converted, with shape \(N, 4\). Supported data types are `torch.float` and `torch.half`.
- **`gt_bboxes`** (`Tensor`): gt\_bboxes used as a reference, with shape \(N, 4\). Supported data types are `torch.float` and `torch.half`.
- **`means`** (`List[float]`): The de-normalized mean of the four delta components. When providing a list, use the first four items. The default value is `None`, corresponding to four zeros.
- **`stds`** (`List[float]`): The unnormalized standard deviations of the four delta components. When providing a list, use the first four items. The default value is `None`, corresponding to four 1s.
- **`is_normalized`** (`bool`): Specifies whether the coordinate values have been normalized. Default value: `False`.
- **`normalized_scale`** (`float`): Sets the normalization scale for coordinate recovery, default value is `10000`.

## Return Values

`Tensor`

Box transformation deltas.

## Constraints

The API call `torch_npu.npu_bounding_box_encode` has been marked as deprecated and may issue a deprecation warning at runtime.

Dynamic shapes are not supported. Due to operator semantic limitations, only 2D (n, 4) scenarios are supported. The shapes and dtypes of `bboxes` and `gt_bboxes` must be the same, and the dtype can only be `torch.float16` or `torch.float32`.

## Example

Each example encodes each pair of source box and ground truth box as four regression deltas. Both input sets contain 1024 boxes each.

```python
import torch, torch_npu
from torch_npu.contrib.function import npu_bbox_coder_encode_xyxy2xywh
A = 1024
bboxes = torch.randint(0, 512, size=(A, 4)).float().npu()
gt_bboxes = torch.randint(0, 512, size=(A, 4)).float().npu()
out = npu_bbox_coder_encode_xyxy2xywh(bboxes, gt_bboxes)
torch.npu.synchronize()
print(out.shape)
```

The sample output is as follows.

```text
torch.Size([1024, 4])
```
