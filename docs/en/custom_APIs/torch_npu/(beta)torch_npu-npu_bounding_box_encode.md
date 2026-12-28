# (beta) torch_npu.npu_bounding_box_encode

> [!NOTICE]  
> This API has been deprecated. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Calculates the center position and size offset of the anchor box to the corresponding ground truth box, that is, a custom Faster R-CNN operator.

## Prototype

```python
torch_npu.npu_bounding_box_encode(anchor_box, ground_truth_box, means0, means1, means2, means3, stds0, stds1, stds2, stds3) -> Tensor
```

## Parameters

- **`anchor_box`** (`Tensor`): Anchor box tensor, with data type `torch.float32`, and shape `(N, 4)`. `N` is the number of anchor boxes, and each box is arranged as `(x0, y0, x1, y1)`.
- **`ground_truth_box`** (`Tensor`): Ground truth box tensor, with data type `torch.float32` and shape `(N, 4)`. `N` is the number of ground truth boxes, and each box is arranged as `(x0, y0, x1, y1)`.
- **`means0`** (`float`): Required. The mean subtracted when normalizing the horizontal center offset.
- **`means1`** (`float`): Required. The mean subtracted when normalizing vertical center offset.
- **`means2`** (`float`): Required. The mean subtracted when normalizing the width log scale.
- **`means3`** (`float`): Required. The mean to subtract when normalizing the logarithm of the height scale.
`means0` to `means3` and `stds0` to `stds3` correspond to the four output columns: horizontal offset, vertical offset, log width scale, and log height scale, respectively. Each column first subtracts its corresponding mean and then divides by its corresponding standard deviation.

- **`stds0`** (`float`): Required. The standard deviation by which to divide when normalizing the horizontal center offset.
- **`stds1`** (`float`): Required. The standard deviation used to divide when normalizing vertical center offsets.
- **`stds2`** (`float`): Required. The standard deviation by which to divide when log-scaling the normalized width.
- **`stds3`** (`float`): Required. The standard deviation by which to divide when normalizing the logarithmic scale of height.

## Return Values

`Tensor`

Returns a bounding box transform tensor of shape `(N, 4)` and data type `torch.float32`. Each row's `(dx, dy, dw, dh)` represents the normalized horizontal center offset, vertical center offset, logarithmic scale of width, and logarithmic scale of height, respectively.

## Example

Encode offsets for two pairs of bounding boxes. The first pair of boxes are identical, and the corresponding four columns of offsets are all 0. The means and standard deviations are passed in according to the output column order.

```python
import torch
import torch_npu

anchors = torch.tensor([[0., 0., 10., 10.], [5., 5., 20., 20.]], device="npu")
boxes = torch.tensor([[0., 0., 10., 10.], [6., 7., 21., 22.]], device="npu")
means = (0., 0., 0., 0.)
stds = (0.1, 0.1, 0.2, 0.2)
output = torch_npu.npu_bounding_box_encode(anchors, boxes, *means, *stds)
print(output.shape)
```

Output:

```text
torch.Size([2, 4])
```
