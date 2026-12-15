# (beta) torch_npu.npu_rotated_overlaps

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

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

Calculates the overlap area of rotated boxes.

## Prototype

```python
torch_npu.npu_rotated_overlaps(self, query_boxes, trans=False) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Required. The first set of rotated bounding box data, with shape (B, N, 5) and data type `torch.float32`, a 3D tensor.
- **`query_boxes`** (`Tensor`): Required. Bounding boxes, a 3D tensor with shape (B, K, 5) and data type `torch.float32`.
- **`trans`** (`bool`): Optional. Specifies the order of box parameters in the last dimension. When `True`, the order is (x1, y1, x2, y2, θ), with the first four representing the coordinates of two opposite corners of the unrotated box. When `False`, the order is (x, y, w, h, θ), with the first four representing the center coordinates, width, and height. θ is the rotation angle in degrees. The default value is `False`.

## Return Values

Tensor. The output shape is (B, N, K), where each element corresponds to the overlap area of a pair of boxes. B is the batch size, and N and K are the number of boxes in the two sets, respectively.

## Example

Calculate the overlapping area between each pair of two sets of rotated boxes.

```python
import torch
import torch_npu

# There are 2 and 3 rotated boxes in a batch, respectively. Each row lists the center coordinates, width, height, and angle in order.
boxes = torch.tensor([[[10., 10., 4., 2., 0.], [30., 30., 2., 2., 0.]]], device="npu")
query_boxes = torch.tensor(
    [[[10., 10., 4., 2., 0.], [10., 10., 4., 2., 90.], [50., 50., 4., 2., 0.]]],
    device="npu",
)
output = torch_npu.npu_rotated_overlaps(boxes, query_boxes, trans=False)
print(output.shape)
```

Output:

```text
torch.Size([1, 2, 3])
```
