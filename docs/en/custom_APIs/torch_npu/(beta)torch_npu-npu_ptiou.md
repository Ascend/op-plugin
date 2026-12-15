# (beta) torch_npu.npu_ptiou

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

Calculates the Intersection over Union (IoU) or Intersection over Foreground (IoF) based on the ground-truth and predicted regions.

## Prototype

```python
torch_npu.npu_ptiou(bboxes, gtboxes, mode=0) -> Tensor
```

## Parameters

- **`bboxes`** (`Tensor`): Required. The shape is `(N, 4)`, and the columns are in the order `(x1, y1, x2, y2)`.
- **`gtboxes`** (`Tensor`): Required. The shape is `(M, 4)`, and the data type is the same as that of `bboxes`.
- **`mode`** (`int`): Default value is `0`. 0 is IoU mode, 1 is IoF mode.

## Example

Example calculation of the IoU between each pair of bounding boxes from the first set and the second set.

```python
import torch
import torch_npu
bboxes = torch.tensor([[0, 0, 10, 10],
                           [10, 10, 20, 20],
                           [32, 32, 38, 42]], dtype=torch.float16).to("npu")
gtboxes = torch.tensor([[0, 0, 10, 20],
                            [0, 10, 10, 10],
                            [10, 10, 20, 20]], dtype=torch.float16).to("npu")
output_iou = torch_npu.npu_ptiou(bboxes, gtboxes, 0)
print(output_iou)
```

Output of one run:

```text
tensor([[0.4985, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000],
       [0.0000, 0.9961, 0.0000]], device='npu:0', dtype=torch.float16)
```
