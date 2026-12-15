# (beta) torch_npu.npu_iou

> [!NOTICE]  
> This API is planned for deprecation. The underlying operator kernel implementation is no longer maintained, and performance, accuracy, and other indicators cannot be guaranteed. This API is not recommended.

## Supported Products

<!-- npu="950" id1 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Supported
<!-- end id5 -->

## Function

Calculates the Intersection over Union (IoU) or Intersection over Foreground (IoF) based on the ground-truth and predicted regions.

## Prototype

```python
torch_npu.npu_iou(bboxes, gtboxes, mode=0) -> Tensor 
```

## Parameters

- **`bboxes`** (`Tensor`): Required. A floating-point tensor of shape (N, 4), storing the (x1, y1, x2, y2) of each box in order.
- **`gtboxes`** (`Tensor`): Required. A floating-point tensor of shape (M, 4), with the same data type as bboxes.
- **`mode`** (`int`): Optional. 0 for IoU mode, 1 for IoF mode. Default value is `0`.

<!-- npu="950" id6 -->
## Constraints

Ascend 950DT products: This API does not currently support reverse calculation.
<!-- end id6 -->

## Example

Calculate the Intersection over Union (IoU) of two sets of candidate boxes, and output the positions corresponding to the calculated box pairs.

```python
import torch
import torch_npu
bboxes = torch.tensor([[0, 0, 10, 10],
                           [10, 10, 20, 20],
                           [32, 32, 38, 42]], dtype=torch.float16).to("npu")
gtboxes = torch.tensor([[0, 0, 10, 20],
                            [0, 10, 10, 10],
                            [10, 10, 20, 20]], dtype=torch.float16).to("npu")
output_iou = torch_npu.npu_iou(bboxes, gtboxes, 0)
print(output_iou)
```

Output of one run:

```text
tensor([[0.4985, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000],
       [0.0000, 0.9961, 0.0000]], device='npu:0', dtype=torch.float16)
```
