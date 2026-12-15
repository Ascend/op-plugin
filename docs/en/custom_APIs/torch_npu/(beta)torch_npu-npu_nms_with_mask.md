# (beta) torch\_npu.npu\_nms\_with\_mask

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

Generates values `0` or `1`, which are used by the NMS operator to determine valid bits.

## Prototype

```python
torch_npu.npu_nms_with_mask(input, iou_threshold) -> (Tensor, Tensor, Tensor)
```

## Parameters

- **`input`** (`Tensor`): input tensor.
- **`iou_threshold`** (`Scalar`): Required. The IoU threshold between boxes. Candidate boxes with IoU exceeding the threshold with retained boxes will be suppressed. The result mask indicates which candidate boxes are retained.

## Return Values

- **`selected_boxes`** (`Tensor`): A 2D tensor with shape [N, 5], representing the filtered candidate boxes, including box coordinates and the corresponding confidence scores.
- **`selected_idx`** (`Tensor`): a 1D tensor of shape [N], representing the indices of the input candidate boxes.
- **`selected_mask`** (`Tensor`): A 1D tensor with shape `[N]`, indicating whether the selected candidate boxes are valid.

## Constraints

The second dimension of the `input` must be equal to 8.

## Example

Filter candidate boxes based on the IoU threshold, output the candidate boxes, indices, and masks used to distinguish retained positions.

```python
import torch
import torch_npu
input = torch.tensor([[0.0, 1.0, 2.0, 3.0, 0.6, 0.5, 0.4, 0.3], [6.0, 7.0, 8.0, 9.0, 0.4, 0.5, 0.6, 0.7]], dtype=torch.float16).to("npu")
iou_threshold = 0.5
output1, output2, output3, = torch_npu.npu_nms_with_mask(input, iou_threshold)
print(output1)
print(output2)
print(output3)
```

Output of one run:

```text
tensor([[0.0000, 1.0000, 2.0000, 3.0000, 0.6001],
        [6.0000, 7.0000, 8.0000, 9.0000, 0.3999]], device='npu:0',      
        dtype=torch.float16)
tensor([0, 1], device='npu:0', dtype=torch.int32)
tensor([1, 1], device='npu:0', dtype=torch.uint8)
```
