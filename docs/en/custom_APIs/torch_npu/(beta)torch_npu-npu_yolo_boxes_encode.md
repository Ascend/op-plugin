# (beta) torch_npu.npu_yolo_boxes_encode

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

Generates bounding boxes based on YOLO anchor boxes and ground-truth boxes. This is a custom MMDetection operator.

## Prototype

```python
torch_npu.npu_yolo_boxes_encode(self, gt_bboxes, stride, performance_mode=False) -> Tensor
```

## Parameters

- **`self`** (`Tensor`): Required. Anchor boxes generated from the YOLO training set. Shape is `(N, 4)`, a 2D tensor with data type `torch.float32` or `torch.float16`. "N" represents the number of ROIs, and the value "4" represents `(tx, ty, tw, th)`.
- **`gt_bboxes`** (`Tensor`): Required. The target for transformation, such as ground truth boxes. The shape is `(N, 4)`, a 2D tensor with data type `torch.float32` or `torch.float16`. "N" represents the number of ROIs, and the value "4" represents `(dx, dy, dw, dh)`.
- **`stride`** (`Tensor`): Required. Stride corresponding to each ground-truth box. The shape is `(N,)` and the data type is `torch.int32`, where `N` is the number of ground-truth boxes. For example, when both ground-truth boxes use stride 2, you can pass a tensor corresponding to `[2, 2]`.
- **`performance_mode`** (`bool`): Optional. To choose the performance mode as `"high_precision"` or `"high_performance"`. If the value is `True`, the performance mode is "high_performance". If the value is `False`, the performance mode is "high_precision", with the default value being False. When the input data type is `torch.float32`, "high_precision" is chosen, and the output tensor error will be less than 0.0001. When the input data type is `torch.float16`, "high_performance" is chosen, the operator will achieve optimal performance, but the error will be less than 0.005.

## Constraints

The maximum N supported by the input anchor box is 20480.

## Example

```python
>>> # Perform YOLO encoding on two anchor boxes and two ground-truth boxes; False selects high-precision mode.
>>> anchor_boxes = torch.rand(2, 4).npu()
>>> gt_bboxes = torch.rand(2, 4).npu()
>>> stride = torch.tensor([2, 2], dtype=torch.int32).npu()
>>> output = torch_npu.npu_yolo_boxes_encode(anchor_boxes, gt_bboxes, stride, False)
>>> print(output.shape)
torch.Size([2, 4])
```
