# （beta）torch_npu.contrib.npu_ptiou

> [!NOTICE]  
> 该接口已废弃，底层算子kernel实现不再维护，性能、精度等指标无法保障，不建议使用该接口。

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910" id3 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->

## 功能说明

提供NPU版本的PTIoU计算操作。计算时不会为重叠区域添加极小值。

## 函数原型

```python
torch_npu.contrib.npu_ptiou(boxes1, boxes2, mode="ptiou", is_normalized=False, normalized_scale=100.)
```

## 参数说明

- **boxes1**（`Tensor`）：必选参数，shape为(n, 4)的预测检测框。每行按`(x1, y1, x2, y2)`排列，`(x1, y1)`和`(x2, y2)`分别为左上角和右下角坐标，需满足`x1 < x2`且`y1 < y2`。
- **boxes2**（`Tensor`）：必选参数，shape为(m, 4)的锚框，坐标顺序和取值要求与`boxes1`相同。
- **mode**（`str`）：可选参数，默认值为`"ptiou"`。`"ptiou"`调用`torch_npu.npu_ptiou`，`"iou"`调用`torch_npu.npu_iou`，其他值会抛出`ValueError`。
- **is_normalized**（`bool`）：可选参数，坐标值是否已经归一化。默认值为False。
- **normalized_scale**（`float`）：可选参数，设置恢复坐标的标准化比例，默认值为100。

## 约束说明

该函数常用于预测检测框和Anchor框匹配。当前无对应的后向运算符，因此不能用于IOU_Loss。对归一化的坐标，可设置`is_normalized=True`，以指定的`normalized_scale`放大坐标。具体计算由所选算子及其设备实现决定。

## 调用示例

示例使用默认的`ptiou`模式，为32个预测框与16个锚框计算两两匹配分数。

```python
import torch
import torch_npu


def make_boxes(count):
    top_left = torch.randint(0, 128, (count, 2))
    size = torch.randint(1, 129, (count, 2))
    return torch.cat((top_left, top_left + size), dim=1).to(device="npu", dtype=torch.float16)


box1 = make_boxes(32)
box2 = make_boxes(16)
iou = torch_npu.contrib.npu_ptiou(box1, box2)
```

每个分数对应一对预测框和锚框，可用于后续匹配。
