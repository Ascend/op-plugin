# （beta）torch_npu.npu_rotated_iou

> [!NOTICE]  
> 该接口已废弃，底层算子Kernel实现不再维护，性能、精度等指标无法保障，不建议使用该接口。

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="310p" id3 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910" id4 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id4 -->

## 功能说明

计算旋转框的IoU。

## 函数原型

```python
torch_npu.npu_rotated_iou(self, query_boxes, trans=False, mode=0, is_cross=True,v_threshold=0.0, e_threshold=0.0) -> Tensor
```

## 参数说明

- **self** (`Tensor`)：必选参数，第一组旋转框数据，形状为(B, N, 5)，数据类型为`torch.float32`的3D张量。
- **query_boxes** (`Tensor`)：必选参数，第二组旋转框数据，shape为(B, K, 5)，数据类型为`torch.float32`的3D张量，其中K值不大于1600。
- **trans** (`bool`)：可选参数，指定最后一维的框参数顺序。True时为 (x1, y1, x2, y2, θ)，前四项为未旋转框的两个对角顶点坐标。False时为 (x, y, w, h, θ)，前四项为中心坐标、宽和高。θ为旋转角度，单位为度。默认值为False。
- **mode** (`int`)：可选参数，计算模式，取值为0或1。0表示IoU，1表示IoF。默认值为0。
- **is_cross** (`bool`)：可选参数，值为True时表示交叉计算，为False时表示一对一计算。默认值为True。
- **v_threshold** (`float`)：可选参数，判定一个框的顶点是否位于另一个框内时使用的阈值，作用于顶点在矩形边方向上的投影。默认值为0.0。
- **e_threshold** (`float`)：可选参数，判定两条矩形边是否相交时使用的阈值，作用于边向量与端点向量的叉积乘积。默认值为0.0。

## 返回值说明

Tensor，形状为`(B, N, K)`。`B`为批大小，`N`和`K`分别为两组框的数量。`is_cross=True`时计算两组框的两两IoU或IoF，`is_cross=False`时进行一对一计算。

## 调用示例

计算两组旋转框两两之间的IoU。

```python
import torch
import torch_npu

# 一个批次中分别有 2 个和 3 个旋转框。每行依次为中心坐标、宽、高和角度。
boxes = torch.tensor([[[10., 10., 4., 2., 0.], [30., 30., 2., 2., 0.]]], device="npu")
query_boxes = torch.tensor(
    [[[10., 10., 4., 2., 0.], [10., 10., 4., 2., 90.], [50., 50., 4., 2., 0.]]],
    device="npu",
)
output = torch_npu.npu_rotated_iou(boxes, query_boxes, trans=False)
print(output.shape)
```

输出：

```text
torch.Size([1, 2, 3])
```
