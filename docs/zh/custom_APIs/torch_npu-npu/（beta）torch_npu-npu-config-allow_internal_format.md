# （beta）torch_npu.npu.config.allow_internal_format

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id5 -->

## 功能说明

控制是否使用私有格式，设置为`True`时允许使用私有格式，设置为`False`时不允许申请任何私有格式的Tensor，避免了适配层出现私有格式流通。

该配置直接影响以下API的行为：

- `torch_npu.npu_format_cast`/`torch_npu.npu_format_cast_`/`at_npu::native::npu_format_cast`：设置为`False`时不支持转换为私有格式，目标私有格式会自动降级为对应的base格式，数据与shape保持不变；设置为`True`时真实转换为私有格式。
- 卷积类算子（主要影响`torch.nn.Conv1d`、`torch.nn.Conv2d`，`torch.nn.Conv3d`不受影响）：影响卷积类算子的实现路径，设置为`False`且JIT编译关闭时，卷积类算子通过aclnn算子实现；否则通过aclop算子实现。建议大部分情况下设置为`False`，避免触发在线编译。

## 函数原型

```python
torch_npu.npu.config.allow_internal_format = bool
```

## 参数说明

输入`bool`值，取值范围为`True`/`False`：取值`True`时允许使用私有格式，取值`False`时不允许申请任何私有格式的Tensor。

<!-- npu="A3,910b" id6 -->
- <term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>默认值为`False`。
<!-- end id6 -->
<!-- npu="910,310p" id7 -->
- <term>Atlas推理系列产品</term>/<term>Atlas训练系列产品</term>默认值为`True`。
<!-- end id7 -->
<!-- npu="950" id8 -->
- <term>Ascend 950DT系列产品</term>默认值为`False`，且仅支持`False`。
<!-- end id8 -->

## 约束说明

设置后，仅后续创建的Tensor会遵循该配置，已创建的Tensor不会受到影响。

## 调用示例

```python
import torch
import torch_npu
torch_npu.npu.config.allow_internal_format = False
```
