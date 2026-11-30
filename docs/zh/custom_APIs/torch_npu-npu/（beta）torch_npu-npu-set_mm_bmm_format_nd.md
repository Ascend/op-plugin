# （beta）torch_npu.npu.set_mm_bmm_format_nd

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

设置线性module里面的mm和bmm算子是否使用ND格式。

## 函数原型

```python
torch_npu.npu.set_mm_bmm_format_nd(is_nd=True)
```

## 参数说明

- **is_nd**（`bool`）：可选参数，默认值为`True`。设为`True`时启用MM/BMM的ND输出格式，设为`False`时关闭该配置。

## 调用示例

```python
import torch
import torch_npu
# 为 MM 和 BMM 启用 ND 输出格式。
torch_npu.npu.set_mm_bmm_format_nd(True)
```
