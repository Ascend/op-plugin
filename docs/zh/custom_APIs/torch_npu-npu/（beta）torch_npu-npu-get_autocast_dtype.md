# （beta）torch_npu.npu.get_autocast_dtype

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

返回当前NPU自动混合精度（AMP）使用的目标数据类型，默认为`torch.float16`。可通过`torch_npu.npu.set_autocast_dtype`修改。

## 函数原型

```python
torch_npu.npu.get_autocast_dtype()
```

## 返回值说明

`torch.dtype`：当前AMP的目标数据类型，默认为`torch.float16`。

## 调用示例

```python
import torch
import torch_npu

# 读取当前NPU autocast用于计算的数据类型。
current_dtype = torch_npu.npu.get_autocast_dtype()
print(current_dtype)

```
