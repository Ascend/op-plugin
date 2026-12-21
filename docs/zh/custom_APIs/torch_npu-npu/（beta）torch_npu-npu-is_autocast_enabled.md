# （beta）torch_npu.npu.is_autocast_enabled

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

确认autocast是否已启用。

## 函数原型

```python
torch_npu.npu.is_autocast_enabled()
```

## 返回值说明

`bool`。True表示NPU自动混合精度已启用，False表示未启用。

## 调用示例

```python
import torch
import torch_npu
# 查询当前NPU autocast是否开启。
enabled = torch_npu.npu.is_autocast_enabled()
print(enabled)
```
