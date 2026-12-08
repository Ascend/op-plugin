# （beta）torch_npu.npu.get_amp_supported_dtype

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

获取NPU自动混合精度（AMP）支持的数据类型，该设备可能支持不止一种数据类型。

## 函数原型

```python
torch_npu.npu.get_amp_supported_dtype()
```

## 返回值说明

**List**(`torch.dtype`)

## 调用示例

```python
import torch
import torch_npu

# 查询并打印当前NPU自动混合精度所支持的数据类型列表。
supported_dtypes = torch_npu.npu.get_amp_supported_dtype()
print(f"NPU支持的AMP数据类型:{supported_dtypes}")

```
