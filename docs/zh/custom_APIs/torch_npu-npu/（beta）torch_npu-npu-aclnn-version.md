# （beta）torch_npu.npu.aclnn.version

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

预留的aclnn算子版本查询接口，当前返回`None`。aclnn算子详情可参考《CANN 算子库》中的“<a href="https://gitcode.com/cann/docs/blob/9.2.0/docs/zh/ops-lib/introduction.md">简介</a>”章节。

## 函数原型

```python
torch_npu.npu.aclnn.version()
```

## 约束说明

当前aclnn暂不支持查询版本，默认返回`None`。待aclnn支持后可以返回正确版本信息。

## 调用示例

```python
import torch
import torch_npu
# 当前版本没有提供aclnn版本号，此处的返回值为None。
res = torch_npu.npu.aclnn.version()
```
