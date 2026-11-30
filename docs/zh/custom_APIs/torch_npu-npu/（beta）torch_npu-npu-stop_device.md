# （beta）torch_npu.npu.stop_device

> [!NOTICE]  
> 本接口为beta接口，具体支持情况请参见下方产品支持情况表。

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

## 功能说明

停止对应device上的计算，对于没有执行的计算进行清除，后续在此device上执行计算会报错。

## 函数原型

```python
torch_npu.npu.stop_device(device_id: int) -> int 
```

## 参数说明

**device_id**（`int`）：必选参数，需要处理的device ID，取值范围为0~当前环境可用device总数减1，需确保是有效的device。

## 返回值说明

`int`

返回值为`int`，代表执行结果，0表示执行成功，1表示执行失败。

## 调用示例

```python
import torch
import torch_npu
torch.npu.set_device(0)
# 停止 0 号设备上的任务。返回 0 表示成功，1 表示失败。
torch_npu.npu.stop_device(0)
```
