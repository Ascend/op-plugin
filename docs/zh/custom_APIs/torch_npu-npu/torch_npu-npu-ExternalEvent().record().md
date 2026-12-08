# torch_npu.npu.ExternalEvent().record()

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3推理系列产品</term>：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="910b" id5 -->
- <term>Atlas A2推理系列产品</term>：支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id7 -->

## 功能说明

在指定Stream上记录Event事件。本接口被调用时，会捕获指定Stream上已下发的任务，并记录到Event事件中，因此后续若调用wait接口，会等待该Event事件中所捕获的任务都已经完成。

## 函数原型

```python
torch_npu.npu.ExternalEvent().record(stream=None) -> None
```

## 参数说明

 **stream**(`torch_npu.npu.Stream`)：可选参数，指定记录事件的流。省略或传入`None`时使用当前NPU流。

## 返回值说明

无

## 约束说明

- 该接口是异步接口，调用接口成功仅表示任务下发成功，不表示任务执行成功。
- 在同一个`ExternalEvent`实例上调用`event.wait(wait_stream)`和`event.record(record_stream)`。可先等待后记录，也可先记录后等待。

## 调用示例

```python
import torch
import torch_npu

torch.npu.set_device(0)

event = torch_npu.npu.ExternalEvent()
default_stream = torch_npu.npu.current_stream()
stream = torch.npu.Stream()

# 在当前流上登记等待，直到另一条流记录此事件。
event.wait(default_stream)
# 在另一条流上记录事件，使等待方可在事件到达后继续执行。
event.record(stream)
```
