# torch_npu.npu.ExternalEvent().reset()

> [!NOTICE]  
> 该接口已废弃。复用旧版ExternalEvent时，请按该接口的约束复位事件。在支持原生外部事件的平台上，新代码可改用<code>torch.npu.Event(external=True)</code>，无需调用reset()。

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

在Event复用场景下，复位因record任务完成而置位的标志位。

## 函数原型

```python
torch_npu.npu.ExternalEvent().reset(stream=None) -> None
```

## 参数说明

**stream** (`torch_npu.npu.Stream`)：可选参数，指定下发事件复位任务的流。默认值为`None`，表示使用当前NPU流。

## 返回值说明

无

## 约束说明

- 该接口是异步接口，调用接口成功仅表示任务下发成功，不表示任务执行成功。
- 接口调用顺序：torch_npu.npu.ExternalEvent().wait()-->torch_npu.npu.ExternalEvent().reset()-->torch_npu.npu.ExternalEvent().record()或torch_npu.npu.ExternalEvent().record()-->torch_npu.npu.ExternalEvent().wait()-->torch_npu.npu.ExternalEvent().reset()。

## 调用示例

```python
import torch
import torch_npu

torch.npu.set_device(0)

event = torch.npu.ExternalEvent()
default_stream = torch_npu.npu.current_stream()
stream = torch.npu.Stream()

# 在当前流上登记等待，直到另一条流记录此事件。
event.wait(default_stream)
# 在当前流上把事件复位为未记录状态。
event.reset(default_stream)
# 在另一条流上记录事件，使等待方可在事件到达后继续执行。
event.record(stream)
```
