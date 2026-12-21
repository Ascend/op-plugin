# （beta）torch_npu.npu.Event().recorded_time()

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

获取NPU Event对象在设备上被记录的时间。

## 函数原型

```python
torch_npu.npu.Event().recorded_time() -> int
```

## 参数说明

该成员函数只能在NPU Event对象上调用。

- **enable_timing**（bool，默认值False）：创建Event对象时传入的参数，取值为True时启用事件计时，调用recorded_time()可返回微秒级时间戳；取值为False时调用recorded_time()抛出RuntimeError。

## 返回值说明

- **int**：Event被记录时的时间戳，单位为微秒。

- 若Event尚未被记录，调用时抛出`RuntimeError`。

## 约束说明

Event对象在创建的时候，需要传入参数`enable_timing=True`。

## 调用示例

```python
import torch
import torch_npu
 
event = torch_npu.npu.Event(enable_timing=True)
# 先记录启用了计时的Event，再读取其记录时间戳（微秒）。
event.record()
res = event.recorded_time()
print(res)  # 整数时间戳，单位为微秒。
```
