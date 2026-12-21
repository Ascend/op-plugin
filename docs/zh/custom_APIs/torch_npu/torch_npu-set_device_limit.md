# torch.npu.set_device_limit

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

设置一个进程内指定Device执行算子时所使用的Cube和Vector核数。

## 函数原型

```python
torch.npu.set_device_limit(device, cube_num=-1, vector_num=-1) -> None
```

## 参数说明

- **device** (`int`)：必选参数，设置的整数设备编号，范围为`0`到`torch.npu.device_count() - 1`。
- **cube_num** (`int`)：可选参数，设置的Cube的核数，默认为-1不设置分核。
- **vector_num** (`int`)：可选参数，设置的Vector的核数，默认为-1不设置分核。

除`-1`外，核数按无符号整数传给CANN，实际可设置的核数由设备资源决定。可通过`torch.npu.get_device_limit(device)`查询当前进程的限制。

## 返回值说明

`None`

代表无返回值。

## 约束说明

- 该接口只支持调用一次，仅对当前进程生效。
- 使用该接口前需要`set_device`。

## 调用示例

 ```python
 # 将0号设备可使用的Cube核数和Vector核数分别设置为12和24。
 import torch
 import torch_npu

 torch.npu.set_device(0)
 torch.npu.set_device_limit(0, 12, 24)
 ```
