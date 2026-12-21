# （beta）torch_npu.npu.check_uce_in_memory

> [!NOTICE]  
> 本接口为预留接口，暂不支持。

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

提供故障内存地址类型检测接口，供MindCluster进行故障恢复策略的决策。其功能是在出现UCE片上内存故障时，判断故障内存地址类型。

> [!CAUTION]  
> 此API的功能实现依赖于PyTorch的内存管理机制，仅在PYTORCH_NO_NPU_MEMORY_CACHING未配置，即开启内存复用机制时，才可使用此API，若`export PYTORCH_NO_NPU_MEMORY_CACHING=1`，即关闭内存复用机制时，此API无法使用。

## 函数原型

```python
torch_npu.npu.check_uce_in_memory(device_id:int)
```

## 参数说明

**device_id** (`int`)：必选参数，指定要查询的NPU逻辑设备编号，取值为`[0, torch.npu.device_count() - 1]`。例如`0`表示逻辑设备0。

## 返回值说明

- 0：无UCE故障地址。
- 1：UCE故障地址为非TorchNPU使用的内存地址。
- 2：UCE故障地址为TorchNPU使用的临时内存地址。
- 3：UCE故障地址为TorchNPU使用的常驻内存地址。

## 约束说明

要确保传入的device_id为有效值。

## 调用示例

 ```python
 import torch,torch_npu
 torch.npu.set_device(0)
 # 查询 0 号设备的UCE内存地址归属。返回 0 表示无UCE故障地址。
 torch_npu.npu.check_uce_in_memory(0)
 ```
