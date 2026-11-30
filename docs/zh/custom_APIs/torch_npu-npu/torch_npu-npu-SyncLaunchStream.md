# torch_npu.npu.SyncLaunchStream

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
<!-- npu="910" id4 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id4 -->

## 功能说明

创建一条同步下发NPUStream，在该流上下发的任务不再使用taskqueue异步下发。在集群场景某一设备出现故障，其他设备保存checkpoint时，可使用此同步下发流保存checkpoint。

## 函数原型

```python
torch_npu.npu.SyncLaunchStream(device)
```

## 参数说明

**device**（`torch.device`、`int`或`str`）：可选参数，指定创建流的NPU。设备编号可用整数或`"npu:0"`形式表示。默认值`None`或传入负整数时使用当前设备。

## 返回值说明

一条创建好的NPUStream，在该流上下发的任务不再使用taskqueue异步下发。

## 约束说明

- 由于不再下发到taskqueue，因此该流的下发性能相比普通流有所降低，建议在集群训练时某些设备出现故障，其他设备保存checkpoint时创建一条同步下发NPUStream。
- 同步下发流资源池只有4条，创建超过4条时将会循环从资源池中获取。

## 调用示例

```python
import torch
import torch_npu
# 在当前 NPU 设备上创建同步下发流。
s = torch_npu.npu.SyncLaunchStream()
with torch.npu.stream(s):
    tensor1 = torch.randn(4).npu()
    tensor2 = tensor1 + tensor1
    # 等待此流上已下发的计算完成。
    s.synchronize()
```
