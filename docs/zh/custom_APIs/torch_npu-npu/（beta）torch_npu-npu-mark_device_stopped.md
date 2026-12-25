# （beta）torch_npu.npu.mark_device_stopped

> [!NOTICE]  
> 本接口为临时接口，仅用于特定场景（如MindIO快恢场景），目前不建议客户侧直接调用。后续版本可能调整，不承诺兼容性。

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

用于在通过C接口`torch_npu_stop_device`停止设备后，同步`torch_npu`内部与恢复相关的状态，包括异常处理的强制停止标志和所有NPU进程组的HCCL watchdog状态，不重复调用C++侧的设备停止接口。

## 函数原型

```python
torch_npu.npu.mark_device_stopped(device_id)
```

## 参数说明

**device_id** (`int`)：必选参数，指定需要标记为已停止的NPU设备ID，取值范围为`0 <= device_id < device_count`，其中`device_count`为当前环境可见的NPU设备数量。例如，传入`0`表示标记第0个可见NPU设备。

## 返回值说明

无返回值。

## 约束说明

- 调用前需确保`device_id`满足`0 <= device_id < device_count`，本接口不校验该参数，该参数仅用于日志记录。
- 需在调用C接口`torch_npu_stop_device`停止设备后调用。
