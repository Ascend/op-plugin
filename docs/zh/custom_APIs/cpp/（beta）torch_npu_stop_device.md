# （beta）torch_npu_stop_device

> [!NOTICE]  
> 本接口为临时接口，仅用于特定场景（如MindIO快恢场景），目前不建议客户侧直接调用。后续版本可能调整，不承诺兼容性。

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id3 -->

## 功能说明

停止指定NPU设备上的计算，清除该设备上未执行的计算，可通过`dlopen(libtorch_npu.so)`和`dlsym`获取并调用。

## 定义文件

torch_npu/csrc/core/npu/NPURecovery.h

## 函数原型

```cpp
int torch_npu_stop_device(int device_id);
```

## 参数说明

**device_id** (`int`)：必选参数，指定待停止的NPU设备ID，取值范围为`0 <= device_id < device_count`，其中`device_count`为当前环境可见的NPU设备数量。例如，传入`0`表示停止第0个可见NPU设备。

## 返回值说明

`int`

代表执行结果，0表示执行成功，1表示执行失败。

## 约束说明

- 本接口仅支持在遇错即停模式下使用。
- 调用前需确保`device_id`满足`0 <= device_id < device_count`，本接口不校验该参数，传入非法值可能导致进程异常。
- 调用该接口后，如需同步`torch_npu`内部异常处理与HCCL Watchdog状态，需调用`torch_npu.npu.mark_device_stopped`。
