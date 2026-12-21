# （beta）torch::npu::synchronize

## 产品支持情况

<!-- npu="910" id1 -->
- <term>Atlas训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>：支持
<!-- end id4 -->

## 功能说明

NPU设备同步接口，该接口会阻塞当前线程，直到所有已提交给NPU设备的计算任务执行完毕，与`void torch::cuda::synchronize(int64_t device_index = -1)`相同。

## 定义文件

torch_npu/csrc/libs/init_npu.h

## 函数原型

```cpp
void torch::npu::synchronize(int64_t device_index = -1)
```

## 参数说明

device_index：int64_t类型，可选参数，指定用于同步的设备索引，默认值为`-1`，表示同步当前设备。显式编号取值为`[0, c10_npu::device_count() - 1]`，例如`0`表示同步逻辑设备0。
