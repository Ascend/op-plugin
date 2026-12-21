# （beta）c10_npu::getCurrentNPUStream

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

通过设备ID获取当前NPU流，返回值类型为NPUStream，其功能和使用方式与c10::cuda::CUDAStream c10::cuda::getCurrentCUDAStream(c10::DeviceIndex _device_index_ = -1)相同。

## 定义文件

torch_npu/csrc/core/npu/NPUStream.h

## 函数原型

```cpp
c10_npu::NPUStream c10_npu::getCurrentNPUStream(c10::DeviceIndex device_index = -1)
```

## 参数说明

device_index：`c10::DeviceIndex`类型，可选参数。默认值为`-1`，表示使用当前NPU设备。显式指定时，取值为`[0, c10_npu::device_count() - 1]`，例如`0`表示逻辑设备0。
