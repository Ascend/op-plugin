# c10_npu::NPUStreamGuard::original_device

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->

## 功能说明

返回构造Guard前当前线程使用的NPU设备。

## 定义文件

torch_npu/csrc/core/npu/NPUGuard.h

## 函数原型

```cpp
c10::Device c10_npu::NPUStreamGuard::original_device() const
```

## 参数说明

无

## 返回值说明

`c10::Device`

返回构造Guard前当前线程使用的NPU设备。调用`reset_stream()`后，`original_device()`仍返回原设备。

## 约束说明

无
