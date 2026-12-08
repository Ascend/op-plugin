# c10_npu::NPUStreamGuard::original_stream

## 产品支持情况

<!-- npu="A3" id1 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2 -->

## 功能说明

返回构造Guard前，原NPU设备上使用的流。

## 定义文件

torch_npu/csrc/core/npu/NPUGuard.h

## 函数原型

```cpp
c10_npu::NPUStream c10_npu::NPUStreamGuard::original_stream() const
```

## 参数说明

无

## 返回值说明

`c10_npu::NPUStream`

返回构造Guard前，当前线程在原NPU设备上使用的流。

## 约束说明

无
