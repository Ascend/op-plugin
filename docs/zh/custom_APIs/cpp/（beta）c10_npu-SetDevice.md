# （beta）c10_npu::SetDevice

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

NPU设备设置，用于指定当前线程使用的NPU设备，返回值类型aclError。

## 定义文件

torch_npu/csrc/core/npu/NPUFunctions.h

## 函数原型

```cpp
aclError c10_npu::SetDevice(c10::DeviceIndex device)
```

## 参数说明

device：DeviceIndex类型，必选参数，待设置的NPU设备ID，取值范围为0~NPU设备总数-1。负设备号会触发参数异常。

## 返回值说明

- 成功时返回ACL_ERROR_NONE。
- 运行时设置设备失败时返回对应的aclError。
