# （beta）at_npu::native::get_npu_format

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

获取NPU Tensor的格式信息，返回值为int64_t类型。

> [!NOTICE]  
> 该接口通常配合申请NPU私有格式存储的empty_with_format使用。

## 定义文件

torch_npu/csrc/core/npu/NPUFormat.h

## 函数原型

```cpp
int64_t at_npu::native::get_npu_format(const at::Tensor& self)
```

## 参数说明

self：Tensor类型，必选参数，待获取格式信息的Tensor。
