# （beta）at_npu::native::get_npu_storage_sizes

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

返回NPU Tensor底层存储各维度的大小，结果按维度顺序存放在整型向量中。

## 定义文件

torch_npu/csrc/core/npu/NPUFormat.h

## 函数原型

```cpp
std::vector<int64_t> at_npu::native::get_npu_storage_sizes(const at::Tensor& self)
```

## 参数说明

self（`Tensor`）：必选参数，待获取内存各维度大小的Tensor，需为NPU侧Tensor，对dtype与shape无额外限制。
